#!/usr/bin/env bash
# Single control script for all rag10k services.
#
#   ./scripts/services.sh up       # start Qdrant + Gemma + Qwen-embed + API
#   ./scripts/services.sh down     # stop everything
#   ./scripts/services.sh status   # show what's up
#   ./scripts/services.sh logs [gemma|embed|api]   # tail logs
#
# PID files live in .run/ ; logs live in logs/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

# Load .env (quotes in values are required for bash to parse safely).
if [[ -f .env ]]; then
  set -o allexport; source .env; set +o allexport
else
  echo "No .env; copying from .env.example" >&2
  cp .env.example .env
  set -o allexport; source .env; set +o allexport
fi

RUN_DIR="${ROOT}/.run"
LOG_DIR="${ROOT}/logs"
mkdir -p "$RUN_DIR" "$LOG_DIR"

: "${API_PORT:=8000}"
: "${GEMMA_HOST:=127.0.0.1}"
: "${GEMMA_PORT:=8091}"
: "${QWEN_EMBED_HOST:=127.0.0.1}"
: "${QWEN_EMBED_PORT:=8092}"
: "${QDRANT_URL:=http://localhost:6333}"

RED=$'\e[31m'; GRN=$'\e[32m'; YLW=$'\e[33m'; DIM=$'\e[2m'; RST=$'\e[0m'

_pidfile() { echo "$RUN_DIR/$1.pid"; }
_logfile() { echo "$LOG_DIR/$1.log"; }

_running() {
  local name="$1" pf; pf=$(_pidfile "$name")
  [[ -f "$pf" ]] || return 1
  local pid; pid=$(cat "$pf" 2>/dev/null || true)
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

_start_bg() {
  local name="$1"; shift
  if _running "$name"; then
    echo "[up] $name already running (pid $(cat "$(_pidfile "$name")"))"
    return 0
  fi
  echo "[up] starting $name -> $(_logfile "$name")"
  nohup "$@" >"$(_logfile "$name")" 2>&1 &
  echo $! > "$(_pidfile "$name")"
  disown || true
}

_stop() {
  local name="$1" pf; pf=$(_pidfile "$name")
  if [[ ! -f "$pf" ]]; then
    echo "[down] $name not tracked"
    return 0
  fi
  local pid; pid=$(cat "$pf" 2>/dev/null || true)
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "[down] stopping $name (pid $pid)"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.25
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[down] force-killing $name"
      kill -9 "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pf"
}

_wait_http() {
  local label="$1" url="$2" timeout="${3:-60}"
  echo -n "[up] waiting for $label ($url) "
  local start=$SECONDS
  while true; do
    if curl -sf -o /dev/null --max-time 2 "$url"; then
      echo "${GRN}ok${RST} (${SECONDS}s)"
      return 0
    fi
    if (( SECONDS - start > timeout )); then
      echo "${RED}timeout${RST}"
      return 1
    fi
    echo -n "."
    sleep 1
  done
}

up() {
  # Qdrant via docker compose (non-destructive: reuses existing container).
  if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker is required for Qdrant" >&2
    exit 1
  fi
  echo "[up] starting Qdrant (docker compose up -d qdrant)"
  docker compose up -d qdrant >/dev/null
  _wait_http qdrant "$QDRANT_URL/readyz" 60

  # Verify model files exist before launching llama-servers.
  if [[ ! -s "${GEMMA_MODEL_PATH:-}" ]]; then
    echo "ERROR: GEMMA_MODEL_PATH=${GEMMA_MODEL_PATH:-<unset>} missing. Run ./scripts/prepare_models.sh" >&2
    exit 2
  fi
  if [[ ! -s "${QWEN_EMBED_MODEL_PATH:-}" ]]; then
    echo "ERROR: QWEN_EMBED_MODEL_PATH=${QWEN_EMBED_MODEL_PATH:-<unset>} missing. Run ./scripts/prepare_models.sh" >&2
    exit 2
  fi

  # If ports are already bound, refuse to start duplicate services.
  for pair in "gemma:$GEMMA_PORT" "embed:$QWEN_EMBED_PORT" "api:$API_PORT"; do
    name="${pair%%:*}"; port="${pair##*:}"
    if ss -tlnH "sport = :$port" 2>/dev/null | grep -q ":$port "; then
      if ! _running "$name"; then
        echo "[up] WARNING: port $port ($name) is in use by an untracked process."
        echo "        Run '$0 down' to reap orphans, then '$0 up' again."
        exit 3
      fi
    fi
  done

  _start_bg gemma "$HERE/start_gemma.sh"
  _start_bg embed "$HERE/start_qwen_embed.sh"

  _wait_http gemma "http://${GEMMA_HOST}:${GEMMA_PORT}/health" 180
  _wait_http embed "http://${QWEN_EMBED_HOST}:${QWEN_EMBED_PORT}/health" 180

  # API last — it depends on the other three. Force CWD to project root.
  _start_bg api bash -c "cd '$ROOT' && exec uv run uvicorn app.api.main:app --host 0.0.0.0 --port ${API_PORT}"
  _wait_http api "http://127.0.0.1:${API_PORT}/health" 60

  echo
  status
}

_kill_port() {
  local label="$1" port="$2"
  local pids
  pids=$(ss -tlnpH "sport = :$port" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u | tr '\n' ' ')
  if [[ -z "$pids" ]]; then
    # fallback to lsof
    pids=$(lsof -t -i ":$port" 2>/dev/null | tr '\n' ' ' || true)
  fi
  if [[ -n "$pids" ]]; then
    echo "[down] reaping orphan on :$port ($label) pids=$pids"
    kill $pids 2>/dev/null || true
    sleep 0.5
    kill -9 $pids 2>/dev/null || true
  fi
}

down() {
  _stop api
  _stop embed
  _stop gemma
  # Reap anything else that grabbed our ports (e.g. a manual 'uv run uvicorn').
  _kill_port api "$API_PORT"
  _kill_port gemma "$GEMMA_PORT"
  _kill_port embed "$QWEN_EMBED_PORT"
  if command -v docker >/dev/null 2>&1; then
    echo "[down] stopping Qdrant"
    docker compose stop qdrant >/dev/null 2>&1 || true
  fi
  echo "[down] all stopped"
}

status() {
  local qdrant_ok=no
  if curl -sf --max-time 2 "$QDRANT_URL/readyz" >/dev/null; then qdrant_ok=yes; fi
  printf "  %-8s %s\n" "qdrant" "$([[ $qdrant_ok == yes ]] && echo "${GRN}ok${RST}" || echo "${RED}down${RST}")  $QDRANT_URL"
  for svc in gemma embed api; do
    local state="${RED}down${RST}" pid="-" url=""
    case $svc in
      gemma) url="http://${GEMMA_HOST}:${GEMMA_PORT}/health" ;;
      embed) url="http://${QWEN_EMBED_HOST}:${QWEN_EMBED_PORT}/health" ;;
      api)   url="http://127.0.0.1:${API_PORT}/health" ;;
    esac
    if _running "$svc"; then
      pid=$(cat "$(_pidfile "$svc")")
      if curl -sf --max-time 2 "$url" >/dev/null; then
        state="${GRN}ok${RST}"
      else
        state="${YLW}starting${RST}"
      fi
    fi
    printf "  %-8s %s  pid=%s  %s\n" "$svc" "$state" "$pid" "$url"
  done
}

logs() {
  local svc="${1:-api}"
  local lf; lf=$(_logfile "$svc")
  if [[ ! -f "$lf" ]]; then
    echo "no log for $svc at $lf" >&2
    exit 1
  fi
  exec tail -n 200 -f "$lf"
}

cmd="${1:-}"
shift || true
case "$cmd" in
  up) up ;;
  down) down ;;
  status) status ;;
  logs) logs "$@" ;;
  restart) down; up ;;
  *)
    echo "usage: $0 {up|down|status|restart|logs [gemma|embed|api]}"
    exit 2
    ;;
esac
