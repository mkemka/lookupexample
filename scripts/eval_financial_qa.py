#!/usr/bin/env python3
"""First benchmark: adityarane/financial-qa-dataset.

What it does:
  1. Downloads the dataset from the HF Hub.
  2. Materialises each (context, question, answer) row as a Markdown file in --ingest-dir.
     Filename contains a stable hash so re-runs are incremental.
  3. Calls the running rag10k API /ingest to index the folder.
  4. For the first N rows, calls /chat (non-streaming) and scores:
       - exact_match: normalised string equality
       - substring_match: gold appears in the answer
       - citation_hit: the top citation points at the doc that contained the gold context
       - retrieval_hit@k: the gold doc shows up in top-K retrieval (uses /search)
       - latency (s)
  5. Writes a JSON + human-readable summary to ./data/bench_reports/<timestamp>/.

Usage:
  python scripts/eval_financial_qa.py --n 50
  (API must be running on $API_PORT with Gemma + Qwen embedder up.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _env():
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_env()
API = f"http://127.0.0.1:{os.environ.get('API_PORT', '8000')}"


def _normalise(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"[^\w\s.%-]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def materialise(dataset_id: str, splits: list[str], out_dir: Path, n: int) -> list[dict]:
    """Returns list of rows; writes each row's context to out_dir as a .md file."""
    try:
        from datasets import concatenate_datasets, load_dataset
    except ImportError:
        print("ERROR: pip install datasets", file=sys.stderr)
        sys.exit(2)

    # verification_mode="no_checks": the HF card's recorded split sizes drift
    # from the published parquet on this dataset and trip NonMatchingSplitsSizesError.
    parts = [
        load_dataset(dataset_id, split=sp, verification_mode="no_checks") for sp in splits
    ]
    ds = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    print(f"[eval] dataset rows available: {len(ds)} across splits={splits}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Column detection — adityarane/financial-qa-dataset uses capitalised plurals:
    # Questions, Answers, Contexts, Document, Page_no, Year, Sector, Entity, Document_Type, Quarter
    cols = set(ds.column_names)

    def _pick(*names):
        for n in names:
            if n in cols:
                return n
        return None

    q_col = _pick("Questions", "Question", "question", "q", "query")
    a_col = _pick("Answers", "Answer", "answer", "a", "gold")
    c_col = _pick("Contexts", "Context", "context", "passage")
    doc_col = _pick("Document", "document", "source", "title")
    page_col = _pick("Page_no", "page", "Page", "Page_No_Full_Doc")
    year_col = _pick("Year", "year")
    sector_col = _pick("Sector", "sector")
    entity_col = _pick("Entity", "entity", "Company", "company")

    if not (q_col and a_col):
        raise RuntimeError(f"Could not find question/answer columns in {ds.column_names}")

    rows: list[dict] = []
    for i, r in enumerate(ds):
        if i >= n:
            break
        q = (r[q_col] or "").strip()
        a = (r[a_col] or "").strip()
        ctx = (r[c_col] if c_col else "") or ""
        doc_id = _hash(ctx if ctx else f"{q}|{a}|{i}")
        fname = f"fin_{i:05d}_{doc_id}.md"
        path = out_dir / fname

        meta_lines = []
        for label, col in (
            ("document", doc_col),
            ("entity", entity_col),
            ("sector", sector_col),
            ("year", year_col),
            ("page", page_col),
        ):
            if col and r.get(col) not in (None, ""):
                meta_lines.append(f"- {label}: {r[col]}")
        meta_block = ("\n".join(meta_lines) + "\n\n") if meta_lines else ""

        content = (
            f"# Financial QA doc {i} (doc_id={doc_id})\n\n"
            f"{meta_block}"
            f"{ctx.strip()}\n\n"
            f"---\n_source: {dataset_id} splits={splits} idx={i}_\n"
        )
        if not path.exists():
            path.write_text(content, encoding="utf-8")
        rows.append(
            {
                "idx": i,
                "question": q,
                "answer_gold": a,
                "doc_id": doc_id,
                "doc_filename": fname,
                "doc_path": str(path),
            }
        )
    return rows


def run_ingest(ingest_dir: Path) -> dict:
    r = httpx.post(f"{API}/ingest", json={"paths": [str(ingest_dir)]}, timeout=None)
    r.raise_for_status()
    return r.json()


def run_search(query: str, top_k: int = 10) -> list[dict]:
    r = httpx.post(f"{API}/search", json={"query": query, "top_k": top_k}, timeout=120.0)
    r.raise_for_status()
    return r.json()["hits"]


def run_chat(query: str) -> dict:
    r = httpx.post(
        f"{API}/chat", json={"query": query, "stream": False}, timeout=None
    )
    r.raise_for_status()
    return r.json()


def score_row(row: dict, chat: dict, hits: list[dict]) -> dict:
    ans = (chat.get("answer") or "").strip()
    gold = row["answer_gold"]
    em = int(_normalise(ans) == _normalise(gold))
    sub = int(_normalise(gold) in _normalise(ans)) if gold else 0

    expected_fname = row["doc_filename"]
    cites = chat.get("citations") or []
    citation_hit = int(any(c.get("filename") == expected_fname for c in cites))

    retrieval_hit = 0
    retrieval_rank = None
    for i, h in enumerate(hits, start=1):
        md = h.get("metadata") or {}
        if md.get("filename") == expected_fname:
            retrieval_hit = 1
            retrieval_rank = i
            break
    return {
        "exact_match": em,
        "substring_match": sub,
        "citation_hit": citation_hit,
        "retrieval_hit": retrieval_hit,
        "retrieval_rank": retrieval_rank,
        "answer": ans,
        "gold": gold,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adityarane/financial-qa-dataset")
    ap.add_argument("--split", default="train",
                    help="Comma-separated splits, e.g. 'train' or 'train,test' or 'all'")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--ingest-dir", type=Path, default=Path("./data/financial_qa"))
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument(
        "--skip-ingest", action="store_true", help="Assume docs already ingested"
    )
    args = ap.parse_args()

    if args.split == "all":
        splits = ["train", "test"]
    else:
        splits = [s.strip() for s in args.split.split(",") if s.strip()]
    print(f"[eval] dataset={args.dataset} splits={splits} n={args.n}")
    rows = materialise(args.dataset, splits, args.ingest_dir, args.n)
    print(f"[eval] wrote {len(rows)} docs to {args.ingest_dir}")

    if not args.skip_ingest:
        t0 = time.time()
        r = run_ingest(args.ingest_dir)
        print(f"[eval] ingest: {r} in {time.time() - t0:.1f}s")

    results: list[dict] = []
    total_lat = 0.0
    for row in rows:
        q = row["question"]
        t0 = time.time()
        hits = run_search(q, top_k=args.top_k)
        chat = run_chat(q)
        dt = time.time() - t0
        total_lat += dt
        sc = score_row(row, chat, hits)
        sc["latency_s"] = dt
        sc["idx"] = row["idx"]
        sc["question"] = q
        results.append(sc)
        print(
            f"[{row['idx']:04d}] em={sc['exact_match']} sub={sc['substring_match']} "
            f"cite={sc['citation_hit']} rh={sc['retrieval_hit']}@{sc['retrieval_rank']} "
            f"t={dt:.2f}s | Q: {q[:70]}"
        )

    n = len(results)
    if n == 0:
        print("[eval] no results")
        sys.exit(1)
    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "n": n,
        "exact_match_rate": sum(r["exact_match"] for r in results) / n,
        "substring_match_rate": sum(r["substring_match"] for r in results) / n,
        "citation_hit_rate": sum(r["citation_hit"] for r in results) / n,
        "retrieval_hit_rate": sum(r["retrieval_hit"] for r in results) / n,
        "mean_retrieval_rank": (
            sum(r["retrieval_rank"] for r in results if r["retrieval_rank"])
            / max(1, sum(1 for r in results if r["retrieval_rank"]))
        ),
        "mean_latency_s": total_lat / n,
    }
    print(json.dumps(summary, indent=2))

    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    rep_dir = ROOT / "data" / "bench_reports" / stamp
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (rep_dir / "results.jsonl").write_text("\n".join(json.dumps(r) for r in results))

    # Markdown report with samples.
    lats = sorted(r["latency_s"] for r in results)
    def _pct(p): return lats[min(len(lats) - 1, int(p / 100 * len(lats)))]
    md = ["# rag10k eval report",
          "",
          f"- **dataset:** {args.dataset}",
          f"- **splits:** {splits}",
          f"- **n queries:** {n}",
          f"- **timestamp:** {stamp}",
          "",
          "## Metrics",
          "",
          "| metric | value |",
          "| --- | --- |",
          f"| exact_match_rate | {summary['exact_match_rate']:.3f} |",
          f"| substring_match_rate | {summary['substring_match_rate']:.3f} |",
          f"| citation_hit_rate | {summary['citation_hit_rate']:.3f} |",
          f"| retrieval_hit_rate | {summary['retrieval_hit_rate']:.3f} |",
          f"| mean_retrieval_rank | {summary['mean_retrieval_rank']:.2f} |",
          f"| mean_latency_s | {summary['mean_latency_s']:.2f} |",
          f"| p50_latency_s | {_pct(50):.2f} |",
          f"| p95_latency_s | {_pct(95):.2f} |",
          f"| p99_latency_s | {_pct(99):.2f} |",
          "",
          "## Sample answers (first 20)",
          ""]
    for r in results[:20]:
        md.append(f"### [{r['idx']:04d}] {r['question']}")
        md.append(f"- gold: `{r['gold']}`")
        md.append(f"- answer: `{(r['answer'] or '')[:400].replace(chr(10), ' ')}`")
        md.append(f"- em={r['exact_match']}  sub={r['substring_match']}  "
                  f"cite={r['citation_hit']}  rh={r['retrieval_hit']}@{r['retrieval_rank']}  "
                  f"t={r['latency_s']:.2f}s")
        md.append("")
    # 10 worst-latency rows, to surface tail behaviour.
    worst = sorted(results, key=lambda r: r["latency_s"], reverse=True)[:10]
    md.append("## Latency tail (10 slowest)")
    md.append("")
    md.append("| idx | t (s) | q |")
    md.append("| --- | --- | --- |")
    for r in worst:
        md.append(f"| {r['idx']} | {r['latency_s']:.2f} | {r['question'][:80]} |")
    (rep_dir / "report.md").write_text("\n".join(md))
    print(f"[eval] wrote report to {rep_dir}")


if __name__ == "__main__":
    main()
