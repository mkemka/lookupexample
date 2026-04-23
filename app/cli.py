"""Typer CLI. Hits the running API for ingest/query/health; 'benchmark' runs the eval script."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import typer
from rich import print as rprint
from rich.console import Console
from rich.table import Table

from app.config import get_settings

app = typer.Typer(help="rag10k: local RAG CLI")
console = Console()


def _base_url() -> str:
    s = get_settings()
    return f"http://127.0.0.1:{s.api_port}"


@app.command()
def ingest(
    path: list[str] = typer.Argument(..., help="Paths/dirs to index"),
    reindex: bool = typer.Option(False, help="Force reindex changed and unchanged files"),
):
    """Index one or more directories."""
    r = httpx.post(
        f"{_base_url()}/ingest" if not reindex else f"{_base_url()}/reindex",
        json={"paths": list(path), "reindex": reindex},
        timeout=None,
    )
    r.raise_for_status()
    rprint(r.json())


@app.command()
def reindex(path: list[str] = typer.Argument(..., help="Paths/dirs to reindex")):
    """Force reindex and prune missing files."""
    r = httpx.post(
        f"{_base_url()}/reindex",
        json={"paths": list(path), "reindex": True},
        timeout=None,
    )
    r.raise_for_status()
    rprint(r.json())


@app.command()
def query(
    question: str = typer.Argument(...),
    top_k: int = typer.Option(None),
    final_k: int = typer.Option(None),
    raw: bool = typer.Option(False, help="Return raw JSON"),
):
    """Ask a grounded question."""
    r = httpx.post(
        f"{_base_url()}/chat",
        json={"query": question, "top_k": top_k, "final_k": final_k, "stream": False},
        timeout=None,
    )
    r.raise_for_status()
    data = r.json()
    if raw:
        rprint(data)
        return
    console.rule("Answer")
    console.print(data["answer"])
    console.rule("Citations")
    for c in data["citations"]:
        page = f" p.{c['page']}" if c.get("page") else ""
        console.print(f"[{c['index']}] {c['filename']}{page}  ({c['source_path']})")


@app.command()
def search(
    question: str = typer.Argument(...),
    top_k: int = typer.Option(10),
):
    """Raw retrieval without generation."""
    r = httpx.post(
        f"{_base_url()}/search",
        json={"query": question, "top_k": top_k},
        timeout=60.0,
    )
    r.raise_for_status()
    data = r.json()
    tbl = Table(title="hits")
    tbl.add_column("#"); tbl.add_column("score"); tbl.add_column("rerank")
    tbl.add_column("file"); tbl.add_column("preview")
    for i, h in enumerate(data["hits"], start=1):
        md = h["metadata"]
        rerank = f"{h.get('rerank_score'):.3f}" if h.get("rerank_score") is not None else "-"
        preview = (h["text"] or "").strip().replace("\n", " ")[:100]
        tbl.add_row(str(i), f"{h['score']:.3f}", rerank, md.get("filename", "?"), preview)
    console.print(tbl)


@app.command()
def healthcheck():
    """Probe Qdrant + llama.cpp services."""
    r = httpx.get(f"{_base_url()}/health", timeout=30.0)
    rprint(r.json())


@app.command()
def benchmark(
    dataset: str = typer.Option("adityarane/financial-qa-dataset", help="HF dataset id"),
    n: int = typer.Option(50, help="Number of QA pairs to evaluate"),
    ingest_dir: Path = typer.Option(
        Path("./data/financial_qa"), help="Where to materialise dataset context as .md files"
    ),
    split: str = typer.Option("train", help="HF dataset split"),
):
    """Benchmark: materialise a HF QA dataset as local docs, ingest, query, and score."""
    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_financial_qa.py"
    cmd = [
        sys.executable,
        str(script),
        "--dataset", dataset,
        "--n", str(n),
        "--ingest-dir", str(ingest_dir),
        "--split", split,
    ]
    rc = subprocess.call(cmd)
    if rc != 0:
        raise typer.Exit(rc)


@app.command(name="config")
def config_cmd():
    """Print resolved config."""
    r = httpx.get(f"{_base_url()}/config", timeout=10.0)
    rprint(json.loads(r.text))


if __name__ == "__main__":
    app()
