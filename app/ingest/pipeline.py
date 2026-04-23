"""End-to-end ingestion: discover -> load -> split -> embed -> upsert (Qdrant)."""
from __future__ import annotations

import fnmatch
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from app.config import Settings
from app.ingest.dedup import document_id_for, sha256_file
from app.ingest.loader import load_file, supported_extensions
from app.ingest.splitter import Chunk, Splitter
from app.ingest.state import IngestState
from app.retrieval.embedder import QwenEmbedder
from app.retrieval.vector_store import VectorStore
from app.utils.logging import get_logger

log = get_logger("ingest")


@dataclass
class IngestReport:
    scanned: int = 0
    loaded: int = 0
    skipped_unchanged: int = 0
    skipped_unsupported: int = 0
    reindexed: int = 0
    removed: int = 0
    chunks_written: int = 0
    errors: list[str] = field(default_factory=list)


def _matches(path: Path, patterns: list[str]) -> bool:
    rel = str(path)
    return any(fnmatch.fnmatch(rel, pat) for pat in patterns)


def _discover(roots: Iterable[Path], include: list[str], exclude: list[str]) -> list[Path]:
    out: list[Path] = []
    supported = supported_extensions()
    for root in roots:
        if root.is_file():
            if root.suffix.lower() in supported:
                out.append(root)
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in supported:
                continue
            rel = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
            if include and not any(fnmatch.fnmatch(rel, pat) for pat in include):
                continue
            if exclude and any(fnmatch.fnmatch(rel, pat) for pat in exclude):
                continue
            out.append(p)
    return sorted(set(out))


class IngestPipeline:
    def __init__(self, settings: Settings, embedder: QwenEmbedder, store: VectorStore):
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.state = IngestState(settings.ingest_state_db)
        self.splitter = Splitter(
            chunk_size_tokens=settings.ingest_chunk_size,
            chunk_overlap_tokens=settings.ingest_chunk_overlap,
        )

    def ingest(self, paths: list[str], *, reindex: bool = False) -> IngestReport:
        self.store.ensure_collection()
        include = [g for g in self.settings.include_globs if g]
        exclude = [g for g in self.settings.exclude_globs if g]
        roots = [Path(p).expanduser().resolve() for p in paths]
        discovered = _discover(roots, include=include, exclude=exclude)
        report = IngestReport(scanned=len(discovered))

        seen_paths: set[str] = set()
        batch_chunks: list[Chunk] = []
        batch_limit = self.settings.ingest_batch_size

        for fp in discovered:
            try:
                spath = str(fp)
                seen_paths.add(spath)
                st = fp.stat()
                checksum = sha256_file(fp)
                existing = self.state.get(spath)
                unchanged = (
                    existing is not None
                    and existing["checksum"] == checksum
                    and existing["size"] == st.st_size
                    and not reindex
                )
                if unchanged:
                    report.skipped_unchanged += 1
                    continue

                if existing is not None:
                    # remove old chunks for this document before re-inserting
                    self.store.delete_by_document_id(existing["document_id"])
                    report.reindexed += 1

                docs = load_file(fp)
                if not docs:
                    continue
                report.loaded += 1
                document_id = document_id_for(fp, checksum)
                chunks_for_file: list[Chunk] = []
                for loaded in docs:
                    md_base = {
                        "document_id": document_id,
                        "source_path": spath,
                        "filename": fp.name,
                        "file_type": fp.suffix.lower().lstrip("."),
                        "checksum": checksum,
                        "modified_time": st.st_mtime,
                        **loaded.metadata,
                    }
                    chunks_for_file.extend(self.splitter.split(loaded.text, md_base))

                for c in chunks_for_file:
                    c.metadata["chunk_id"] = str(uuid.uuid4())
                batch_chunks.extend(chunks_for_file)

                self.state.upsert(
                    path=spath,
                    checksum=checksum,
                    size=st.st_size,
                    mtime=st.st_mtime,
                    document_id=document_id,
                    chunk_count=len(chunks_for_file),
                )

                if len(batch_chunks) >= batch_limit:
                    written = self._flush(batch_chunks)
                    report.chunks_written += written
                    batch_chunks = []
            except Exception as e:  # noqa: BLE001
                report.errors.append(f"{fp}: {e!r}")
                log.warning("ingest.file_error", path=str(fp), err=str(e))

        if batch_chunks:
            report.chunks_written += self._flush(batch_chunks)

        # delete handling: files present in state but not in this scan (only for full-sweep reindex)
        if reindex:
            for known in self.state.all_paths():
                if known not in seen_paths and not Path(known).exists():
                    doc_id = self.state.delete(known)
                    if doc_id:
                        self.store.delete_by_document_id(doc_id)
                        report.removed += 1
        return report

    def _flush(self, chunks: list[Chunk]) -> int:
        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_documents(texts)
        payloads = [c.metadata | {"text": c.text} for c in chunks]
        ids = [c.metadata["chunk_id"] for c in chunks]
        self.store.upsert(ids=ids, vectors=vectors, payloads=payloads)
        log.info("ingest.flush", count=len(chunks))
        return len(chunks)
