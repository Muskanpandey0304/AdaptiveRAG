"""Is the vector database complete, correct and searchable? Reads it, never changes it.

    python -m src.check_vector_db            # what is stored, and that search finds it (no model)
    python -m src.check_vector_db --deep     # also embeds a sample again and runs the evaluation questions
    python -m src.check_vector_db --report   # also writes eval/results_vector_db.md

Run it after `python -m src.indexer`, above all after adding or removing papers.
It exits with status 1 if a check fails. Like the app, it needs the database to
itself, so close the app first.
"""

import argparse
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from qdrant_client import models
from sentence_transformers import SentenceTransformer

from src.config import DOC_PREFIX, EMBED_MODEL, QDRANT_URL, RERANK_POOL_K, TOP_K
from src.indexer import (
    CENTROID_PATH,
    CHUNKS_PATH,
    FAISS_PATH,
    META_PATH,
    QDRANT_PATH,
    chunks_fingerprint,
    embed_passages,
)
from src.pipeline import _get_retriever
from src.retrieval_eval import OUT_PATH as RECORDED_PATH
from src.retrieval_eval import QUESTION_FILES, gold_hit
from src.retrievers import Retriever
from src.vector_store import PAYLOAD_FIELDS, QdrantStore, VectorStoreError, point_ids

REPORT_PATH = Path("eval/results_vector_db.md")
SEARCH_SAMPLE = 200  # chunks looked up by their own vector
DEEP_SAMPLE = 64  # chunks embedded again (about 20 seconds on a CPU)
_READ_BATCH = 256
_REBUILD = "Run `python -m src.indexer`."


@dataclass
class Check:
    name: str
    ok: bool | None  # None: not run
    detail: str

    @property
    def mark(self) -> str:
        return "skipped" if self.ok is None else "PASS" if self.ok else "FAIL"


def _sample(n: int, size: int) -> np.ndarray:
    """The same chunk positions on every run, so a failure can be repeated."""
    return np.sort(np.random.default_rng(0).choice(n, size=min(size, n), replace=False))


def check_database(
    store: QdrantStore, chunks: list[dict], ids: list[str], sample: int = SEARCH_SAMPLE
) -> tuple[list[Check], np.ndarray | None]:
    """The checks that need no embedding model, and the stored vectors in chunk
    order (None if the points and the chunks do not line up)."""
    if not store.exists():
        return [Check("Collection", False, f"no {store.collection!r} collection in {store.location}. {_REBUILD}")], None

    settings = store.client.get_collection(store.collection).config.params.vectors
    cosine = isinstance(settings, models.VectorParams) and settings.distance == models.Distance.COSINE
    size = settings.size if isinstance(settings, models.VectorParams) else None
    points = store.client.count(store.collection, exact=True).count
    stored = store.stored_ids()
    missing, extra = len(set(ids) - stored), len(stored - set(ids))
    lined_up = not (missing or extra)
    checks = [
        Check("Collection", cosine, f"vectors of {size} numbers, cosine distance" if cosine else f"unexpected settings: {settings}"),
        Check("Point count", points == len(chunks), f"{points} points for {len(chunks)} chunks"),
        Check(
            "Chunk IDs",
            lined_up,
            "every chunk has exactly one point" if lined_up else f"{missing} chunks have no point, {extra} points have no chunk. {_REBUILD}",
        ),
    ]
    if not lined_up:
        return checks + [Check(name, None, "needs every chunk to have its point") for name in ("Payloads", "Vectors", "Search")], None

    vectors: list[Any] = []
    payloads_differ = 0
    for start in range(0, len(ids), _READ_BATCH):
        batch = ids[start : start + _READ_BATCH]
        records = {
            str(record.id): record
            for record in store.client.retrieve(store.collection, ids=batch, with_payload=True, with_vectors=True)
        }
        for chunk, point_id in zip(chunks[start : start + _READ_BATCH], batch):
            record = records[point_id]
            if record.payload != {key: chunk.get(key) for key in PAYLOAD_FIELDS}:
                payloads_differ += 1
            vectors.append(record.vector)
    matrix = np.array(vectors, dtype="float32")

    lengths = np.linalg.norm(matrix, axis=1)
    unit = bool(np.isfinite(matrix).all() and np.abs(lengths - 1).max() < 1e-3)
    checks += [
        Check(
            "Payloads",
            payloads_differ == 0,
            f"all {len(ids)} points hold the source, page, title and text of their chunk"
            if not payloads_differ
            else f"{payloads_differ} points differ from their chunk",
        ),
        Check(
            "Vectors",
            unit,
            f"{len(ids)} vectors, all finite, length {lengths.min():.4f} to {lengths.max():.4f}"
            if unit
            else f"not all finite and of length 1 (lengths {lengths.min():.4f} to {lengths.max():.4f})",
        ),
    ]

    store.attach(ids)
    positions = _sample(len(ids), sample)
    lost = 0
    for position in positions:
        found = store.search(matrix[position], 3)
        scores = [score for _, score in found]
        # Chunks with identical vectors (mostly duplicated passages) may come back in either order.
        first_is_it = bool(found) and np.allclose(matrix[found[0][0]], matrix[position], atol=1e-6)
        if not (first_is_it and scores[0] > 0.9999 and scores == sorted(scores, reverse=True)):
            lost += 1
    checks.append(
        Check(
            "Search",
            lost == 0,
            f"{len(positions)} chunks searched by their own vector: " + ("all came back first" if not lost else f"{lost} did not"),
        )
    )
    return checks, matrix


def check_files(
    chunks: list[dict], matrix: np.ndarray, chunks_path: Path, faiss_path: Path, centroid_path: Path, meta_path: Path
) -> list[Check]:
    """The files the indexer writes beside the database, against the vectors in it."""
    checks = []

    if Path(meta_path).exists():
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        problems = []
        if meta.get("n_chunks") != len(chunks):
            problems.append(f"it records {meta.get('n_chunks')} chunks, there are {len(chunks)}")
        if meta.get("chunks_sha256") != chunks_fingerprint(chunks_path):
            problems.append("chunks.json changed after it was written")
        if meta.get("embed_model") != EMBED_MODEL:
            problems.append(f"it was built with {meta.get('embed_model')}, EMBED_MODEL is {EMBED_MODEL}")
        detail = "meta.json matches chunks.json and EMBED_MODEL" if not problems else f"meta.json: {'; '.join(problems)}. {_REBUILD}"
        checks.append(Check("Index record", not problems, detail))
    else:
        checks.append(Check("Index record", False, f"{meta_path} not found. {_REBUILD}"))

    if Path(faiss_path).exists():
        index = faiss.read_index(str(faiss_path))
        same = (
            index.d == matrix.shape[1]
            and index.ntotal == len(matrix)
            and bool(np.abs(index.reconstruct_n(0, index.ntotal) - matrix).max() < 1e-5)
        )
        detail = (
            "faiss.index holds the same vectors, so VECTOR_BACKEND=faiss gives the same results"
            if same
            else f"faiss.index does not hold the database's vectors. {_REBUILD}"
        )
        checks.append(Check("FAISS copy", same, detail))
    else:
        checks.append(Check("FAISS copy", False, f"{faiss_path} not found. {_REBUILD}"))

    if Path(centroid_path).exists():
        mean = matrix.mean(axis=0)
        centroid = np.load(centroid_path)
        similarity = float(np.dot(centroid, mean / np.linalg.norm(mean))) if centroid.shape == mean.shape else 0.0
        checks.append(
            Check(
                "Centroid",
                similarity > 0.99999,
                f"centroid.npy is the centre of the stored vectors (cosine {similarity:.6f})"
                if similarity > 0.99999
                else f"centroid.npy is not the centre of the stored vectors (cosine {similarity:.6f}). {_REBUILD}",
            )
        )
    else:
        checks.append(Check("Centroid", False, f"{centroid_path} not found. {_REBUILD}"))
    return checks


def check_fresh_embeddings(
    model: SentenceTransformer, chunks: list[dict], matrix: np.ndarray, sample: int = DEEP_SAMPLE
) -> Check:
    """Embed a sample of chunks again and compare. A vector stored under the wrong
    chunk still finds itself, so it passes every other check but not this one."""
    positions = _sample(len(chunks), sample)
    fresh = embed_passages(model, [chunks[i] for i in positions])
    lowest = float((fresh * matrix[positions]).sum(axis=1).min())
    detail = f"{len(positions)} chunks embedded again with {EMBED_MODEL}: lowest cosine to the stored vector {lowest:.6f}"
    return Check("Fresh embeddings", lowest > 0.999, detail if lowest > 0.999 else f"{detail}. Vectors are under the wrong chunks, or the model changed")


def recorded_hybrid_hit(report: str, name: str) -> float | None:
    """The hybrid hit@5 that `src.retrieval_eval` recorded for a question set."""
    section = re.search(rf"^## {re.escape(name)} \(.*?(?=^## |\Z)", report, re.S | re.M)
    row = re.search(r"^\| hybrid \| ([\d.]+) \|", section.group(0), re.M) if section else None
    return float(row.group(1)) if row else None


def check_questions(retriever: Retriever, recorded: str) -> list[Check]:
    """Hybrid hit@5 on the evaluation questions, against what was recorded for them."""
    checks = []
    for name, path in QUESTION_FILES.items():
        questions = [q for q in json.loads(Path(path).read_text(encoding="utf-8")) if q["type"] != "general"]
        found = [
            gold_hit(retriever.to_parents(retriever.hybrid_search(q["question"], RERANK_POOL_K))[:TOP_K], q)
            for q in questions
        ]
        rate = sum(found) / max(len(found), 1)
        before = recorded_hybrid_hit(recorded, name)
        text = f"hybrid hit@5 {rate:.3f} on {len(found)} {name} questions"
        if before is None:
            checks.append(Check(f"Questions ({name})", None, f"{text}; nothing in {RECORDED_PATH.as_posix()} to compare with"))
        else:
            checks.append(
                Check(f"Questions ({name})", rate >= before - 0.02, f"{text}; recorded in {RECORDED_PATH.as_posix()}: {before:.3f}")
            )
    return checks


def deep_checks(chunks: list[dict], matrix: np.ndarray | None) -> list[Check]:
    """The checks that load the embedding model."""
    try:
        retriever = _get_retriever()
    except (FileNotFoundError, VectorStoreError) as error:
        return [Check("App retriever", False, f"the app could not open the database: {error}")]
    checks = [Check("App retriever", True, "the retriever the app uses opens the database and accepts it")]
    if matrix is not None:
        checks.append(check_fresh_embeddings(retriever.embed_model, chunks, matrix))
    recorded = RECORDED_PATH.read_text(encoding="utf-8") if RECORDED_PATH.exists() else ""
    return checks + check_questions(retriever, recorded)


def render(checks: list[Check], n_chunks: int, deep: bool) -> str:
    """The results as a Markdown report."""
    command = "python -m src.check_vector_db" + (" --deep" if deep else "")
    lines = [
        "# Vector database check",
        "",
        f"`{command}` on {date.today().isoformat()}: {n_chunks} chunks in `{QDRANT_PATH.as_posix()}`, embedded with {EMBED_MODEL}.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    lines += [f"| {check.name} | {check.mark} | {check.detail} |" for check in checks]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: run the checks, print them, exit with status 1 if one failed."""
    parser = argparse.ArgumentParser(description="Check that the vector database is complete, correct and searchable.")
    parser.add_argument("--deep", action="store_true", help="also embed a sample again and run the evaluation questions")
    parser.add_argument("--report", action="store_true", help=f"write the results to {REPORT_PATH.as_posix()}")
    args = parser.parse_args(argv)

    if not Path(CHUNKS_PATH).exists():
        raise SystemExit(f"{CHUNKS_PATH} not found. Run `python -m src.ingest`, then `python -m src.indexer`.")
    if not QDRANT_URL and not Path(QDRANT_PATH).exists():  # opening it would create an empty one
        raise SystemExit(f"{QDRANT_PATH} not found. {_REBUILD}")
    chunks = json.loads(Path(CHUNKS_PATH).read_text(encoding="utf-8"))
    try:
        store = QdrantStore(QDRANT_PATH)
    except VectorStoreError as error:
        raise SystemExit(str(error)) from error

    checks, matrix = check_database(store, chunks, point_ids(chunks, EMBED_MODEL, DOC_PREFIX))
    if matrix is not None:
        checks += check_files(chunks, matrix, CHUNKS_PATH, FAISS_PATH, CENTROID_PATH, META_PATH)
    if args.deep:
        checks += deep_checks(chunks, matrix)

    for check in checks:
        print(f"{check.mark:<9}{check.name:<22}{check.detail}")
    failed = sum(check.ok is False for check in checks)
    skipped = sum(check.ok is None for check in checks)
    print(f"\n{len(checks) - failed - skipped} passed, {failed} failed, {skipped} skipped")
    if args.report:
        REPORT_PATH.write_text(render(checks, len(chunks), args.deep), encoding="utf-8")
        print(f"Wrote {REPORT_PATH}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
