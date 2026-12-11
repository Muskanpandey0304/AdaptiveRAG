"""Build the search indexes from data/index/chunks.json.

Run as a script (`python -m src.indexer`) after `python -m src.ingest`.

The vectors go into the vector database (Qdrant, in data/index/qdrant): only
new or changed chunks are embedded, and removed ones are deleted. A flat FAISS
file with the same vectors is written next to it, so VECTOR_BACKEND=faiss works
without embedding again. BM25 is rebuilt from chunks.json when a Retriever loads.
"""

import hashlib
import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import (
    CHILD_OVERLAP,
    CHILD_TOKENS,
    CHUNK_OVERLAP,
    CHUNK_TOKENS,
    DOC_PREFIX,
    EMBED_DEVICE,
    EMBED_MODEL,
    VECTOR_BACKEND,
)
from src.ingest import contextualize
from src.vector_store import QdrantStore, point_ids

CHUNKS_PATH = Path("data/index/chunks.json")
QDRANT_PATH = Path("data/index/qdrant")  # the vector database (embedded mode)
FAISS_PATH = Path("data/index/faiss.index")
CENTROID_PATH = Path("data/index/centroid.npy")
META_PATH = Path("data/index/meta.json")  # what built the index (model, chunks hash, chunker settings)

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase + \\w+ tokenizer.

    Shared by indexing and querying (src/retrievers.py imports this) so
    BM25 sees the exact same vocabulary rules at search time as at build
    time -- a mismatch here would silently break retrieval.
    """
    return _TOKEN_RE.findall(text.lower())


def embed_passages(model: SentenceTransformer, chunks: list[dict], show_progress: bool = False) -> np.ndarray:
    """One unit-length vector per chunk.

    The query-side prefix is never used here -- these are passages (BGE's
    asymmetric prefix only applies to queries); DOC_PREFIX is the model's
    passage template, empty for BGE and "passage: " for E5. Embeddings are
    L2-normalized, which makes inner product equivalent to cosine similarity.
    """
    texts = [DOC_PREFIX + contextualize(chunk) for chunk in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=show_progress)
    return np.asarray(embeddings, dtype="float32")


def faiss_from_vectors(vectors: np.ndarray) -> faiss.Index:
    """A flat inner-product index over already normalized vectors, in order."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def build_vector_index(chunks: list[dict]) -> faiss.Index:
    """Embed every chunk and build a FAISS inner-product index over them."""
    model = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
    return faiss_from_vectors(embed_passages(model, chunks, show_progress=True))


def reusable_vectors(chunks_path: Path, faiss_path: Path, meta_path: Path) -> np.ndarray | None:
    """The vectors of an existing FAISS index, if it was built from exactly these
    chunks with this model, else None. Lets an index built before the vector
    database be loaded into it without embedding everything again."""
    if not (Path(faiss_path).exists() and Path(meta_path).exists()):
        return None
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    if meta.get("embed_model") != EMBED_MODEL or meta.get("chunks_sha256") != chunks_fingerprint(chunks_path):
        return None
    index = faiss.read_index(str(faiss_path))
    if index.ntotal != meta.get("n_chunks"):
        return None
    return index.reconstruct_n(0, index.ntotal)


def update_vector_database(chunks: list[dict], reuse: np.ndarray | None = None) -> np.ndarray:
    """Bring the vector database up to date with `chunks`; return all vectors in
    chunk order. `reuse` holds ready-made vectors for these chunks, if any."""
    store = QdrantStore(QDRANT_PATH)
    ids = point_ids(chunks, EMBED_MODEL, DOC_PREFIX)
    model: SentenceTransformer | None = None

    def embed(positions: list[int]) -> np.ndarray:
        nonlocal model
        if reuse is not None:
            return reuse[positions]
        if model is None:  # loaded only if there is something new to embed
            model = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
        return embed_passages(model, [chunks[i] for i in positions])

    added, removed = store.sync(chunks, ids, embed)
    source = " (vectors copied from the existing FAISS index)" if reuse is not None and added else ""
    print(f"Vector database: {added} added{source}, {removed} removed, {len(ids) - added} unchanged")
    return store.vectors(ids)


def chunks_fingerprint(chunks_path: Path) -> str:
    """SHA-256 of chunks.json. The vector index is positional, so it is only valid for
    exactly the chunks it was built from; the retriever compares this to refuse a stale one."""
    return hashlib.sha256(Path(chunks_path).read_bytes()).hexdigest()


def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    """Build a BM25 index over tokenized chunk texts."""
    tokenized_chunks = [tokenize(contextualize(chunk)) for chunk in chunks]
    return BM25Okapi(tokenized_chunks)


def compute_centroid(vector_index: faiss.Index) -> np.ndarray:
    """Average embedding across every chunk in `vector_index`, re-normalized
    to unit length.

    This is a corpus-level "what is this collection broadly about" signal,
    distinct from any single chunk's similarity to a query. A query whose
    embedding is far from this centroid is topically unlike the corpus as a
    whole, even if one stray chunk happens to score high against it (e.g. a
    benchmark paper's example Q&A pair that lexically resembles an unrelated
    question). Reconstructed directly from the index rather than
    re-embedding, since IndexFlatIP already stores the normalized vectors.
    """
    embeddings = vector_index.reconstruct_n(0, vector_index.ntotal)
    centroid = embeddings.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    return centroid.astype("float32")


def main() -> None:
    """CLI entry point: bring the indexes up to date with chunks.json."""
    if VECTOR_BACKEND not in ("qdrant", "faiss"):
        raise SystemExit(f"VECTOR_BACKEND must be 'qdrant' or 'faiss', not {VECTOR_BACKEND!r}.")
    if not CHUNKS_PATH.exists():
        print(f"{CHUNKS_PATH} not found. Run `python -m src.ingest` first.")
        return

    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    if not chunks:
        print(f"{CHUNKS_PATH} is empty. Add PDFs to data/raw/ and re-run ingest.")
        return

    if VECTOR_BACKEND == "qdrant":
        reuse = reusable_vectors(CHUNKS_PATH, FAISS_PATH, META_PATH)
        vector_index = faiss_from_vectors(update_vector_database(chunks, reuse))
    else:
        vector_index = build_vector_index(chunks)
    faiss.write_index(vector_index, str(FAISS_PATH))

    centroid = compute_centroid(vector_index)
    np.save(CENTROID_PATH, centroid)

    # BM25 is not saved: unpickling is fragile across rank_bm25 versions and unsafe
    # for a file from elsewhere, and rebuilding from chunks.json takes about a second.
    meta = {
        "backend": VECTOR_BACKEND,
        "embed_model": EMBED_MODEL,
        "n_chunks": len(chunks),
        "chunks_sha256": chunks_fingerprint(CHUNKS_PATH),
        "chunker": {"chunk_tokens": CHUNK_TOKENS, "chunk_overlap": CHUNK_OVERLAP,
                    "child_tokens": CHILD_TOKENS, "child_overlap": CHILD_OVERLAP},
    }
    META_PATH.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    stores = f"{QDRANT_PATH}, {FAISS_PATH}" if VECTOR_BACKEND == "qdrant" else f"{FAISS_PATH}"
    print(f"Indexed {len(chunks)} chunks -> {stores}, {CENTROID_PATH}, {META_PATH}")


if __name__ == "__main__":
    main()
