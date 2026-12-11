"""Vector, BM25, and hybrid (RRF-fused) retrieval over the built indexes."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import (
    CANDIDATES_K,
    DOC_PREFIX,
    EMBED_DEVICE,
    EMBED_MODEL,
    QUERY_PREFIX,
    RERANK_MODEL,
    RERANK_WITH_TITLE,
    RRF_K,
    SENTENCE_TOP_N,
    SENTENCE_WINDOW,
    VECTOR_BACKEND,
)
from src.indexer import (
    CENTROID_PATH,
    CHUNKS_PATH,
    FAISS_PATH,
    META_PATH,
    QDRANT_PATH,
    build_bm25_index,
    chunks_fingerprint,
    tokenize,
)
from src.ingest import _split_sentences, contextualize
from src.vector_store import FaissStore, QdrantStore, VectorStoreError, point_ids


@dataclass
class Hit:
    """One retrieved chunk plus its score under whichever method found it."""

    chunk_id: int
    score: float
    chunk: dict
    meta: dict = field(default_factory=dict)


def _fuse_rrf(ranked_id_lists: list[list[int]]) -> dict[int, float]:
    """Reciprocal Rank Fusion over several ranked ID lists.

    Each list contributes 1/(RRF_K + rank + 1) to an ID's score (rank
    counted from 0); an ID missing from a list simply contributes 0 from
    it. Summing means an ID ranked highly in *multiple* lists beats one
    ranked highly in only one, which is the whole point of fusing BM25 and
    vector search instead of picking one.
    """
    scores: dict[int, float] = {}
    for ranked_ids in ranked_id_lists:
        for rank, chunk_id in enumerate(ranked_ids):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    return scores


class Retriever:
    """Loads chunks and both indexes once, then serves all search methods.

    Relies on the invariant from src/ingest.py that chunk ids are exactly
    0..len(chunks)-1 in list order: a chunk's id doubles as its position in
    the BM25 index, and the vector store answers with the same positions.

    Vectors are searched in the vector database (see src/vector_store.py),
    or in a FAISS file if `faiss_path` is given or VECTOR_BACKEND="faiss".

    Parent-child: the indexes are built over small *child* chunks (each
    carries a `parent_id`); `to_parents` swaps retrieved children for their
    larger parent chunks, which is what the generator should read. If no
    parents.json sits next to chunks.json (an index built before this
    feature, or a plain test fixture), every chunk is simply its own parent.
    """

    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        faiss_path: Path | None = None,
        centroid_path: Path = CENTROID_PATH,
        parents_path: Path | None = None,
        meta_path: Path | None = None,
        backend: str | None = None,
        qdrant_path: Path | None = None,
    ) -> None:
        # An index built with one embedding model queried with another returns
        # plausible-looking nonsense, so fail loudly instead. Derived from
        # chunks_path (like parents_path) so test fixtures never see the real one.
        meta_path = Path(meta_path) if meta_path else Path(chunks_path).with_name(META_PATH.name)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            built_with = meta["embed_model"]
            built_from = meta.get("chunks_sha256")  # absent in indexes built before this check
            if built_from and built_from != chunks_fingerprint(chunks_path):
                raise VectorStoreError(
                    f"{chunks_path} changed since the index was built, so the vector index no longer "
                    "matches its chunks. Re-run `python -m src.indexer`."
                )
            if built_with != EMBED_MODEL:
                raise VectorStoreError(
                    f"Index was built with {built_with!r} but EMBED_MODEL is {EMBED_MODEL!r}. "
                    "Re-run `python -m src.indexer`, or set EMBED_MODEL to match the index."
                )
        with open(chunks_path, encoding="utf-8") as f:
            self.chunks: list[dict] = json.load(f)
        # Derived from chunks_path (not a global default) so a Retriever
        # pointed at a temp dir never picks up the real project's parents.
        parents_path = Path(parents_path) if parents_path else Path(chunks_path).with_name("parents.json")
        self.parents: list[dict] | None = None
        if parents_path.exists():
            with open(parents_path, encoding="utf-8") as f:
                self.parents = json.load(f)
        # Naming a faiss_path means "search that file": the tests and the PeerQA
        # benchmark build their own FAISS indexes.
        backend = backend or ("faiss" if faiss_path else VECTOR_BACKEND)
        self.store: FaissStore | QdrantStore
        if backend == "faiss":
            self.store = FaissStore(faiss_path or FAISS_PATH)
        elif backend == "qdrant":
            # Next to chunks.json, like parents.json and for the same reason.
            self.store = QdrantStore(qdrant_path or Path(chunks_path).with_name(QDRANT_PATH.name))
            self.store.attach(point_ids(self.chunks, EMBED_MODEL, DOC_PREFIX))
        else:
            raise ValueError(f"VECTOR_BACKEND must be 'qdrant' or 'faiss', not {backend!r}.")
        self.bm25_index = build_bm25_index(self.chunks)

        # Optional: indexes built before this feature existed won't have
        # one yet. centroid_similarity() raises a clear error rather than
        # silently returning a meaningless number if it's missing.
        self.centroid: np.ndarray | None = np.load(centroid_path) if Path(centroid_path).exists() else None

        # Both models are sizeable downloads/loads; only pay for them if a
        # method that actually needs them gets called.
        self._embed_model: SentenceTransformer | None = None
        self._reranker: CrossEncoder | None = None
        # Query embeddings by query string: a hybrid query needs the same
        # vector for the vector search and the centroid check, and eval reruns
        # repeat queries. Small and bounded; see _query_vector.
        self._query_vectors: dict[str, np.ndarray] = {}

    @property
    def embed_model(self) -> SentenceTransformer:
        if self._embed_model is None:
            self._embed_model = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
        return self._embed_model

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANK_MODEL, device=EMBED_DEVICE)
        return self._reranker

    def _query_vector(self, query: str) -> np.ndarray:
        """The normalized embedding of `query` (with the model's query prefix),
        computed once and reused by vector_search and centroid_similarity."""
        vector = self._query_vectors.get(query)
        if vector is None:
            encoded = self.embed_model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
            vector = np.asarray(encoded, dtype="float32")[0]
            if len(self._query_vectors) >= 256:  # evict the oldest; dicts keep insertion order
                self._query_vectors.pop(next(iter(self._query_vectors)))
            self._query_vectors[query] = vector
        return vector

    def vector_search(self, query: str, k: int) -> list[Hit]:
        """Embed `query` and return the k most similar chunks, best first.

        Scores are cosine similarities, whichever store is searched.
        """
        found = self.store.search(self._query_vector(query), k)
        return [Hit(chunk_id=i, score=score, chunk=self.chunks[i]) for i, score in found]

    def centroid_similarity(self, query: str) -> float:
        """Cosine similarity between `query` and the corpus's overall
        centroid embedding -- "is this topic broadly like my corpus at
        all," independent of whether any single chunk happens to match.

        Raises if the index was built before centroid.npy existed; the
        fix is re-running `python -m src.indexer`, not silently returning
        a meaningless number.
        """
        if self.centroid is None:
            raise RuntimeError(f"{CENTROID_PATH} not found. Re-run `python -m src.indexer` to build it.")
        return float(np.dot(self._query_vector(query), self.centroid))

    def bm25_search(self, query: str, k: int) -> list[Hit]:
        """Score every chunk with BM25 and return the top k, best first."""
        scores = self.bm25_index.get_scores(tokenize(query))
        top_indices = np.argsort(scores)[::-1][:k]
        return [Hit(chunk_id=int(i), score=float(scores[i]), chunk=self.chunks[i]) for i in top_indices]

    def hybrid_search(self, query: str, k: int) -> list[Hit]:
        """BM25 + vector search, fused with RRF.

        Pulls CANDIDATES_K from each (wider than k, so fusion has room to
        reorder) and keeps each hit's original vector cosine in
        hit.meta["vector_sim"] (0.0 if the chunk never showed up in the
        vector candidates) for the pipeline's confidence check later.
        """
        vector_hits = self.vector_search(query, CANDIDATES_K)
        bm25_hits = self.bm25_search(query, CANDIDATES_K)

        vector_sim_by_id = {hit.chunk_id: hit.score for hit in vector_hits}
        chunk_by_id = {hit.chunk_id: hit.chunk for hit in vector_hits + bm25_hits}

        rrf_scores = _fuse_rrf([[h.chunk_id for h in vector_hits], [h.chunk_id for h in bm25_hits]])
        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:k]

        return [
            Hit(
                chunk_id=chunk_id,
                score=rrf_scores[chunk_id],
                chunk=chunk_by_id[chunk_id],
                meta={"vector_sim": vector_sim_by_id.get(chunk_id, 0.0)},
            )
            for chunk_id in ranked_ids
        ]

    @property
    def _context_chunks(self) -> list[dict]:
        """The chunks the LLM reads: parents if present, else the chunks."""
        return self.parents if self.parents is not None else self.chunks

    def to_parents(self, hits: list[Hit]) -> list[Hit]:
        """Replace retrieved child hits with their parent chunks.

        Several children of one parent collapse into a single parent hit
        (kept at the position and score of the best-ranked child, so
        ranking and confidence are unchanged); the parent's chunk text is
        what reaches the generator. `hit.chunk_id` becomes the parent id,
        and `meta["child_id"]` records which child matched. A no-op when
        there are no parents.
        """
        if self.parents is None:
            return hits
        parent_hits: list[Hit] = []
        position_by_parent: dict[int, int] = {}
        for hit in hits:
            parent_id = hit.chunk["parent_id"]
            if parent_id in position_by_parent:
                existing = parent_hits[position_by_parent[parent_id]]
                # Fusion keeps the best vector cosine seen for the parent.
                if "vector_sim" in hit.meta:
                    existing.meta["vector_sim"] = max(existing.meta.get("vector_sim", 0.0), hit.meta["vector_sim"])
                continue
            position_by_parent[parent_id] = len(parent_hits)
            parent_hits.append(
                Hit(
                    chunk_id=parent_id,
                    score=hit.score,
                    chunk=self.parents[parent_id],
                    meta={**hit.meta, "child_id": hit.chunk_id},
                )
            )
        return parent_hits

    def expand_neighbors(self, hits: list[Hit], window: int = 1) -> list[Hit]:
        """Add each hit's immediately adjacent chunks (same source, within
        `window` positions on either side), so an answer split across a
        chunk boundary isn't missing half its context.

        Chunk ids are sequential within a source document (see
        src/ingest.py), so id-1/id+1 are physically adjacent chunks -- but
        only when they share the *same* source, since the last chunk of
        one PDF and the first chunk of the next happen to sit at adjacent
        ids too.

        A neighbor inherits its anchor hit's score (it was never scored by
        retrieval itself) and is tagged via hit.meta["neighbor_of"] so
        callers can tell an anchor from an added neighbor. Already-included
        ids are never duplicated. Hits are returned grouped by cluster in
        ascending chunk_id order (not retrieval-rank order), so the
        context reads like a contiguous passage.
        """
        context = self._context_chunks
        seen_ids = {hit.chunk_id for hit in hits}
        expanded: list[Hit] = []
        for hit in hits:
            cluster_ids = [hit.chunk_id]
            for offset in range(1, window + 1):
                for neighbor_id in (hit.chunk_id - offset, hit.chunk_id + offset):
                    if not (0 <= neighbor_id < len(context)):
                        continue
                    if context[neighbor_id]["source"] != hit.chunk["source"]:
                        continue
                    cluster_ids.append(neighbor_id)

            for neighbor_id in sorted(cluster_ids):
                if neighbor_id in seen_ids and neighbor_id != hit.chunk_id:
                    continue  # already added via an earlier cluster or another hit
                seen_ids.add(neighbor_id)
                if neighbor_id == hit.chunk_id:
                    expanded.append(hit)
                else:
                    expanded.append(
                        Hit(
                            chunk_id=neighbor_id,
                            score=hit.score,
                            chunk=context[neighbor_id],
                            meta={"neighbor_of": hit.chunk_id},
                        )
                    )
        return expanded

    def select_sentences(
        self, query: str, hits: list[Hit], top_n: int = SENTENCE_TOP_N, window: int = SENTENCE_WINDOW
    ) -> list[Hit]:
        """Shrink each hit's text to its most query-relevant sentences.

        Every sentence of every hit is scored against `query` with the
        cross-encoder; the `top_n` best overall are kept, each with `window`
        neighboring sentences either side (a number often sits one sentence
        from the sentence that names it). Hits keep their rank, source, page
        and id, so citations still point at the right parent; a hit with no
        selected sentence is dropped. Returns new Hits (the inputs are not
        modified); falls back to `hits` unchanged if there is nothing to score.
        """
        per_hit = [_split_sentences(hit.chunk["text"]) or [hit.chunk["text"]] for hit in hits]
        owners = [(hi, si) for hi, sentences in enumerate(per_hit) for si in range(len(sentences))]
        if not owners:
            return hits
        scores = self.reranker.predict([(query, per_hit[hi][si]) for hi, si in owners], batch_size=32)

        keep: list[set[int]] = [set() for _ in hits]
        for idx in np.argsort(scores)[::-1][:top_n]:
            hi, si = owners[int(idx)]
            keep[hi].update(j for j in range(si - window, si + window + 1) if 0 <= j < len(per_hit[hi]))

        return [
            Hit(
                chunk_id=hit.chunk_id,
                score=hit.score,
                chunk={**hit.chunk, "text": " ".join(per_hit[hi][j] for j in sorted(keep[hi]))},
                meta={**hit.meta, "compressed": True},
            )
            for hi, hit in enumerate(hits)
            if keep[hi]
        ]

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        """Re-score `hits` with a cross-encoder and return the top k.

        Returned scores are relevance probabilities in 0-1: this
        sentence-transformers version's CrossEncoder.predict already applies
        a sigmoid for single-label models like bge-reranker, so they are used
        as-is (applying another sigmoid squashes everything into 0.5-0.73 and
        wrecks any threshold). Verified: relevant pair ~0.998, irrelevant
        ~0.00004.

        The cross-encoder model is loaded lazily (only the first time
        rerank() is actually called) since most queries never use it.
        """
        if not hits:
            return []
        # RERANK_WITH_TITLE: show the cross-encoder the paper title too, so it
        # can tell which paper a passage is from (on by default, measured).
        passage = contextualize if RERANK_WITH_TITLE else (lambda chunk: chunk["text"])
        pairs = [(query, passage(hit.chunk)) for hit in hits]
        scores = self.reranker.predict(pairs)
        order = np.argsort(scores)[::-1][:k]
        return [
            Hit(chunk_id=hits[i].chunk_id, score=float(scores[i]), chunk=hits[i].chunk, meta=hits[i].meta)
            for i in order
        ]
