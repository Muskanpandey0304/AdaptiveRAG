"""Where the chunk vectors live and how they are searched.

Two stores with the same `search(vector, k) -> [(position, score)]` method, where
`position` is the chunk's index in chunks.json:

  * QdrantStore (default): a vector database. It runs inside this process from a
    folder (no server), or against a Qdrant server when QDRANT_URL is set. Each
    chunk is one point (vector, source, page, title, text) under an ID derived
    from its content, so an update embeds only what changed.
  * FaissStore: one flat index file, rebuilt as a whole. Used by the tests, the
    PeerQA benchmark's per-paper indexes, and VECTOR_BACKEND=faiss.

Both do exact cosine search over the same normalized vectors.
"""

import atexit
import json
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import faiss
import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from src.config import QDRANT_COLLECTION, QDRANT_URL
from src.ingest import contextualize

_BATCH = 256  # chunks embedded and written per step
PAYLOAD_FIELDS = ("source", "page", "title", "text")  # what a point keeps of its chunk, besides the vector
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "adaptive-rag/chunk")
_UPDATE_HINT = "Run `python -m src.indexer` to update it."

_clients: dict[str, QdrantClient] = {}


class VectorStoreError(RuntimeError):
    """The vector database cannot be used as it is; the message says what to do."""


class FaissStore:
    """A flat inner-product index read from a file."""

    def __init__(self, path: Path) -> None:
        self.index = faiss.read_index(str(path))

    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        """The k most similar chunks as (position, cosine), best first."""
        scores, positions = self.index.search(vector[None, :], k)  # FAISS wants a 2-D batch
        return [(int(p), float(s)) for p, s in zip(positions[0], scores[0]) if p != -1]  # -1 pads k > size


def point_ids(chunks: list[dict], model: str, prefix: str) -> list[str]:
    """A stable ID per chunk, derived from what its vector and metadata are made of.

    The same chunk gets the same ID on every run, wherever it sits in
    chunks.json, so an update only has to embed the chunks whose ID is new.
    A different embedding model or passage prefix changes every ID. Identical
    chunks (same text on the same page) are told apart by the order they come in.
    """
    seen: Counter[str] = Counter()
    ids = []
    for chunk in chunks:
        content = json.dumps([model, prefix, contextualize(chunk), chunk["source"], chunk["page"]])
        ids.append(str(uuid.uuid5(_ID_NAMESPACE, f"{content}{seen[content]}")))
        seen[content] += 1
    return ids


def _connect(path: Path, url: str) -> QdrantClient:
    """One client per database for the whole process: the embedded database locks
    its folder, so a second client on it, even in the same process, is refused."""
    key = url or str(Path(path).resolve())
    if key not in _clients:
        if url:
            _clients[key] = QdrantClient(url=url)
        else:
            try:
                _clients[key] = QdrantClient(path=key)
            except RuntimeError as error:
                if "already accessed" not in str(error):
                    raise
                raise VectorStoreError(
                    f"The vector database in {path} is open in another process (the app, or an eval run). "
                    "Close that one first, or run a Qdrant server and set QDRANT_URL."
                ) from error
    return _clients[key]


@atexit.register
def close_all() -> None:
    """Close every open database (releases the folder lock)."""
    while _clients:
        _clients.popitem()[1].close()


class QdrantStore:
    """One Qdrant collection holding the chunks of one corpus."""

    def __init__(self, path: Path, url: str | None = None, collection: str = QDRANT_COLLECTION) -> None:
        url = QDRANT_URL if url is None else url
        self.client = _connect(path, url)
        self.collection = collection
        self.location = url or str(path)
        # The embedded database always searches exactly. A server has to be told,
        # or it may answer from its approximate (HNSW) index.
        self._search_params = models.SearchParams(exact=True) if url else None
        self._positions: dict[str, int] = {}

    def exists(self) -> bool:
        try:
            return self.client.collection_exists(self.collection)
        except ResponseHandlingException as error:
            raise VectorStoreError(
                f"Could not reach the Qdrant server at {self.location}. "
                "Start it, or unset QDRANT_URL to use the embedded database."
            ) from error

    def stored_ids(self) -> set[str]:
        """The ID of every point in the collection (empty if there is none yet)."""
        ids: set[str] = set()
        if not self.exists():
            return ids
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=4096, offset=offset, with_payload=False, with_vectors=False
            )
            ids.update(str(point.id) for point in points)
            if offset is None:
                return ids

    def attach(self, ids: list[str]) -> None:
        """Get ready to search; `ids` are the chunks' IDs in chunks.json order.

        Refuses a database that does not hold exactly those chunks, because its
        hits would be missing some text or point at text that is gone.
        """
        if not self.exists():
            raise FileNotFoundError(f"No {self.collection!r} collection in {self.location}. {_UPDATE_HINT}")
        stored = self.stored_ids()
        missing, extra = len(set(ids) - stored), len(stored - set(ids))
        if missing or extra:
            raise VectorStoreError(
                f"The vector database in {self.location} is out of date: {missing} chunks are not in it "
                f"and {extra} in it no longer exist. {_UPDATE_HINT}"
            )
        self._positions = {point_id: position for position, point_id in enumerate(ids)}

    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        """The k most similar chunks as (position, cosine), best first. Call attach() first."""
        found = self.client.query_points(
            self.collection, query=vector.tolist(), limit=k, with_payload=False, search_params=self._search_params
        )
        return [(self._positions[str(point.id)], float(point.score)) for point in found.points]

    def sync(self, chunks: list[dict], ids: list[str], embed: Callable[[list[int]], np.ndarray]) -> tuple[int, int]:
        """Make the collection hold exactly `chunks`; return (added, removed).

        Only chunks whose ID is new are passed (as positions) to `embed` and
        written; chunks that are gone are deleted; the rest are left alone. Each
        batch is saved as it is done, so an interrupted run carries on from there.
        """
        stored = self.stored_ids()
        stale: list[int | str | uuid.UUID] = sorted(stored - set(ids))
        if stale:
            self.client.delete(self.collection, points_selector=models.PointIdsList(points=stale))

        new = [position for position, point_id in enumerate(ids) if point_id not in stored]
        new.sort(key=lambda position: len(chunks[position]["text"]))  # similar lengths pad less
        for start in range(0, len(new), _BATCH):
            positions = new[start : start + _BATCH]
            vectors = embed(positions)
            if start == 0:
                self._ensure_collection(vectors.shape[1])
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=ids[position],
                        vector=vector.tolist(),
                        payload={key: chunks[position].get(key) for key in PAYLOAD_FIELDS},
                    )
                    for position, vector in zip(positions, vectors)
                ],
            )
            if len(new) > _BATCH:
                print(f"  {start + len(positions)}/{len(new)} chunks written", flush=True)
        return len(new), len(stale)

    def vectors(self, ids: list[str]) -> np.ndarray:
        """The stored vectors, in the order of `ids`."""
        by_id = {}
        for start in range(0, len(ids), _BATCH):
            for point in self.client.retrieve(
                self.collection, ids=ids[start : start + _BATCH], with_payload=False, with_vectors=True
            ):
                by_id[str(point.id)] = point.vector
        return np.array([by_id[point_id] for point_id in ids], dtype="float32")

    def _ensure_collection(self, size: int) -> None:
        """Create the collection for vectors of `size`, replacing one of another
        size (a different embedding model, so none of its points could be kept)."""
        if self.exists():
            params = self.client.get_collection(self.collection).config.params.vectors
            if isinstance(params, models.VectorParams) and params.size == size:
                return
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE)
        )
