"""Tests for src/vector_store.py and the way the indexer and Retriever use it.

No embedding model is loaded: vectors are made up from a hash of the text
(unit length), so these run in CI. They check storage, updates and search,
not whether similar texts get similar vectors.
"""

import hashlib
import json
from functools import partial

import faiss
import numpy as np
import pytest
from qdrant_client import QdrantClient

import src.indexer as indexer
import src.vector_store as vector_store
from src.config import DOC_PREFIX
from src.ingest import contextualize
from src.retrievers import Retriever
from src.vector_store import FaissStore, QdrantStore, VectorStoreError, point_ids

DIM = 16


@pytest.fixture(autouse=True)
def embedded_mode(monkeypatch):
    """Never touch a real server, and release folder locks after each test."""
    monkeypatch.setattr(vector_store, "QDRANT_URL", "")
    yield
    vector_store.close_all()


def _vector(text: str, dim: int = DIM) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
    vector = np.random.default_rng(seed).normal(size=dim)
    return (vector / np.linalg.norm(vector)).astype("float32")


def _chunks(*names: str) -> list[dict]:
    return [{"id": i, "text": f"text about {name}", "source": "a.pdf", "page": 1, "title": "T"} for i, name in enumerate(names)]


def _many(n: int) -> list[dict]:
    return _chunks(*(f"topic {i}" for i in range(n)))


class Embedder:
    """Stands in for the embedding model and remembers what it was asked for."""

    def __init__(self, chunks: list[dict], dim: int = DIM) -> None:
        self.chunks, self.dim = chunks, dim
        self.embedded: list[str] = []

    def __call__(self, positions: list[int]) -> np.ndarray:
        self.embedded += [self.chunks[i]["text"] for i in positions]
        return np.stack([_vector(self.chunks[i]["text"], self.dim) for i in positions])


def _synced(path, chunks: list[dict], model: str = "m") -> tuple[QdrantStore, list[str]]:
    store, ids = QdrantStore(path), point_ids(chunks, model, "")
    store.sync(chunks, ids, Embedder(chunks))
    store.attach(ids)
    return store, ids


def test_point_ids_are_stable_and_tell_duplicates_apart() -> None:
    chunks = _chunks("cats", "dogs", "cats")
    ids = point_ids(chunks, "m", "")
    assert len(set(ids)) == 3
    assert point_ids(chunks, "m", "") == ids
    assert point_ids(chunks[1:2], "m", "") == ids[1:2]  # position does not matter
    assert not set(point_ids(chunks, "other-model", "")) & set(ids)
    assert not set(point_ids(chunks, "m", "passage: ")) & set(ids)


def test_search_finds_a_chunk_by_its_own_vector(tmp_path) -> None:
    chunks = _many(20)
    store, _ = _synced(tmp_path / "db", chunks)
    position, score = store.search(_vector(chunks[7]["text"]), 3)[0]
    assert position == 7
    assert score == pytest.approx(1.0, abs=1e-5)


def test_each_point_carries_the_chunk_metadata(tmp_path) -> None:
    chunks = _chunks("cats")
    store, ids = _synced(tmp_path / "db", chunks)
    payload = store.client.retrieve(store.collection, ids=ids)[0].payload
    assert payload == {"source": "a.pdf", "page": 1, "title": "T", "text": "text about cats"}


def test_second_sync_embeds_nothing(tmp_path) -> None:
    chunks = _many(5)
    store, ids = _synced(tmp_path / "db", chunks)
    embedder = Embedder(chunks)
    assert store.sync(chunks, ids, embedder) == (0, 0)
    assert embedder.embedded == []


def test_sync_embeds_only_new_chunks_and_drops_removed_ones(tmp_path) -> None:
    store, _ = _synced(tmp_path / "db", _chunks("cats", "dogs", "owls"))
    updated = _chunks("bees", "cats", "owls")  # one added at the front (positions shift), one removed
    ids, embedder = point_ids(updated, "m", ""), Embedder(updated)

    assert store.sync(updated, ids, embedder) == (1, 1)
    assert embedder.embedded == ["text about bees"]

    store.attach(ids)
    assert store.search(_vector("text about owls"), 1)[0][0] == 2
    assert len(store.search(_vector("text about owls"), 10)) == 3


def test_changing_the_embedding_model_replaces_the_collection(tmp_path) -> None:
    chunks = _many(4)
    store, _ = _synced(tmp_path / "db", chunks)
    ids = point_ids(chunks, "bigger-model", "")
    assert store.sync(chunks, ids, Embedder(chunks, dim=DIM * 2)) == (4, 4)
    assert store.vectors(ids).shape == (4, DIM * 2)


def test_vectors_come_back_in_chunk_order(tmp_path) -> None:
    chunks = _many(300)  # more than one write batch
    store, ids = _synced(tmp_path / "db", chunks)
    expected = np.stack([_vector(c["text"]) for c in chunks])
    assert np.allclose(store.vectors(ids), expected, atol=1e-6)


def test_ranks_exactly_like_faiss(tmp_path) -> None:
    chunks = _many(300)
    store, ids = _synced(tmp_path / "db", chunks)
    path = tmp_path / "faiss.index"
    faiss.write_index(indexer.faiss_from_vectors(store.vectors(ids)), str(path))
    flat = FaissStore(path)

    for i in range(10):
        query = _vector(f"question {i}")
        from_database, from_faiss = store.search(query, 30), flat.search(query, 30)
        assert [p for p, _ in from_database] == [p for p, _ in from_faiss]
        assert [s for _, s in from_database] == pytest.approx([s for _, s in from_faiss], abs=1e-5)


def test_database_survives_closing_and_reopening(tmp_path) -> None:
    chunks = _many(5)
    _, ids = _synced(tmp_path / "db", chunks)
    vector_store.close_all()
    reopened = QdrantStore(tmp_path / "db")
    reopened.attach(ids)
    assert reopened.search(_vector(chunks[3]["text"]), 1)[0][0] == 3


def test_refuses_an_out_of_date_database(tmp_path) -> None:
    chunks = _many(5)
    store, _ = _synced(tmp_path / "db", chunks)
    with pytest.raises(VectorStoreError, match="1 chunks are not in it and 0"):
        store.attach(point_ids(_many(6), "m", ""))
    with pytest.raises(VectorStoreError, match="out of date"):
        store.attach(point_ids(chunks[:-1], "m", ""))


def test_a_missing_database_is_reported_as_a_missing_file(tmp_path) -> None:
    """app.py already turns FileNotFoundError into "run ingest and indexer"."""
    with pytest.raises(FileNotFoundError):
        QdrantStore(tmp_path / "db").attach(["x"])


def test_database_open_elsewhere_gives_a_clear_error(tmp_path) -> None:
    other = QdrantClient(path=str(tmp_path / "db"))  # stands in for another process
    try:
        with pytest.raises(VectorStoreError, match="open in another process"):
            QdrantStore(tmp_path / "db")
    finally:
        other.close()


def test_unreachable_server_gives_a_clear_error(tmp_path, monkeypatch) -> None:
    # Skip the client's background version check: it would warn during a later test.
    monkeypatch.setattr(vector_store, "QdrantClient", partial(QdrantClient, check_compatibility=False))
    store = QdrantStore(tmp_path / "db", url="http://127.0.0.1:9")  # nothing listens on port 9
    with pytest.raises(VectorStoreError, match="Could not reach"):
        store.attach(["x"])


# --- indexer + Retriever, with a fake embedding model -----------------------


class FakeModel:
    encoded: list[str] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        FakeModel.encoded += texts
        return np.stack([_vector(t) for t in texts])


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point the indexer at an empty folder and give it the fake model."""
    for name, filename in [("CHUNKS_PATH", "chunks.json"), ("FAISS_PATH", "faiss.index"),
                           ("CENTROID_PATH", "centroid.npy"), ("META_PATH", "meta.json"), ("QDRANT_PATH", "qdrant")]:
        monkeypatch.setattr(indexer, name, tmp_path / filename)
    monkeypatch.setattr(indexer, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(indexer, "VECTOR_BACKEND", "qdrant")
    FakeModel.encoded = []
    return tmp_path


def _write(project, chunks: list[dict]) -> None:
    (project / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")


def _open(project) -> Retriever:
    return Retriever(chunks_path=project / "chunks.json", centroid_path=project / "centroid.npy", backend="qdrant")


def test_indexer_fills_the_database_and_the_retriever_searches_it(project, monkeypatch) -> None:
    chunks = _chunks("cats", "dogs", "owls")
    _write(project, chunks)
    indexer.main()

    retriever = _open(project)
    # A "query" whose vector is exactly the second chunk's passage vector.
    monkeypatch.setattr(retriever, "_query_vector", lambda query: _vector(DOC_PREFIX + contextualize(chunks[1])))
    assert retriever.vector_search("dogs", 2)[0].chunk_id == 1
    assert faiss.read_index(str(project / "faiss.index")).ntotal == 3  # the fallback copy
    assert json.loads((project / "meta.json").read_text(encoding="utf-8"))["backend"] == "qdrant"


def test_indexer_update_embeds_only_what_changed(project) -> None:
    _write(project, _chunks("cats", "dogs"))
    indexer.main()
    FakeModel.encoded = []

    _write(project, _chunks("cats", "dogs", "owls"))
    with pytest.raises(VectorStoreError):
        _open(project)  # chunks changed but not re-indexed yet
    indexer.main()

    assert len(FakeModel.encoded) == 1 and "owls" in FakeModel.encoded[0]
    assert len(_open(project).chunks) == 3


def test_indexer_loads_an_existing_faiss_index_without_embedding(project, monkeypatch) -> None:
    _write(project, _chunks("cats", "dogs", "owls"))
    monkeypatch.setattr(indexer, "VECTOR_BACKEND", "faiss")
    indexer.main()
    FakeModel.encoded = []

    monkeypatch.setattr(indexer, "VECTOR_BACKEND", "qdrant")
    indexer.main()

    assert FakeModel.encoded == []
    assert len(_open(project).chunks) == 3
