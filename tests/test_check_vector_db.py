"""Tests for src/check_vector_db.py: a healthy database passes, and each kind of damage is reported.

As in tests/test_vector_store.py, no embedding model is loaded: vectors are made up from a hash of the text.
"""

import json
from types import SimpleNamespace

import faiss
import numpy as np
import pytest
from qdrant_client import models

import src.check_vector_db as check_vector_db
import src.indexer as indexer
import src.vector_store as vector_store
from src.check_vector_db import Check, check_database, check_files, check_fresh_embeddings, recorded_hybrid_hit
from src.config import DOC_PREFIX, EMBED_MODEL
from src.vector_store import QdrantStore, point_ids
from tests.test_vector_store import FakeModel, _many, _vector

FILES = [("CHUNKS_PATH", "chunks.json"), ("FAISS_PATH", "faiss.index"), ("CENTROID_PATH", "centroid.npy"),
         ("META_PATH", "meta.json"), ("QDRANT_PATH", "qdrant")]
FAST_CHECKS = {"Collection", "Point count", "Chunk IDs", "Payloads", "Vectors", "Search", "Index record", "FAISS copy", "Centroid"}


@pytest.fixture(autouse=True)
def embedded_mode(monkeypatch):
    """Never touch a real server, and release folder locks after each test."""
    monkeypatch.setattr(vector_store, "QDRANT_URL", "")
    monkeypatch.setattr(check_vector_db, "QDRANT_URL", "")
    yield
    vector_store.close_all()


@pytest.fixture
def built(tmp_path, monkeypatch):
    """A small project indexed by the real indexer with the fake model."""
    for name, filename in FILES:
        monkeypatch.setattr(indexer, name, tmp_path / filename)
    monkeypatch.setattr(indexer, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(indexer, "VECTOR_BACKEND", "qdrant")
    chunks = _many(40)
    (tmp_path / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    indexer.main()
    return SimpleNamespace(
        folder=tmp_path, chunks=chunks, ids=point_ids(chunks, EMBED_MODEL, DOC_PREFIX), store=QdrantStore(tmp_path / "qdrant")
    )


def _run(project) -> tuple[list[Check], np.ndarray | None]:
    """The checks that need no model, as the command runs them."""
    checks, matrix = check_database(project.store, project.chunks, project.ids, sample=20)
    if matrix is not None:
        folder = project.folder
        checks += check_files(
            project.chunks, matrix, folder / "chunks.json", folder / "faiss.index", folder / "centroid.npy", folder / "meta.json"
        )
    return checks, matrix


def _failed(checks: list[Check]) -> set[str]:
    return {check.name for check in checks if check.ok is False}


def test_a_healthy_database_passes_every_check(built) -> None:
    checks, matrix = _run(built)
    assert {check.name for check in checks} == FAST_CHECKS
    assert _failed(checks) == set()
    assert check_fresh_embeddings(FakeModel(), built.chunks, matrix, sample=10).ok is True


def test_a_missing_point_is_reported_and_the_rest_is_not_trusted(built) -> None:
    built.store.client.delete(built.store.collection, points_selector=models.PointIdsList(points=[built.ids[5]]))
    checks, matrix = _run(built)
    assert _failed(checks) == {"Point count", "Chunk IDs"}
    assert {check.name for check in checks if check.ok is None} == {"Payloads", "Vectors", "Search"}
    assert matrix is None


def test_a_missing_collection_is_reported(tmp_path) -> None:
    checks, matrix = check_database(QdrantStore(tmp_path / "empty"), _many(3), ["x", "y", "z"])
    assert _failed(checks) == {"Collection"} and matrix is None


def test_changed_text_is_reported(built) -> None:
    built.store.client.set_payload(built.store.collection, payload={"text": "something else"}, points=[built.ids[3]])
    checks, _ = _run(built)
    assert _failed(checks) == {"Payloads"}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # a zero vector has no direction to divide by
def test_a_vector_with_no_length_is_reported(built) -> None:
    zero = models.PointStruct(id=built.ids[4], vector=[0.0] * 16, payload={key: built.chunks[4][key] for key in vector_store.PAYLOAD_FIELDS})
    built.store.client.upsert(built.store.collection, points=[zero])
    checks, _ = _run(built)
    assert "Vectors" in _failed(checks)


def test_vectors_under_the_wrong_chunks_pass_the_quick_checks_but_not_a_fresh_embedding(built) -> None:
    first, second = built.ids[1], built.ids[2]
    vector_first, vector_second = built.store.vectors([first, second])
    built.store.client.update_vectors(  # each point now holds the other one's vector
        built.store.collection,
        points=[models.PointVectors(id=first, vector=vector_second.tolist()), models.PointVectors(id=second, vector=vector_first.tolist())],
    )
    # An indexer run would write the FAISS copy from what the database now holds.
    faiss.write_index(indexer.faiss_from_vectors(built.store.vectors(built.ids)), str(built.folder / "faiss.index"))

    checks, matrix = _run(built)
    assert _failed(checks) == set()  # every point still finds itself
    fresh = check_fresh_embeddings(FakeModel(), built.chunks, matrix, sample=len(built.chunks))
    assert fresh.ok is False and "wrong chunk" in fresh.detail


def test_a_stale_faiss_copy_is_reported(built) -> None:
    other = np.stack([_vector(f"other {i}") for i in range(len(built.chunks))])
    faiss.write_index(indexer.faiss_from_vectors(other), str(built.folder / "faiss.index"))
    assert _failed(_run(built)[0]) == {"FAISS copy"}


def test_missing_and_stale_index_files_are_reported(built) -> None:
    (built.folder / "centroid.npy").unlink()
    meta = json.loads((built.folder / "meta.json").read_text(encoding="utf-8"))
    (built.folder / "meta.json").write_text(json.dumps({**meta, "n_chunks": 39}), encoding="utf-8")
    assert _failed(_run(built)[0]) == {"Centroid", "Index record"}


def test_the_recorded_hit_rate_is_read_from_the_retrieval_report() -> None:
    report = (
        "# Retrieval-only evaluation\n\n"
        "## dev (49 in-scope questions)\n\n| Method | hit@5 | 95% CI |\n|---|---|---|\n"
        "| hybrid | 0.878 | [0.776, 0.959] |\n| hybrid+rerank | 0.939 | [0.857, 1.000] |\n\n"
        "## held-out (27 in-scope questions)\n\n| Method | hit@5 | 95% CI |\n|---|---|---|\n"
        "| hybrid | 0.926 | [0.815, 1.000] |\n"
    )
    assert recorded_hybrid_hit(report, "dev") == 0.878
    assert recorded_hybrid_hit(report, "held-out") == 0.926
    assert recorded_hybrid_hit(report, "other") is None
    assert recorded_hybrid_hit("", "dev") is None


@pytest.fixture
def command(built, monkeypatch):
    """The command pointed at the small project."""
    for name, filename in FILES:
        monkeypatch.setattr(check_vector_db, name, built.folder / filename)
    monkeypatch.setattr(check_vector_db, "REPORT_PATH", built.folder / "report.md")
    return built


def test_the_command_prints_and_writes_a_report_when_all_is_well(command, capsys) -> None:
    check_vector_db.main(["--report"])
    assert "9 passed, 0 failed, 0 skipped" in capsys.readouterr().out
    report = (command.folder / "report.md").read_text(encoding="utf-8")
    assert "| Search | PASS |" in report and "FAIL" not in report


def test_the_command_exits_with_status_1_when_a_check_fails(command, capsys) -> None:
    command.store.client.delete(command.store.collection, points_selector=models.PointIdsList(points=[command.ids[0]]))
    with pytest.raises(SystemExit) as stop:
        check_vector_db.main([])
    assert stop.value.code == 1
    assert "FAIL     Chunk IDs" in capsys.readouterr().out


def test_the_command_does_not_create_a_database_that_is_not_there(tmp_path, monkeypatch) -> None:
    (tmp_path / "chunks.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(check_vector_db, "CHUNKS_PATH", tmp_path / "chunks.json")
    monkeypatch.setattr(check_vector_db, "QDRANT_PATH", tmp_path / "qdrant")
    with pytest.raises(SystemExit, match="not found"):
        check_vector_db.main([])
    assert not (tmp_path / "qdrant").exists()
