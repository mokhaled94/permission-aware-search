import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client import models as q

from secure_search import api
from secure_search.access import User
from secure_search.demo import assign, users
from secure_search.sparse import document_vector
from secure_search.store import Store

GUEST, NEURO = User("guest0"), User("neuro0", frozenset({"neuro"}))
PUBLIC, TEAM, EMBARGO, EXPIRED = 1, 2, 3, 4
V = np.array([1.0, 0.0], np.float32)


@pytest.fixture
def store():
    s = Store(QdrantClient(":memory:"))
    s.create(2)
    later = int(time.time()) + 3600

    def doc(i, acl, embargo, year):
        words = {"title": f"glioma report {i}", "abstract": "perfusion MRI"}
        return {"id": i, "acl": acl, "embargo_until": embargo, "year": year, **words}

    docs = [
        doc(PUBLIC, ["public"], 0, 2020),
        doc(TEAM, ["neuro"], 0, 2024),
        doc(EMBARGO, ["public"], later, 2024),
        doc(EXPIRED, ["public"], later - 7200, 2024),
    ]
    s.add(docs, np.tile(V, (len(docs), 1)))
    return s


def ids(points):
    return {p.id for p in points}


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_every_mode_respects_groups_and_embargo(store, mode):
    title = "glioma report 2"  # the exact title of a hidden document
    assert ids(store.search(GUEST, title, V, mode=mode)) == {PUBLIC, EXPIRED}
    assert ids(store.search(NEURO, title, V, mode=mode)) == {PUBLIC, TEAM, EXPIRED}


def test_user_filters_only_narrow(store):
    assert ids(store.search(GUEST, "glioma", V, year_from=2024)) == {EXPIRED}
    assert ids(store.search(GUEST, "glioma", V, year_from=0, year_to=9999)) == {PUBLIC, EXPIRED}


def test_document_without_permissions_is_hidden(store):
    vector = {"dense": V.tolist(), "bm25": document_vector("glioma")}
    store.client.upsert("docs", [q.PointStruct(id=9, vector=vector, payload={"title": "x"})])
    assert 9 not in ids(store.search(NEURO, "glioma", V))


def test_similar_hides_sources_and_results(store):
    assert store.similar(GUEST, TEAM) is None
    assert store.similar(GUEST, 12345) is None
    assert ids(store.similar(GUEST, PUBLIC)) == {EXPIRED}
    assert ids(store.similar(NEURO, PUBLIC)) == {TEAM, EXPIRED}


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setenv("DEMO_AUTH", "1")
    api.app.dependency_overrides = {
        api.get_store: lambda: store,
        api.get_embedder: lambda: lambda text: V,
    }
    with TestClient(api.app) as c:
        yield c
    api.app.dependency_overrides = {}


def test_api_takes_identity_only_from_the_token(client):
    guest = {"Authorization": "Bearer guest0"}
    params = {"q": "glioma", "groups": "neuro", "user": "neuro0"}  # ignored
    found = client.get("/search", params=params, headers=guest).json()["results"]
    assert {r["id"] for r in found} == {PUBLIC, EXPIRED}
    assert client.get("/search", params=params).status_code == 401


def test_api_answers_the_same_for_hidden_and_missing(client):
    guest = {"Authorization": "Bearer guest0"}
    hidden = client.get(f"/documents/{TEAM}/similar", headers=guest)
    missing = client.get("/documents/12345/similar", headers=guest)
    assert (hidden.status_code, hidden.text) == (missing.status_code, missing.text)


def test_demo_users_are_off_by_default(client, monkeypatch):
    monkeypatch.delenv("DEMO_AUTH")
    r = client.get("/search", params={"q": "x"}, headers={"Authorization": "Bearer board0"})
    assert r.status_code == 501


def test_demo_data_has_every_kind_of_document():
    docs = [assign({"pmid": str(i)}) for i in range(5000)]
    share = sum(d["acl"] == ["public"] for d in docs) / len(docs)
    assert 0.67 < share < 0.73 and any(d["embargo_until"] for d in docs)
    assert {g for d in docs for g in d["acl"]} == {"public", "neuro", "cardiac", "breast"} | {
        "physics",
        "board",
    }
    assert len(users()) == 20
