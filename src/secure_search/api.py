"""Search API. Demo tokens stand in for a real identity provider."""

import os
from contextlib import asynccontextmanager
from functools import cache
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from qdrant_client import QdrantClient

from .access import User
from .demo import users
from .store import Mode, Store


@cache
def get_store() -> Store:
    url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    return Store(QdrantClient(url=url, timeout=30))


@cache
def get_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return lambda text: model.encode(text, normalize_embeddings=True)


def current_user(authorization: Annotated[str, Header()] = "") -> User:
    """Replace this with your token check. Groups must come from the server side."""
    if os.environ.get("DEMO_AUTH") != "1":
        raise HTTPException(501, "Set DEMO_AUTH=1 for demo users, or plug in real sign-in")
    user = users().get(authorization.removeprefix("Bearer ").strip())
    if user is None:
        raise HTTPException(401, "Unknown user")
    return user


@asynccontextmanager
async def lifespan(_: FastAPI):
    if get_embedder not in app.dependency_overrides:
        get_embedder()  # load the model before the first request
    yield


app = FastAPI(title="Permission-aware search", lifespan=lifespan)


def show(points) -> list[dict]:
    keep = ("title", "year")
    return [{"id": p.id, "score": p.score, **{k: p.payload[k] for k in keep}} for p in points]


@app.get("/search")
def search(
    text: Annotated[str, Query(alias="q", min_length=1, max_length=500)],
    mode: Mode = "hybrid",
    year_from: int | None = None,
    year_to: int | None = None,
    user: User = Depends(current_user),
    store: Store = Depends(get_store),
    embed=Depends(get_embedder),
):
    points = store.search(user, text, embed(text), mode=mode, year_from=year_from, year_to=year_to)
    return {"results": show(points)}


@app.get("/documents/{doc_id}/similar")
def similar(doc_id: int, user: User = Depends(current_user), store: Store = Depends(get_store)):
    points = store.similar(user, doc_id)
    if points is None:
        raise HTTPException(404, "Not found")  # the same answer for hidden and missing
    return {"results": show(points)}
