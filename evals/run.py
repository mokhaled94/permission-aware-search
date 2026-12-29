"""Leak test, filter placement, index recall and latency. Needs the index from build_index.py."""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as q
from sentence_transformers import SentenceTransformer

from secure_search.access import build_filter
from secure_search.demo import load_corpus, users
from secure_search.store import Store

HERE = Path(__file__).parent
URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
MODES = ("dense", "bm25", "hybrid")


class Oracle:
    """Decides visibility from the source file, without the filter code or Qdrant's payload."""

    def __init__(self, docs: list[dict]):
        self.docs = {d["id"]: d for d in docs}

    def may_see(self, user, doc_id: int) -> bool:
        d = self.docs[doc_id]
        return d["embargo_until"] <= time.time() and (
            "public" in d["acl"] or any(g in user.groups for g in d["acl"])
        )


class BrokenStore(Store):
    """Forgets the filter on the keyword branch: the bug the leak test exists to catch."""

    def _branch(self, query, using, allowed, params=None):
        return super()._branch(query, using, None if using == "bm25" else allowed, params)


def pick_queries(docs, model, rng, count):
    """Exact titles: half of hidden documents, which is the strongest probe, and half of any."""
    hidden = [d for d in docs if d["acl"] != ["public"] or d["embargo_until"]]
    chosen = [hidden[i] for i in rng.choice(len(hidden), count // 2, replace=False)]
    chosen += [docs[i] for i in rng.choice(len(docs), count - count // 2, replace=False)]
    titles = [d["title"][:300] for d in chosen]
    return chosen, titles, model.encode(titles, normalize_embeddings=True, batch_size=64)


def leak_test(store, oracle, chosen, titles, vectors, modes=MODES, similar=True):
    report = {}
    for mode in modes:
        searches = returned = forbidden = 0
        for user in users().values():
            for text, vector in zip(titles, vectors, strict=True):
                points = store.search(user, text, vector, mode=mode)
                searches += 1
                returned += len(points)
                forbidden += sum(not oracle.may_see(user, p.id) for p in points)
        report[mode] = {"searches": searches, "returned": returned, "forbidden": forbidden}
    if similar:
        searches = returned = forbidden = wrongly_open = 0
        for user in users().values():
            for doc in chosen:
                points = store.similar(user, doc["id"])
                searches += 1
                wrongly_open += (points is not None) != oracle.may_see(user, doc["id"])
                returned += len(points or [])
                forbidden += sum(not oracle.may_see(user, p.id) for p in points or [])
        report["similar"] = {
            "searches": searches,
            "returned": returned,
            "forbidden": forbidden,
            "wrong_source_decisions": wrongly_open,
        }
    return report


def filter_placement(store, vectors):
    """What happens if permissions are applied to the top 10 instead of during the search?"""
    out = {}
    for name in ("guest0", "neuro0", "board0"):
        user = users()[name]
        after = []
        for v in vectors:
            hits = store.client.query_points(
                store.name, query=v.tolist(), using="dense", limit=10, with_payload=True
            ).points
            now = time.time()
            after.append(
                sum(
                    p.payload["embargo_until"] <= now
                    and bool({"public", *user.groups} & set(p.payload["acl"]))
                    for p in hits
                )
            )
        during = [len(store.search(user, "", v, mode="dense")) for v in vectors]
        out[name] = {
            "filter_after_mean_results": round(float(np.mean(after)), 1),
            "filter_after_short_pages_percent": round(
                100 * float(np.mean(np.array(after) < 10)), 1
            ),
            "filter_during_mean_results": round(float(np.mean(during)), 1),
        }
    return out


def index_tuning(store, vectors):
    """Recall against an exact scan with the same filter, and latency of the vector search."""
    people = list(users().values())
    jobs = [(people[i % len(people)], v.tolist()) for i, v in enumerate(vectors)]

    def ask(user, v, params):
        start = time.perf_counter()
        r = store.client.query_points(
            store.name,
            query=v,
            using="dense",
            limit=10,
            query_filter=build_filter(user),
            search_params=params,
            with_payload=False,
        )
        return {p.id for p in r.points}, (time.perf_counter() - start) * 1000

    exact = [ask(u, v, q.SearchParams(exact=True)) for u, v in jobs]
    rows = {"exact": {"recall@10": 1.0, "p95_ms": p95([t for _, t in exact])}}
    for ef in (10, 32, 64, 128, 256):
        got = [ask(u, v, q.SearchParams(hnsw_ef=ef)) for u, v in jobs]
        recall = np.mean([len(a & b) / len(b) for (a, _), (b, _) in zip(got, exact, strict=True)])
        rows[f"ef={ef}"] = {
            "recall@10": round(float(recall), 4),
            "p95_ms": p95([t for _, t in got]),
        }
    return rows


def p95(ms) -> float:
    return round(float(np.percentile(ms, 95)), 1)


def api_load(titles):
    """The whole request over HTTP, including embedding the query."""
    port = 8077
    env = os.environ | {"DEMO_AUTH": "1", "QDRANT_URL": URL}
    command = [sys.executable, "-m", "uvicorn", "secure_search.api:app", "--port", str(port)]
    server = subprocess.Popen([*command, "--log-level", "error"], env=env)
    names, out = list(users()), {}
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30) as c:
            for _ in range(240):
                try:
                    c.get("/docs")
                    break
                except httpx.TransportError:
                    time.sleep(0.5)

            def ask(i):
                start = time.perf_counter()
                r = c.get(
                    "/search",
                    params={"q": titles[i % len(titles)]},
                    headers={"Authorization": f"Bearer {names[i % len(names)]}"},
                )
                return r.status_code == 200, (time.perf_counter() - start) * 1000

            for i in range(20):
                ask(i)
            for clients in (1, 4, 8, 16):
                start = time.perf_counter()
                with ThreadPoolExecutor(clients) as pool:
                    results = list(pool.map(ask, range(800)))
                took = time.perf_counter() - start
                out[clients] = {
                    "p50_ms": round(float(np.percentile([t for _, t in results], 50)), 1),
                    "p95_ms": p95([t for _, t in results]),
                    "requests_per_second": round(800 / took, 1),
                    "errors": sum(not ok for ok, _ in results),
                }
    finally:
        server.terminate()
        server.wait()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queries", type=int, default=300)
    args = ap.parse_args()
    docs = load_corpus()
    client = QdrantClient(url=URL, timeout=120)
    store, oracle = Store(client), Oracle(docs)
    rng = np.random.default_rng(0)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    chosen, titles, vectors = pick_queries(docs, model, rng, args.queries)

    report = {
        "documents": client.count(store.name).count,
        "machine": f"{os.cpu_count()} CPU cores, {platform.machine()}",
        "users": len(users()),
        "leak_test": leak_test(store, oracle, chosen, titles, vectors),
        "planted_bug": leak_test(
            BrokenStore(client), oracle, chosen, titles, vectors, ("hybrid",), similar=False
        ),
        "filter_placement": filter_placement(store, vectors),
        "index_tuning": index_tuning(store, vectors),
        "api_load": api_load(titles),
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
