# Permission-Aware Search

[![CI](https://github.com/mokhaled94/permission-aware-search/actions/workflows/ci.yml/badge.svg)](https://github.com/mokhaled94/permission-aware-search/actions/workflows/ci.yml)

Hybrid search over 29,945 medical imaging abstracts, where every user sees only what they are allowed to see. A leak test checks every result against the source data.

```mermaid
flowchart LR
    U[Signed-in user] --> F[Permission filter]
    Q[Query] --> D[Vector search]
    Q --> B[BM25 search]
    F --> D & B
    D & B --> R[Rank fusion]
    R --> O[Top 10]
    T[Leak test] -.->|checks each result against the source file| O
```

## Results

### Nothing leaks

20 users searched for 300 exact titles, half of them titles of restricted documents.

| Path | Searches | Results returned | Forbidden results |
|---|---|---|---|
| Vector search | 6,000 | 60,000 | **0** |
| BM25 | 6,000 | 60,000 | **0** |
| Hybrid | 6,000 | 60,000 | **0** |
| "Similar documents" | 6,000 | 32,470 | **0** |
| *Hybrid with a planted bug* | *6,000* | *60,000* | *8,542* |

The last row checks the test itself. It removes the filter from the keyword half only, which is an easy mistake to miss in review because the vector half still looks right.

### Filter during the search, not after it

| User | Results left if the top 10 is filtered afterwards | Filtered during the search |
|---|---|---|
| Guest | 6.4 | 10 |
| One team | 7.0 | 10 |
| Board (sees all but embargoed) | 9.7 | 10 |

Short pages are more than an annoyance: they tell a user that something is being hidden. Half of these queries target restricted documents, so ordinary queries would lose fewer results.

### Speed

| Vector index setting | Recall against an exact scan | p95 |
|---|---|---|
| Exact scan | 1.000 | 9.4 ms |
| ef = 32 | 0.962 | 4.2 ms |
| ef = 64 | 0.988 | 4.2 ms |
| **ef = 128 (used)** | **0.996** | **4.7 ms** |
| ef = 256 | 0.998 | 4.7 ms |

| Clients at once | API p95 | Requests per second |
|---|---|---|
| 1 | 30 ms | 44 |
| 4 | 97 ms | 53 |
| 8 | 194 ms | 51 |
| 16 | 424 ms | 45 |

The API stays under 200 ms with 8 clients. Everything, load generator included, ran on 2 CPU cores, and throughput stops growing at 4 clients. The vector search takes under 5 ms, so embedding the query is the first thing to move to its own machine.

All numbers are in [results.json](evals/results.json).

## Run it

```bash
docker compose up --build --wait
docker compose exec api python scripts/fetch_corpus.py --per-year 200   # about 2,000 abstracts
docker compose exec api python scripts/build_index.py
curl "http://localhost:8000/search?q=stroke+MRI" -H "Authorization: Bearer guest0"
curl "http://localhost:8000/search?q=stroke+MRI" -H "Authorization: Bearer board0"
```

The abstracts are public. The permissions are made up: about 70% public, 25% for one of four teams, 5% for the board, and 3% of all documents under embargo. The demo users are in [`demo.py`](src/secure_search/demo.py).

| Endpoint | Purpose |
|---|---|
| `GET /search?q=` | Hybrid search. Optional `mode`, `year_from`, `year_to` |
| `GET /documents/{id}/similar` | Related documents |

## Design notes

- **The filter comes from the signed-in user**, never from the request. A user's own filters are added with AND, so they can narrow results but not widen them.
- **It fails closed.** A document without permission data matches nothing.
- **Hidden and missing look the same.** Asking for documents similar to a restricted one gives the same 404 as an id that does not exist.
- **The leak test shares no code with the filter.** It reads permissions from the source file, so a mistake in the filter or in the stored copy shows up.

## Reproduce

```bash
pip install -e ".[dev]"
pytest
docker run -d -p 6333:6333 qdrant/qdrant:v1.21.0
python scripts/fetch_corpus.py    # about 30,000 abstracts
python scripts/build_index.py     # about 20 minutes on 2 CPU cores
python evals/run.py
```

PubMed's ranking changes over time, so expect small differences.

## Limits

- Demo tokens stand in for sign-in, and are off unless `DEMO_AUTH=1`. Replace `current_user` with your own check.
- Permissions are copied into the index. When a document's permissions change, update its payload before relying on the result.
- BM25 word statistics cover all documents, so scores depend slightly on hidden ones.
- At this size an exact scan would also do. The index starts to matter with far more documents.

MIT licensed. The PubMed abstracts belong to their publishers and are not included.
