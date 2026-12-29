# Permission-Aware Search

[![CI](https://github.com/mokhaled94/permission-aware-search/actions/workflows/ci.yml/badge.svg)](https://github.com/mokhaled94/permission-aware-search/actions/workflows/ci.yml)

Hybrid search over medical imaging abstracts, where every user sees only what they are allowed to see.

## Run it

```bash
docker compose up --build --wait
docker compose exec api python scripts/fetch_corpus.py --per-year 200   # PubMed abstracts
docker compose exec api python scripts/build_index.py
curl "http://localhost:8000/search?q=stroke+MRI" -H "Authorization: Bearer guest0"
```

MIT licensed.
