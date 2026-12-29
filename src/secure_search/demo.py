"""Made-up permissions for public abstracts, so there is something to protect."""

import json
import zlib
from pathlib import Path

from .access import User

TEAMS = ("neuro", "cardiac", "breast", "physics")
FAR_FUTURE = 4_102_444_800  # 2100-01-01


def assign(doc: dict) -> dict:
    """About 70% public, 25% for one team, 5% for the board. 3% are under embargo."""
    # Derived from the id, so every run and every machine agrees.
    roll = zlib.crc32(f"acl-{doc['pmid']}".encode()) % 100
    if roll < 70:
        acl = ["public"]
    elif roll < 95:
        acl = [TEAMS[roll % len(TEAMS)]]
    else:
        acl = ["board"]
    embargoed = zlib.crc32(f"embargo-{doc['pmid']}".encode()) % 100 < 3
    return {
        **doc,
        "id": int(doc["pmid"]),
        "acl": acl,
        "embargo_until": FAR_FUTURE if embargoed else 0,
    }


def load_corpus(path: Path = Path("data/corpus.jsonl")) -> list[dict]:
    if not path.exists():
        raise SystemExit("No corpus found. Run scripts/fetch_corpus.py first.")
    # Not splitlines(): abstracts contain Unicode line separators.
    with path.open(encoding="utf-8") as f:
        return [assign(json.loads(line)) for line in f]


def users() -> dict[str, User]:
    """Twenty people: guests, one-team and two-team members, and two on the board."""
    out = [User(f"guest{i}") for i in range(4)]
    out += [User(f"{t}{i}", frozenset({t})) for t in TEAMS for i in range(2)]
    pairs = [(a, b) for i, a in enumerate(TEAMS) for b in TEAMS[i + 1 :]]
    out += [User(f"{a}-{b}", frozenset({a, b})) for a, b in pairs]
    out += [User(f"board{i}", frozenset({"board", *TEAMS})) for i in range(2)]
    return {u.name: u for u in out}
