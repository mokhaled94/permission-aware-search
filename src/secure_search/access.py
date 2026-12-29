"""Who may see what. The filter is built from the signed-in user, never from the request."""

import time
from dataclasses import dataclass

from qdrant_client import models as q


@dataclass(frozen=True)
class User:
    name: str
    groups: frozenset[str] = frozenset()


def visible_to(user: User, now: float | None = None) -> list[q.Condition]:
    """Conditions a document must meet. One that lacks either field stays hidden."""
    return [
        q.FieldCondition(key="acl", match=q.MatchAny(any=["public", *sorted(user.groups)])),
        q.FieldCondition(key="embargo_until", range=q.Range(lte=now or time.time())),
    ]


def build_filter(
    user: User, year_from: int | None = None, year_to: int | None = None, now: float | None = None
) -> q.Filter:
    """The user's own filters are added with AND, so they can narrow results but never widen."""
    must = visible_to(user, now)
    if year_from is not None or year_to is not None:
        must.append(q.FieldCondition(key="year", range=q.Range(gte=year_from, lte=year_to)))
    return q.Filter(must=must)
