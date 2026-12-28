"""Who may see a workbench dataset or run.

Workbench records belong to the signed-in user who created them, or, for an
anonymous visitor, to their browser session. Each requester sees only their
own records. Records created before ownership existed have neither an owner
nor a session key; they stay visible to everyone, as they always were.

A record that is not visible is treated as missing (404), so ids belonging to
someone else reveal nothing, not even that they exist.
"""

from __future__ import annotations

from django.db import models
from django.db.models import Q


def ensure_session_key(request) -> str:
    """Return the request's session key, creating the session when needed.

    Anonymous visitors can use the workbench and the Studio. Their records are
    scoped by ``session_key`` rather than by a user row, so creating one must
    not sign anybody in or require an account.
    """
    if not request.session.session_key:
        request.session.save()
    return request.session.session_key or ""


def visibility(request, prefix: str = "") -> Q:
    """A filter for the records ``request`` may see, optionally through a relation."""
    legacy = Q(**{f"{prefix}owner__isnull": True, f"{prefix}session_key": ""})
    user = getattr(request, "user", None)
    if user is not None and user.is_authenticated:
        return Q(**{f"{prefix}owner": user}) | legacy
    key = ensure_session_key(request)
    return Q(**{f"{prefix}owner__isnull": True, f"{prefix}session_key": key}) | legacy


def ownership_for(request) -> dict:
    """Field values that make a new record belong to the requester."""
    user = getattr(request, "user", None)
    if user is not None and user.is_authenticated:
        return {"owner": user, "session_key": ""}
    return {"owner": None, "session_key": ensure_session_key(request)}


def ownership_of(record) -> dict:
    """Field values that give a new record the same owner as ``record``."""
    return {"owner": record.owner, "session_key": record.session_key}


class OwnedQuerySet(models.QuerySet):
    """A queryset that can scope itself to the requester."""

    def visible_to(self, request) -> "OwnedQuerySet":
        return self.filter(visibility(request))
