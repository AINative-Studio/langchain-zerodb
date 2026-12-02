"""Regression tests for ZeroDBVectorStore's endpoints and response parsing.

Two defects, both verified by live probe against api.ainative.studio:

1. Dead endpoints. `similarity_search_with_score` posted to
   `/api/v1/public/vectors/search` and `add_texts` to
   `/api/v1/public/vectors/upsert`. Both return 404 on GET/POST/PUT, while live
   routes return 401/405:

       POST /api/v1/public/vectors/search                    -> 404
       POST /api/v1/public/vectors/upsert                    -> 404
       POST /api/v1/projects/{pid}/embeddings/search         -> 401  (exists)
       POST /api/v1/projects/{pid}/embeddings/embed-and-store-> 401  (exists)
       POST /api/v1/public/embeddings/health                 -> 405  (exists)

   A 404 on every method, alongside 401/405 from sibling routes, is what
   distinguishes "route absent" from "needs auth".

2. Response-key mismatch. The reader assumed one envelope shape with no
   fallback, so a shape it did not expect yielded zero results silently — no
   exception, no warning. ZeroDB is inconsistent here by endpoint:

       /projects/{id}/embeddings/search          -> {"results": [...]}
       /projects/{id}/database/vectors/search    -> {"vectors": [...]}

   The root cause is tracked at AINative-Studio/core#11341. Until it is
   normalised, readers must accept both.

These tests assert the path strings from source rather than only exercising a
mock: a mocked HTTP server agrees with whatever path the code sends, which is
precisely how a dead endpoint ships unnoticed.
"""
from __future__ import annotations

import inspect
import re
from typing import List

import pytest

from langchain_zerodb.vectorstores import ZeroDBVectorStore


class _FakeEmbeddings:
    """Minimal Embeddings stand-in; avoids a provider dependency."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [0.1, 0.2, 0.3]


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


@pytest.fixture
def store():
    return ZeroDBVectorStore(
        api_key="zdb_test_key",
        namespace="test_ns",
        embedding=_FakeEmbeddings(),
    )


def _source() -> str:
    import langchain_zerodb.vectorstores as mod

    return inspect.getsource(mod)


def _code_only(src: str) -> str:
    """Strip docstrings and comments.

    The fix deliberately *documents* the old dead paths in comments so future
    readers know what was wrong. Asserting against raw source would flag that
    explanation as the defect, so these checks look at executable code only.
    Line continuations are joined because f-string URLs are split across lines.
    """
    src = re.sub(r'"""[\s\S]*?"""', "", src)
    lines = [re.sub(r"#.*$", "", ln) for ln in src.splitlines()]
    # Join implicitly-concatenated string literals onto one logical line so a
    # path split across two source lines still matches.
    return re.sub(r'"\s*\n\s*(f?)"', "", "\n".join(lines))


# ---------------------------------------------------------------------------
# Defect 1 — dead endpoints
# ---------------------------------------------------------------------------

class TestEndpointsAreLiveRoutes:
    DEAD_PATHS = [
        "/api/v1/public/vectors/search",
        "/api/v1/public/vectors/upsert",
    ]

    def test_no_known_dead_paths_remain(self):
        src = _code_only(_source())
        for path in self.DEAD_PATHS:
            assert path not in src, (
                f"{path} returns 404 on every method against api.ainative.studio; "
                "calls to it fail for every user"
            )

    def test_search_targets_a_project_scoped_route(self):
        src = _code_only(inspect.getsource(ZeroDBVectorStore.similarity_search_with_score))
        assert re.search(r"/api/v1/projects/\{[^}]+\}/embeddings/search", src), (
            "similarity_search_with_score must target "
            "/api/v1/projects/{project_id}/embeddings/search (probed: 401, route exists)"
        )

    def test_add_texts_targets_a_project_scoped_route(self):
        src = _code_only(inspect.getsource(ZeroDBVectorStore.add_texts))
        assert re.search(
            r"/api/v1/projects/\{[^}]+\}/embeddings/embed-and-store", src
        ), (
            "add_texts must target "
            "/api/v1/projects/{project_id}/embeddings/embed-and-store "
            "(probed: 401, route exists)"
        )


# ---------------------------------------------------------------------------
# Defect 2 — response-key handling
# ---------------------------------------------------------------------------

class TestSearchReadsBothEnvelopes:
    def test_reads_a_results_envelope(self, store, monkeypatch):
        """What /embeddings/search actually returns."""
        payload = {
            "results": [
                {
                    "document": "unique marker alpha7",
                    "metadata": {"topic": "testing"},
                    "similarity": 0.91,
                    "vector_id": "v1",
                }
            ],
            "total_results": 1,
        }
        monkeypatch.setattr(
            "requests.post", lambda *a, **k: _FakeResponse(payload)
        )

        out = store.similarity_search_with_score("marker", k=5)
        assert len(out) == 1, f"dropped the match: {out!r}"
        assert out[0][0].page_content == "unique marker alpha7"
        assert out[0][1] == pytest.approx(0.91)

    def test_reads_a_vectors_envelope(self, store, monkeypatch):
        """What /database/vectors/search returns — the #11341 inconsistency."""
        payload = {
            "vectors": [
                {
                    "document": "from vectors envelope",
                    "vector_metadata": {"k": "v"},
                    "similarity": 0.77,
                    "vector_id": "v2",
                }
            ],
            "total_count": 1,
        }
        monkeypatch.setattr(
            "requests.post", lambda *a, **k: _FakeResponse(payload)
        )

        out = store.similarity_search_with_score("anything", k=5)
        assert len(out) == 1, (
            f"dropped the match from a 'vectors' envelope: {out!r} — this is the "
            "shape /database/vectors/search returns"
        )
        assert out[0][0].page_content == "from vectors envelope"

    def test_empty_result_stays_empty(self, store, monkeypatch):
        """The opposite failure mode: the fix must not invent rows."""
        monkeypatch.setattr(
            "requests.post",
            lambda *a, **k: _FakeResponse({"results": [], "total_results": 0}),
        )
        assert store.similarity_search_with_score("nothing matches", k=5) == []

    def test_unknown_envelope_yields_nothing_rather_than_raising(
        self, store, monkeypatch
    ):
        monkeypatch.setattr(
            "requests.post", lambda *a, **k: _FakeResponse({"unexpected": "shape"})
        )
        assert store.similarity_search_with_score("q", k=5) == []


class TestSimilaritySearchDelegates:
    def test_similarity_search_returns_documents(self, store, monkeypatch):
        payload = {"results": [{"document": "doc text", "similarity": 0.5}]}
        monkeypatch.setattr(
            "requests.post", lambda *a, **k: _FakeResponse(payload)
        )
        docs = store.similarity_search("q", k=1)
        assert [d.page_content for d in docs] == ["doc text"]
