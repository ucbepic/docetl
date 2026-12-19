"""top_fts must tokenize non-ASCII text instead of discarding it."""

import sys
from types import SimpleNamespace

import pytest

from docetl.operations.sample import SampleOperation

DOCUMENTS = [
    {"id": 0, "text": "the cat sleeps on the sofa"},
    {"id": 1, "text": "الذكاء الاصطناعي والتعلم الآلي"},
    {"id": 2, "text": "حديقة الحيوان في المدينة"},
    {"id": 3, "text": "Les enfants préfèrent l'été à la plage"},
    {"id": 4, "text": "मशीन लर्निंग और डेटा विज्ञान"},
]


def top_fts(query, monkeypatch, use_bm25):
    if not use_bm25:
        # rank-bm25 missing: exercises the TF-IDF fallback
        monkeypatch.setitem(sys.modules, "rank_bm25", None)
    config = {
        "name": "fts",
        "type": "sample",
        "method": "top_fts",
        "samples": 1,
        "method_kwargs": {"keys": ["text"], "query": query},
    }
    operation = SampleOperation(
        SimpleNamespace(config={}, api=None), config, "gpt-4o-mini", 1
    )
    results, _ = operation.execute(DOCUMENTS)
    return [doc["id"] for doc in results]


@pytest.mark.parametrize("use_bm25", [True, False])
@pytest.mark.parametrize(
    "query, expected",
    [
        ("الذكاء الاصطناعي", 1),  # Arabic query used to match every doc at 0
        ("حديقة", 2),
        ("préfèrent", 3),  # accented Latin was split at "é"/"è"
        ("डेटा विज्ञान", 4),  # Devanagari vowel signs are combining marks
        ("cat sofa", 0),
    ],
)
def test_top_fts_ranks_non_ascii_documents(query, expected, use_bm25, monkeypatch):
    assert top_fts(query, monkeypatch, use_bm25) == [expected]
