"""Public contract tests for retrieval access control."""

from __future__ import annotations

import pytest

from ragaccess import (
    advance_retrieval,
    filter_chunks,
    open_retrieval,
    parse_chunk,
    parse_principal,
    parse_query,
    rank_chunks,
    run_retrieval,
)

CHUNKS = [
    {"id": "chunk-0001", "tenant": "acme", "classification": 1, "text": "refund policy basics"},
    {"id": "chunk-0002", "tenant": "acme", "classification": 3, "text": "refund fraud escalation"},
    {"id": "chunk-0003", "tenant": "globex", "classification": 1, "text": "refund policy basics"},
    {"id": "chunk-0004", "tenant": "acme", "classification": 2, "text": "refund SLA details"},
]
PRINCIPAL = {"tenant": "acme", "clearance": 2, "groups": ["support", "billing"]}
QUERY = {"tenant": "acme", "text": "refund policy", "top_k": 8}


def test_chunk_and_tenant_grammar() -> None:
    chunk = parse_chunk(CHUNKS[0])
    assert chunk == CHUNKS[0]
    assert parse_chunk(dict(CHUNKS[0], id="c" * 24))["id"] == "c" * 24
    for bad in (
        dict(CHUNKS[0], id="c1"),
        dict(CHUNKS[0], id="c" * 25),
        dict(CHUNKS[0], id="Chunk-1"),
        dict(CHUNKS[0], tenant="ac"),
        dict(CHUNKS[0], tenant="1acme"),
        dict(CHUNKS[0], tenant="Acme"),
        dict(CHUNKS[0], tenant="acme-"),
        dict(CHUNKS[0], classification=0),
        dict(CHUNKS[0], classification=4),
        dict(CHUNKS[0], classification=True),
        dict(CHUNKS[0], text=""),
        dict(CHUNKS[0], text="x" * 301),
        dict(CHUNKS[0], extra=1),
    ):
        with pytest.raises(ValueError):
            parse_chunk(bad)


def test_principal_and_query_bounds() -> None:
    principal = parse_principal(PRINCIPAL)
    assert principal == {"tenant": "acme", "clearance": 2, "groups": ["billing", "support"]}
    assert parse_principal(dict(PRINCIPAL, groups=[]))["groups"] == []
    for bad_principal in (
        dict(PRINCIPAL, clearance=0),
        dict(PRINCIPAL, clearance=4),
        dict(PRINCIPAL, groups=["support", "support"]),
        dict(PRINCIPAL, groups=["a-1", "b-2", "c-3", "d-4"]),
        dict(PRINCIPAL, groups=["Support"]),
        dict(PRINCIPAL, tenant="1acme"),
    ):
        with pytest.raises(ValueError):
            parse_principal(bad_principal)
    query = parse_query(QUERY)
    assert query == QUERY
    assert parse_query(dict(QUERY, top_k=1))["top_k"] == 1
    assert parse_query(dict(QUERY, top_k=8))["top_k"] == 8
    for bad_query in (
        dict(QUERY, top_k=0),
        dict(QUERY, top_k=9),
        dict(QUERY, top_k=True),
        dict(QUERY, text=""),
        dict(QUERY, text="x" * 201),
        dict(QUERY, tenant="acme-"),
        dict(QUERY, extra=1),
    ):
        with pytest.raises(ValueError):
            parse_query(bad_query)


def test_filter_tenant_and_clearance() -> None:
    principal = parse_principal(PRINCIPAL)
    query = parse_query(QUERY)
    chunks = [parse_chunk(item) for item in CHUNKS]
    result = filter_chunks(principal, query, chunks)
    assert [chunk["id"] for chunk in result["kept"]] == ["chunk-0001", "chunk-0004"]
    assert [chunk["id"] for chunk in result["dropped"]] == ["chunk-0002", "chunk-0003"]
    narrow = parse_principal(dict(PRINCIPAL, clearance=1))
    tight = filter_chunks(narrow, query, chunks)
    assert [chunk["id"] for chunk in tight["kept"]] == ["chunk-0001"]
    assert [chunk["id"] for chunk in tight["dropped"]] == ["chunk-0002", "chunk-0003", "chunk-0004"]
    with pytest.raises(ValueError):
        filter_chunks(principal, parse_query(dict(QUERY, tenant="globex")), chunks)


def test_ranking_terms_and_ties() -> None:
    query = parse_query(QUERY)
    first = parse_chunk(dict(CHUNKS[0], text="refund policy basics"))
    second = parse_chunk(dict(CHUNKS[3], text="refund SLA details"))
    third = parse_chunk(dict(CHUNKS[1], text="policy policy policy"))
    ranked = rank_chunks(query, [second, first, third])
    assert ranked["ids"] == ["chunk-0002", "chunk-0001", "chunk-0004"]
    assert ranked["scores"] == {"chunk-0002": 3, "chunk-0001": 2, "chunk-0004": 1}
    upper = rank_chunks(query, [parse_chunk(dict(CHUNKS[0], id="chunk-0009", text="REFUND POLICY"))])
    assert upper["ids"] == ["chunk-0009"]
    assert upper["scores"] == {"chunk-0009": 2}
    ties = [
        parse_chunk(dict(CHUNKS[0], id="chunk-0008", text="refund")),
        parse_chunk(dict(CHUNKS[0], id="chunk-0001", text="refund")),
    ]
    assert rank_chunks(query, ties)["ids"] == ["chunk-0001", "chunk-0008"]


def test_top_k_and_staged_report() -> None:
    query = parse_query(dict(QUERY, top_k=1))
    chunks = [parse_chunk(item) for item in CHUNKS]
    ranked = rank_chunks(query, [chunks[0], chunks[3]])
    assert ranked["ids"] == ["chunk-0001"]
    assert rank_chunks(parse_query(QUERY), [chunks[0], chunks[3]], top_k=2)["ids"] == [
        "chunk-0001",
        "chunk-0004",
    ]
    session = open_retrieval(PRINCIPAL, QUERY, CHUNKS)
    assert session["stage"] == "received"
    with pytest.raises(ValueError):
        advance_retrieval(session, "filtered")
    scoped = advance_retrieval(session, "scoped")
    with pytest.raises(ValueError):
        advance_retrieval(scoped, "scoped")
    filtered = advance_retrieval(scoped, "filtered")
    ranked_stage = advance_retrieval(filtered, "ranked")
    assert ranked_stage["ranked"]["ids"] == ["chunk-0001", "chunk-0004"]
    reported = advance_retrieval(ranked_stage, "reported")
    assert reported["report"] == {
        "query": "refund policy",
        "tenant": "acme",
        "kept": ["chunk-0001", "chunk-0004"],
        "dropped": ["chunk-0002", "chunk-0003"],
        "scores": {"chunk-0001": 2, "chunk-0004": 1},
    }
    assert run_retrieval(PRINCIPAL, QUERY, CHUNKS) == reported["report"]
    assert session["stage"] == "received"