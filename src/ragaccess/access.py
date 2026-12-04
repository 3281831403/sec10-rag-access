"""Retrieval access control: chunks, principals, queries, the tenant and
clearance filter, deterministic ranking and the staged retrieval.

A retrieval walks ``received -> scoped -> filtered -> ranked -> reported``.
"""

from __future__ import annotations

import copy
import string

STAGES = ("received", "scoped", "filtered", "ranked", "reported")
MAX_TEXT = 300
MAX_QUERY = 200
MAX_CHUNKS = 8
MAX_GROUPS = 3
MAX_TENANT = 16
MAX_TOP_K = 8

_LOWER = set(string.ascii_lowercase)
_SLUG = _LOWER | set(string.digits) | {"-"}


def _slug(text, minimum, maximum, what):
    if not isinstance(text, str) or not minimum <= len(text) <= maximum:
        raise ValueError("%s must be %d to %d characters" % (what, minimum, maximum))
    if text[0] not in _LOWER:
        raise ValueError("%s must start with a letter" % what)
    if text[-1] == "-":
        raise ValueError("%s may not end with a dash" % what)
    if any(char not in _SLUG for char in text):
        raise ValueError("%s characters are not allowed" % what)
    return text


def _integer(value, minimum, maximum, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s must be an integer" % what)
    if not minimum <= value <= maximum:
        raise ValueError("%s must be %d to %d" % (what, minimum, maximum))
    return value


def _tenant(value):
    if not isinstance(value, str) or not 3 <= len(value) <= MAX_TENANT:
        raise ValueError("tenants must be three to sixteen characters")
    if value[0] not in _LOWER:
        raise ValueError("tenants must start with a letter")
    if any(char not in _SLUG for char in value):
        raise ValueError("tenant characters are not allowed")
    if value[-1] == "-":
        raise ValueError("tenants may not end with a dash")
    return value


def parse_chunk(raw):
    """Validate one retrievable chunk."""
    if not isinstance(raw, dict):
        raise ValueError("chunks are mappings")
    if set(raw) - {"id", "tenant", "classification", "text"}:
        raise ValueError("chunk has unknown fields")
    chunk_id = _slug(raw.get("id"), 4, 24, "chunk id")
    tenant = _tenant(raw.get("tenant"))
    classification = _integer(raw.get("classification"), 1, 3, "classification")
    text = raw.get("text")
    if not isinstance(text, str) or not 1 <= len(text) <= MAX_TEXT:
        raise ValueError("chunk texts must be one to three hundred characters")
    return {
        "id": chunk_id,
        "tenant": tenant,
        "classification": classification,
        "text": text,
    }


def parse_principal(raw):
    """Validate one principal with its tenant, clearance and groups."""
    if not isinstance(raw, dict):
        raise ValueError("principals are mappings")
    if set(raw) - {"tenant", "clearance", "groups"}:
        raise ValueError("principal has unknown fields")
    tenant = _tenant(raw.get("tenant"))
    clearance = _integer(raw.get("clearance"), 1, 3, "clearance")
    raw_groups = raw.get("groups")
    if not isinstance(raw_groups, (list, tuple)) or len(raw_groups) > MAX_GROUPS:
        raise ValueError("principals carry zero to three groups")
    groups = []
    for item in raw_groups:
        group = _slug(item, 3, 16, "group")
        if group in groups:
            raise ValueError("groups may not repeat")
        groups.append(group)
    groups.sort()
    return {"tenant": tenant, "clearance": clearance, "groups": groups}


def parse_query(raw):
    """Validate one retrieval query."""
    if not isinstance(raw, dict):
        raise ValueError("queries are mappings")
    if set(raw) - {"tenant", "text", "top_k"}:
        raise ValueError("query has unknown fields")
    tenant = _tenant(raw.get("tenant"))
    text = raw.get("text")
    if not isinstance(text, str) or not 1 <= len(text) <= MAX_QUERY:
        raise ValueError("query texts must be one to two hundred characters")
    top_k = _integer(raw.get("top_k"), 1, MAX_TOP_K, "top k")
    return {"tenant": tenant, "text": text, "top_k": top_k}


def filter_chunks(principal, query, chunks):
    """Keep chunks of the principal tenant at or below its clearance."""
    if not isinstance(principal, dict) or "clearance" not in principal:
        raise ValueError("principals must be parsed before filtering")
    if not isinstance(query, dict) or "tenant" not in query:
        raise ValueError("queries must be parsed before filtering")
    if query["tenant"] != principal["tenant"]:
        raise ValueError("queries may only read their own tenant")
    kept = []
    dropped = []
    for chunk in chunks:
        if (chunk["tenant"] == principal["tenant"]
                and chunk["classification"] <= principal["clearance"]):
            kept.append(chunk)
        else:
            dropped.append(chunk)
    return {"kept": kept, "dropped": dropped}


def rank_chunks(query, chunks, top_k=None):
    """Score chunks by query term occurrences and break ties by chunk id."""
    if not isinstance(query, dict) or "text" not in query:
        raise ValueError("queries must be parsed before ranking")
    limit = query["top_k"] if top_k is None else _integer(top_k, 1, MAX_TOP_K, "top k")
    terms = [term for term in query["text"].lower().split() if term]
    scored = []
    for chunk in chunks:
        payload = chunk["text"].lower()
        score = sum(payload.count(term) for term in terms)
        scored.append({"id": chunk["id"], "score": score, "chunk": chunk})
    scored.sort(key=lambda item: (-item["score"], item["id"]))
    chosen = scored[:limit]
    return {
        "ids": [item["id"] for item in chosen],
        "scores": {item["id"]: item["score"] for item in chosen},
        "ranked": chosen,
    }


def open_retrieval(principal, query, chunks):
    """Open a retrieval in the received stage."""
    if not isinstance(principal, dict) or not isinstance(query, dict):
        raise ValueError("principals and queries are mappings")
    if not isinstance(chunks, (list, tuple)):
        raise ValueError("chunks are a list")
    return {
        "stage": "received",
        "input_principal": copy.deepcopy(principal),
        "input_query": copy.deepcopy(query),
        "input_chunks": copy.deepcopy(list(chunks)),
        "principal": None,
        "query": None,
        "chunks": None,
        "filtered": None,
        "ranked": None,
        "report": None,
    }


def advance_retrieval(session, stage):
    """Move a retrieval exactly one stage forward and return the new session."""
    if not isinstance(session, dict) or session.get("stage") not in STAGES:
        raise ValueError("session must be a live retrieval")
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError("unknown stage")
    current = STAGES.index(session["stage"])
    target = STAGES.index(stage)
    if target != current + 1:
        raise ValueError("retrievals advance one stage at a time")
    state = copy.deepcopy(session)
    if stage == "scoped":
        state["principal"] = parse_principal(state["input_principal"])
        state["query"] = parse_query(state["input_query"])
        state["chunks"] = [parse_chunk(item) for item in state["input_chunks"]]
    elif stage == "filtered":
        if state["chunks"] is None:
            raise ValueError("chunks must be scoped before filtering")
        state["filtered"] = filter_chunks(state["principal"], state["query"], state["chunks"])
    elif stage == "ranked":
        if state["filtered"] is None:
            raise ValueError("chunks must be filtered before ranking")
        state["ranked"] = rank_chunks(state["query"], state["filtered"]["kept"])
    else:
        if state["ranked"] is None:
            raise ValueError("chunks must be ranked before reporting")
        state["report"] = {
            "query": state["query"]["text"],
            "tenant": state["principal"]["tenant"],
            "kept": list(state["ranked"]["ids"]),
            "dropped": [chunk["id"] for chunk in state["filtered"]["dropped"]],
            "scores": dict(state["ranked"]["scores"]),
        }
    state["stage"] = stage
    return state


def run_retrieval(principal, query, chunks):
    """Scope, filter, rank and report one retrieval in a single call."""
    session = open_retrieval(principal, query, chunks)
    for stage in ("scoped", "filtered", "ranked", "reported"):
        session = advance_retrieval(session, stage)
    return dict(session["report"])