"""Canonical entity resolution between budget amendment authors and TSE candidates."""

from __future__ import annotations

from collections import defaultdict

import polars as pl

from radar_emendas.processing.normalization import (
    classify_author_type,
    normalize_text,
    strip_honorific_titles,
)

_IGNORED_TOKENS: frozenset[str] = frozenset({"DA", "DE", "DO", "DAS", "DOS", "E"})


def _register_lookup(
    mapping: dict[str, str],
    key: str,
    canonical_candidate: str,
) -> None:
    if key and key not in mapping:
        mapping[key] = canonical_candidate


def _meaningful_tokens(name: str) -> list[str]:
    return [
        tok
        for tok in normalize_text(name).split()
        if len(tok) >= 3 and tok not in _IGNORED_TOKENS
    ]


def _unique_token_subset_match(
    stripped_author: str,
    token_index: dict[str, set[str]],
) -> str | None:
    tokens = _meaningful_tokens(stripped_author)
    if len(tokens) < 2:
        return None
    postings = [token_index.get(tok) for tok in tokens]
    if any(p is None for p in postings):
        return None
    sets = [p for p in postings if p is not None]
    sets.sort(key=len)
    candidates = set(sets[0])
    for other in sets[1:]:
        candidates &= other
        if not candidates:
            return None
    if len(candidates) == 1:
        return next(iter(candidates))
    return None


def resolve_authors_to_tse(
    authors: list[str],
    parliamentarians_df: pl.DataFrame | None,
    tse_candidates_df: pl.DataFrame,
) -> pl.DataFrame:
    """Map amendment authors to canonical TSE `candidate_name_norm` with confidence scores.

    Distinguishes collective authors (`BANCADA`, `COMISSAO`, `RELATOR`) from individuals
    and carries explicit `match_confidence` and `match_method` metadata to prevent
    false "zero-vote" attributions caused by honorific prefixes or ballot-name variants.
    """
    schema = {
        "author_name_norm": pl.String,
        "author_type": pl.String,
        "matched_tse_name": pl.String,
        "author_matched_tse": pl.Boolean,
        "match_confidence": pl.Float64,
        "match_method": pl.String,
    }
    if not authors:
        return pl.DataFrame(schema=schema)

    exact_lookup: dict[str, str] = {}
    stripped_lookup: dict[str, str] = {}
    token_index: dict[str, set[str]] = defaultdict(set)

    for row in tse_candidates_df.iter_rows(named=True):
        cand = normalize_text(row.get("candidate_name_norm"))
        ballot = normalize_text(row.get("ballot_name_norm"))
        if not cand:
            continue
        _register_lookup(exact_lookup, cand, cand)
        _register_lookup(exact_lookup, ballot, cand)
        _register_lookup(stripped_lookup, strip_honorific_titles(cand), cand)
        _register_lookup(stripped_lookup, strip_honorific_titles(ballot), cand)
        for tok in set(_meaningful_tokens(cand) + _meaningful_tokens(ballot)):
            token_index[tok].add(cand)

    parl_to_full: dict[str, str] = {}
    if parliamentarians_df is not None and not parliamentarians_df.is_empty():
        for row in parliamentarians_df.iter_rows(named=True):
            parl_norm = normalize_text(row.get("name_norm") or row.get("name"))
            full_norm = normalize_text(row.get("full_name"))
            if parl_norm and full_norm:
                _register_lookup(parl_to_full, parl_norm, full_norm)
                _register_lookup(parl_to_full, strip_honorific_titles(parl_norm), full_norm)

    resolved_rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for raw_author in authors:
        author_norm = normalize_text(raw_author)
        if not author_norm or author_norm in seen:
            continue
        seen.add(author_norm)

        author_type = classify_author_type(author_norm)
        if author_type == "collective":
            resolved_rows.append(
                {
                    "author_name_norm": author_norm,
                    "author_type": "collective",
                    "matched_tse_name": None,
                    "author_matched_tse": False,
                    "match_confidence": 0.0,
                    "match_method": "collective_non_person",
                }
            )
            continue

        matched_name = exact_lookup.get(author_norm)
        if matched_name:
            resolved_rows.append(
                {
                    "author_name_norm": author_norm,
                    "author_type": "individual",
                    "matched_tse_name": matched_name,
                    "author_matched_tse": True,
                    "match_confidence": 1.0,
                    "match_method": "exact",
                }
            )
            continue

        stripped_author = strip_honorific_titles(author_norm)
        full_name = parl_to_full.get(author_norm) or parl_to_full.get(stripped_author)
        if full_name:
            bridge_match = exact_lookup.get(full_name) or stripped_lookup.get(
                strip_honorific_titles(full_name)
            )
            if bridge_match:
                resolved_rows.append(
                    {
                        "author_name_norm": author_norm,
                        "author_type": "individual",
                        "matched_tse_name": bridge_match,
                        "author_matched_tse": True,
                        "match_confidence": 0.95,
                        "match_method": "parliamentarian_bridge",
                    }
                )
                continue

        stripped_match = stripped_lookup.get(stripped_author)
        if stripped_match:
            resolved_rows.append(
                {
                    "author_name_norm": author_norm,
                    "author_type": "individual",
                    "matched_tse_name": stripped_match,
                    "author_matched_tse": True,
                    "match_confidence": 0.90,
                    "match_method": "title_stripped",
                }
            )
            continue

        unique_subset = _unique_token_subset_match(stripped_author, token_index)
        if unique_subset:
            resolved_rows.append(
                {
                    "author_name_norm": author_norm,
                    "author_type": "individual",
                    "matched_tse_name": unique_subset,
                    "author_matched_tse": True,
                    "match_confidence": 0.85,
                    "match_method": "token_subset_unique",
                }
            )
            continue

        resolved_rows.append(
            {
                "author_name_norm": author_norm,
                "author_type": "individual",
                "matched_tse_name": None,
                "author_matched_tse": False,
                "match_confidence": 0.0,
                "match_method": "unmatched",
            }
        )

    return pl.DataFrame(resolved_rows, schema=schema)
