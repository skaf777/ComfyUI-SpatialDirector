"""Canonical serialization and digest of one FactRegistry snapshot.

The registry snapshot is formed once by the producer and carried by
``SPATIAL_FACTS_JSON``.  Every consumer hashes the payload it actually received
and compares that digest with the digest declared by the Resolved Cinematic
Scene.  No second fact model and no alternative canonical form exists here.

The canonical byte form is UTF-8 JSON with sorted keys, no insignificant
whitespace and no NaN/Infinity.  Arrays keep their order and numbers are not
rounded: the digest must detect any change to a spatial value, including a
reordering that changes meaning.
"""
from __future__ import annotations

import hashlib
import json

from .facts import FactRegistry, registry_to_json


def canonical_json_bytes(payload: dict) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def payload_sha256(payload: dict) -> str:
    return hashlib.sha256(
        canonical_json_bytes(payload)
    ).hexdigest()


def registry_snapshot(registry: FactRegistry) -> dict:
    return registry_to_json(registry)


def registry_sha256(registry: FactRegistry) -> str:
    return payload_sha256(
        registry_snapshot(registry)
    )


def verify_registry(
    payload: dict,
    expected_sha256: str,
) -> None:
    actual = payload_sha256(payload)

    if actual != expected_sha256:
        raise ValueError(
            "REGISTRY_MISMATCH: "
            f"expected={expected_sha256}; "
            f"actual={actual}"
        )
