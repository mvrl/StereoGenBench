#!/usr/bin/env python3
"""Frozen sample-level seed derivation for EXP-RES-METHOD-01."""

from __future__ import annotations

import hashlib


EXPERIMENT_ID = "EXP-RES-METHOD-01"
BASE_SEEDS = (42, 314159, 271828)
SEED_DERIVATION = (
    "first 31 bits, big-endian, of "
    "SHA256(UTF8(experiment_id|base_seed|sample_id))"
)


def derive_sample_seed(
    experiment_id: str,
    base_seed: int,
    sample_id: str,
) -> int:
    """Return the frozen non-negative 31-bit seed for one sample."""

    if experiment_id != EXPERIMENT_ID:
        raise ValueError(f"experiment_id must be {EXPERIMENT_ID}")
    if base_seed not in BASE_SEEDS:
        raise ValueError(f"base_seed must be one of {BASE_SEEDS}")
    if not sample_id or any(token in sample_id for token in ("|", "\r", "\n")):
        raise ValueError(
            "sample_id must be nonempty and must not contain '|', CR, or LF"
        )
    payload = f"{experiment_id}|{base_seed}|{sample_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False) & 0x7FFFFFFF
