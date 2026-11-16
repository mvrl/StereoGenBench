#!/usr/bin/env python3
"""Read-only verification of the frozen all-11 scorer contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from all11_common import load_config, require_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config, args.expected_config_sha256)
    evaluator = Path(config["server"]["evaluator"]["path"])
    require_sha256(
        evaluator,
        str(config["server"]["evaluator"]["sha256"]),
        "frozen evaluator",
    )
    manifest_hashes: dict[str, str] = {}
    for branch in config["branches"]:
        manifest = Path(branch["manifest"])
        manifest_hashes[str(branch["branch"])] = require_sha256(
            manifest,
            str(branch["manifest_sha256"]),
            f"{branch['branch']} source manifest",
        )
    print(
        json.dumps(
            {
                "status": "contract_valid",
                "experiment_id": config["experiment_id"],
                "config_sha256": args.expected_config_sha256,
                "evaluator_sha256": config["server"]["evaluator"]["sha256"],
                "manifest_sha256": manifest_hashes,
                "expected_task_count": config["expected_task_count"],
                "expected_merged_rows": config["expected_merged_rows"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
