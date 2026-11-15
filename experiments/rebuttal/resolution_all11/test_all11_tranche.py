#!/usr/bin/env python3
"""Local dependency-light tests for the frozen all-11 tranche."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from all11_common import (
    ContractError,
    assert_new_directory,
    load_config,
    shard_ids,
    task_row_count,
    validate_task_plan_against_config,
)
from merge_all11_scores import (
    _cell_summaries,
    _grid_deltas,
    _rank_stability,
)
from finalize_all11_tranche import (
    EXPECTED_TEMPLATE_FILES,
    _verify_template_snapshot,
)
from prepare_all11_inventory import build_task_plan, select_complete_case


ROOT = Path(__file__).resolve().parent
SCHEDULER_DIR = ROOT.parents[2] / "cluster/legacy/rebuttal/resolution_all11"
CONFIG_PATH = ROOT / "all11_resolution_config.example.json"


class FrozenContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_bytes = CONFIG_PATH.read_bytes()
        cls.config_sha = hashlib.sha256(cls.config_bytes).hexdigest()
        cls.config = load_config(CONFIG_PATH, cls.config_sha)

    def test_frozen_cardinalities(self) -> None:
        self.assertEqual(self.config["expected_task_count"], 264)
        self.assertEqual(self.config["expected_merged_rows"], 16170)
        self.assertEqual(len(self.config["methods"]), 11)
        self.assertEqual(
            [branch["expected_selected_rows"] for branch in self.config["branches"]],
            [286, 204],
        )

    def test_config_hash_detects_variant_mutation(self) -> None:
        mutated = copy.deepcopy(self.config)
        mutated["methods"][0]["variant"] = "not-the-frozen-variant"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mutated.json"
            path.write_text(json.dumps(mutated), encoding="utf-8")
            with self.assertRaises(ContractError):
                load_config(path, self.config_sha)

    def test_exact_complete_case_selection(self) -> None:
        manifest = {"a", "b", "c", "d"}
        uniform = select_complete_case(
            manifest,
            [set(manifest), set(manifest)],
            "all_methods_exact_manifest",
            4,
            "uniform",
        )
        self.assertEqual(uniform, ["a", "b", "c", "d"])
        ipd = select_complete_case(
            manifest,
            [set(manifest), {"a", "b"}, {"a", "b", "c"}],
            "all_method_complete_case_intersection",
            2,
            "ipd_gaussian",
        )
        self.assertEqual(ipd, ["a", "b"])
        with self.assertRaises(ContractError):
            select_complete_case(
                manifest,
                [set(manifest), {"a", "b"}],
                "all_methods_exact_manifest",
                4,
                "uniform",
            )
        with self.assertRaises(ContractError):
            select_complete_case(
                manifest,
                [set(manifest), {"a", "b"}],
                "all_method_complete_case_intersection",
                3,
                "ipd_gaussian",
            )

    def test_shard_partition_is_exact(self) -> None:
        for count, expected_counts in ((286, [72, 72, 71, 71]), (204, [51] * 4)):
            ids = [f"sample_{index:04d}" for index in range(count)]
            shards = [shard_ids(ids, index, 4) for index in range(4)]
            self.assertEqual([len(shard) for shard in shards], expected_counts)
            self.assertEqual(
                [task_row_count(count, index, 4) for index in range(4)],
                expected_counts,
            )
            flattened = [sample for shard in shards for sample in shard]
            self.assertEqual(set(flattened), set(ids))
            self.assertEqual(len(flattened), len(set(flattened)))

    def test_task_plan_reconstructs_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            prepare = Path(temporary) / "prepare"
            rows = build_task_plan(
                self.config,
                prepare,
                {"uniform": 286, "ipd_gaussian": 204},
            )
            validate_task_plan_against_config(self.config, rows, prepare)
            self.assertEqual(len(rows), 264)
            tampered = [dict(row) for row in rows]
            tampered[17]["variant"] = "tampered"
            with self.assertRaises(ContractError):
                validate_task_plan_against_config(
                    self.config, tampered, prepare
                )

    def test_no_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            allowed = Path(temporary) / "allowed"
            allowed.mkdir()
            new = allowed / "new"
            assert_new_directory(new, allowed)
            new.mkdir()
            with self.assertRaises(ContractError):
                assert_new_directory(new, allowed)
            with self.assertRaises(ContractError):
                assert_new_directory(Path(temporary) / "outside", allowed)


class AnalysisShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(CONFIG_PATH)
        grid_by_id = {
            grid["grid_id"]: grid for grid in cls.config["grids"]
        }
        rows: list[dict[str, object]] = []
        for branch_index, branch in enumerate(cls.config["branches"]):
            branch_name = branch["branch"]
            count = branch["expected_selected_rows"]
            for grid_index, grid_id in enumerate(
                ("416x240", "624x360", "832x480")
            ):
                grid = grid_by_id[grid_id]
                for method_index, method in enumerate(cls.config["methods"]):
                    for sample_index in range(count):
                        rows.append(
                            {
                                "branch": branch_name,
                                "grid_id": grid_id,
                                "width": grid["width"],
                                "height": grid["height"],
                                "method": method["method"],
                                "variant": method["variant"],
                                "media_type": method["media_type"],
                                "tier": method["tier"],
                                "sample_view_id": (
                                    f"{branch_name}_{sample_index:04d}"
                                ),
                                "sample_id": f"sample_{sample_index:04d}",
                                "map_name": "map",
                                "scene_name": "scene",
                                "frames_evaluated": 8,
                                "psnr": str(
                                    20
                                    + method_index
                                    + grid_index * 0.1
                                    + sample_index * 1e-6
                                    + branch_index * 1e-4
                                ),
                                "ssim": str(
                                    0.5
                                    + method_index * 0.01
                                    + grid_index * 0.001
                                    + sample_index * 1e-8
                                ),
                                "prediction": "/prediction.mp4",
                                "target_rgb": "/target.mp4",
                                "task_id": 0,
                            }
                        )
        cls.rows = rows

    def test_complete_analytics_shapes(self) -> None:
        self.assertEqual(len(self.rows), 16170)
        summaries, _ = _cell_summaries(self.rows)
        deltas = _grid_deltas(self.rows)
        stability = _rank_stability(summaries)
        self.assertEqual(len(summaries), 66)
        self.assertEqual(len(deltas), 88)
        self.assertEqual(len(stability), 24)
        self.assertEqual(
            {row["pool"] for row in stability},
            {"G0:image", "G0:video", "G2:video"},
        )
        self.assertTrue(
            all(row["top1_same"] == "true" for row in stability)
        )
        self.assertTrue(
            all(
                abs(float(row["spearman_rho"]) - 1.0) < 1e-12
                for row in stability
            )
        )
        singleton_methods = {"StereoSpace", "Mono2Stereo"}
        singleton_rows = [
            row for row in summaries if row["method"] in singleton_methods
        ]
        self.assertTrue(
            all(
                row["psnr_rank_within_tier_media"] == ""
                and row["ssim_rank_within_tier_media"] == ""
                for row in singleton_rows
            )
        )
        self.assertTrue(
            all(
                "rank_all_11" not in field
                and "rank_within_media_type" not in field
                for field in summaries[0]
            )
        )


class SchedulerTemplateTests(unittest.TestCase):
    def test_template_checksum_closes_exact_file_set(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            staged = Path(temporary)
            checksums = []
            for name in sorted(EXPECTED_TEMPLATE_FILES):
                source = ROOT / name
                if name == "all11_resolution_config.frozen.json":
                    source = CONFIG_PATH
                elif name.endswith((".sbatch", ".sh")):
                    source = SCHEDULER_DIR / name
                data = source.read_bytes()
                (staged / name).write_bytes(data)
                checksums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
            (staged / "TEMPLATE_SHA256SUMS").write_text("\n".join(checksums))
            hashes = _verify_template_snapshot(staged)
            self.assertEqual(set(hashes), EXPECTED_TEMPLATE_FILES)
            (staged / "all11_common.py").write_text("modified")
            with self.assertRaises(ContractError):
                _verify_template_snapshot(staged)

    def test_cpu_only_and_exact_array(self) -> None:
        score = (SCHEDULER_DIR / "score_all11_cpu_array.sbatch").read_text(
            encoding="utf-8"
        )
        all_scheduler = "\n".join(
            (SCHEDULER_DIR / name).read_text(encoding="utf-8")
            for name in (
                "prepare_all11_cpu.sbatch",
                "score_all11_cpu_array.sbatch",
                "merge_finalize_all11_cpu.sbatch",
            )
        )
        self.assertIn("#SBATCH --array=0-263%16", score)
        self.assertNotIn("--gres", all_scheduler)
        runner = (ROOT / "run_all11_score_task.py").read_text(encoding="utf-8")
        self.assertIn('"--device",\n        "cpu"', runner)
        self.assertNotIn("--skip-existing", runner)
        self.assertNotIn("--allow-missing-predictions", runner)
        submit = (SCHEDULER_DIR / "submit_all11.sh").read_text(encoding="utf-8")
        self.assertIn('--dependency="afterany:${SCORE_JOB}"', submit)
        self.assertIn("afterany:%s", submit)
        self.assertIn("realpath -m", submit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
