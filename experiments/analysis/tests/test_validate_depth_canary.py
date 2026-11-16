from __future__ import annotations

import csv
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from analysis_core import file_sha256
from validate_depth_canary import (
    CONFIG_SCHEMA_VERSION,
    EXPERIMENT_ID,
    SCHEMA_VERSION,
    _decode_depth_code,
    _encode_depth_m,
    _write_json,
    main,
    validate_depth_canary,
)


MANIFEST_FIELDS = [
    "fixture_id",
    "sample_id",
    "fixture_type",
    "expected_valid",
    "expected_boundary",
    "plane_distance_m",
    "plane_slant_deg",
    "fov_deg",
    "baseline_m",
    "fx_px",
    "fy_px",
    "cx_px",
    "cy_px",
    "camera_pose_id",
    "pixel_x",
    "pixel_y",
    "expected_optical_axis_m",
    "expected_ray_range_m",
    "expected_optical_axis_code",
    "expected_ray_range_code",
    "expected_optical_axis_projection_x_px",
    "expected_optical_axis_projection_y_px",
    "expected_ray_range_projection_x_px",
    "expected_ray_range_projection_y_px",
]

OBSERVATION_FIELDS = [
    "fixture_id",
    "sample_id",
    "raw_depth_m",
    "encoded_code",
    "decoded_depth_m",
    "observed_valid",
    "observed_boundary",
    "observed_projection_x_px",
    "observed_projection_y_px",
]


class DepthCanaryValidatorTests(unittest.TestCase):
    def _write_case(
        self,
        root: Path,
        *,
        mode: str = "optical_axis",
        omit_samples: set[str] | None = None,
        invalid_normal_sample: str | None = None,
        boundary_label_override: tuple[str, str] | None = None,
        midpoint_tolerances: bool = False,
    ) -> dict[str, object]:
        omit_samples = omit_samples or set()
        manifest_path = root / "fixtures.csv"
        observations_path = root / "observations.csv"
        config_path = root / "config.json"
        raw_artifact = root / "renderer_raw.bin"
        encoded_artifact = root / "encoded.ffv1"
        decoded_artifact = root / "decoded.f32"

        normal_specs = [
            {
                "fixture_id": "fronto",
                "sample_id": "fronto_edge",
                "fixture_type": "fronto_parallel",
                "plane_distance_m": 2.0,
                "plane_slant_deg": 0.0,
                "fov_deg": 90.0,
                "baseline_m": 0.1,
                "expected_optical_axis_m": 2.0,
                "expected_ray_range_m": 2.5,
                "expected_optical_axis_projection_x_px": 100.0,
                "expected_optical_axis_projection_y_px": 100.0,
                "expected_ray_range_projection_x_px": 101.0,
                "expected_ray_range_projection_y_px": 100.0,
            },
            {
                "fixture_id": "slanted",
                "sample_id": "slanted_edge",
                "fixture_type": "slanted",
                "plane_distance_m": 4.0,
                "plane_slant_deg": 25.0,
                "fov_deg": 75.0,
                "baseline_m": 0.4,
                "expected_optical_axis_m": 4.0,
                "expected_ray_range_m": 5.0,
                "expected_optical_axis_projection_x_px": 200.0,
                "expected_optical_axis_projection_y_px": 200.0,
                "expected_ray_range_projection_x_px": 202.0,
                "expected_ray_range_projection_y_px": 200.0,
            },
        ]
        manifest_rows: list[dict[str, object]] = []
        for index, spec in enumerate(normal_specs):
            oa_m = float(spec["expected_optical_axis_m"])
            rr_m = float(spec["expected_ray_range_m"])
            manifest_rows.append(
                {
                    **spec,
                    "expected_valid": "true",
                    "expected_boundary": "none",
                    "fx_px": 640.0,
                    "fy_px": 640.0,
                    "cx_px": 639.5,
                    "cy_px": 359.5,
                    "camera_pose_id": f"pose_{index}",
                    "pixel_x": 900 + index,
                    "pixel_y": 300 + index,
                    "expected_optical_axis_code": _encode_depth_m(oa_m),
                    "expected_ray_range_code": _encode_depth_m(rr_m),
                }
            )

        boundary_specs = [
            ("boundary_invalid", "invalid_pixel", "invalid", "", 0),
            ("boundary_lower", "lower_pixel", "lower", 0.1, 1),
            ("boundary_upper", "upper_pixel", "upper", 5000.0, 65535),
        ]
        for index, (
            fixture_id,
            sample_id,
            boundary,
            expected_m,
            expected_code,
        ) in enumerate(boundary_specs):
            manifest_rows.append(
                {
                    "fixture_id": fixture_id,
                    "sample_id": sample_id,
                    "fixture_type": "boundary",
                    "expected_valid": (
                        "false" if boundary == "invalid" else "true"
                    ),
                    "expected_boundary": boundary,
                    "plane_distance_m": "",
                    "plane_slant_deg": "",
                    "fov_deg": "",
                    "baseline_m": "",
                    "fx_px": "",
                    "fy_px": "",
                    "cx_px": "",
                    "cy_px": "",
                    "camera_pose_id": "codec",
                    "pixel_x": index,
                    "pixel_y": 0,
                    "expected_optical_axis_m": expected_m,
                    "expected_ray_range_m": expected_m,
                    "expected_optical_axis_code": expected_code,
                    "expected_ray_range_code": expected_code,
                    "expected_optical_axis_projection_x_px": "",
                    "expected_optical_axis_projection_y_px": "",
                    "expected_ray_range_projection_x_px": "",
                    "expected_ray_range_projection_y_px": "",
                }
            )

        with manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=MANIFEST_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        code_differences = [
            abs(
                int(row["expected_optical_axis_code"])
                - int(row["expected_ray_range_code"])
            )
            for row in manifest_rows
            if row["fixture_type"] != "boundary"
        ]
        tolerances = (
            {
                "code_units": math.ceil(max(code_differences) / 2),
                "metres": 0.75,
                "projection_residual_px": 1.0,
            }
            if midpoint_tolerances
            else {
                "code_units": 0,
                "metres": 0.01,
                "projection_residual_px": 0.05,
            }
        )
        config = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "experiment_id": EXPERIMENT_ID,
            "renderer_provenance": {
                "unreal_version": "test-unreal",
                "generation_build_sha256": "1" * 64,
                "scene_sha256": "2" * 64,
                "material_sha256": "3" * 64,
                "render_command_sha256": "4" * 64,
            },
            "fixture_manifest_sha256": file_sha256(manifest_path),
            "required_normal_fixture_ids": ["fronto", "slanted"],
            "discriminative_fixture_ids": ["fronto", "slanted"],
            "required_boundary_fixture_ids": [
                "boundary_invalid",
                "boundary_lower",
                "boundary_upper",
            ],
            "minimum_fixture_coverage": 0.95,
            "tolerances": tolerances,
            "codec": {
                "encoding": "log",
                "invalid_code": 0,
                "min_depth_m": 0.1,
                "max_depth_m": 5000.0,
                "valid_levels": 65534,
                "rounding": "nearest_even",
            },
        }
        config_path.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        observation_rows: list[dict[str, object]] = []
        for row in manifest_rows:
            sample_id = str(row["sample_id"])
            if sample_id in omit_samples:
                continue
            if row["fixture_type"] == "boundary":
                boundary = str(row["expected_boundary"])
                raw = {
                    "invalid": "",
                    "lower": 0.05,
                    "upper": 6000.0,
                }[boundary]
                code = int(row["expected_optical_axis_code"])
                decoded = "" if code == 0 else _decode_depth_code(code)
                observed_boundary = boundary
                if (
                    boundary_label_override is not None
                    and boundary_label_override[0] == sample_id
                ):
                    observed_boundary = boundary_label_override[1]
                observation_rows.append(
                    {
                        "fixture_id": row["fixture_id"],
                        "sample_id": sample_id,
                        "raw_depth_m": raw,
                        "encoded_code": code,
                        "decoded_depth_m": decoded,
                        "observed_valid": (
                            "false" if boundary == "invalid" else "true"
                        ),
                        "observed_boundary": observed_boundary,
                        "observed_projection_x_px": "",
                        "observed_projection_y_px": "",
                    }
                )
                continue

            if sample_id == invalid_normal_sample:
                observation_rows.append(
                    {
                        "fixture_id": row["fixture_id"],
                        "sample_id": sample_id,
                        "raw_depth_m": "",
                        "encoded_code": 0,
                        "decoded_depth_m": "",
                        "observed_valid": "false",
                        "observed_boundary": "invalid",
                        "observed_projection_x_px": row[
                            "expected_optical_axis_projection_x_px"
                        ],
                        "observed_projection_y_px": row[
                            "expected_optical_axis_projection_y_px"
                        ],
                    }
                )
                continue

            if mode == "optical_axis":
                depth = float(row["expected_optical_axis_m"])
                projection_x = float(
                    row["expected_optical_axis_projection_x_px"]
                )
                projection_y = float(
                    row["expected_optical_axis_projection_y_px"]
                )
            elif mode == "ray_range":
                depth = float(row["expected_ray_range_m"])
                projection_x = float(
                    row["expected_ray_range_projection_x_px"]
                )
                projection_y = float(
                    row["expected_ray_range_projection_y_px"]
                )
            elif mode == "midpoint":
                depth = math.sqrt(
                    float(row["expected_optical_axis_m"])
                    * float(row["expected_ray_range_m"])
                )
                projection_x = (
                    float(row["expected_optical_axis_projection_x_px"])
                    + float(row["expected_ray_range_projection_x_px"])
                ) / 2.0
                projection_y = (
                    float(row["expected_optical_axis_projection_y_px"])
                    + float(row["expected_ray_range_projection_y_px"])
                ) / 2.0
            elif mode == "neither":
                depth = 20.0
                projection_x = 500.0
                projection_y = 500.0
            else:
                raise AssertionError(f"Unknown test mode: {mode}")
            code = _encode_depth_m(depth)
            observation_rows.append(
                {
                    "fixture_id": row["fixture_id"],
                    "sample_id": sample_id,
                    "raw_depth_m": depth,
                    "encoded_code": code,
                    "decoded_depth_m": _decode_depth_code(code),
                    "observed_valid": "true",
                    "observed_boundary": "none",
                    "observed_projection_x_px": projection_x,
                    "observed_projection_y_px": projection_y,
                }
            )

        with observations_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=OBSERVATION_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(observation_rows)

        raw_artifact.write_bytes(b"renderer raw analytic fixture\n")
        encoded_artifact.write_bytes(b"ffv1 gray16le analytic fixture\n")
        decoded_artifact.write_bytes(b"decoded metres analytic fixture\n")

        return {
            "config": config_path,
            "manifest": manifest_path,
            "observations": observations_path,
            "raw": raw_artifact,
            "encoded": encoded_artifact,
            "decoded": decoded_artifact,
        }

    def _validate(self, paths: dict[str, object]) -> dict[str, object]:
        return validate_depth_canary(
            Path(paths["config"]),
            Path(paths["manifest"]),
            Path(paths["observations"]),
            expected_config_sha256=file_sha256(Path(paths["config"])),
            expected_observations_sha256=file_sha256(
                Path(paths["observations"])
            ),
            raw_artifact_path=Path(paths["raw"]),
            expected_raw_artifact_sha256=file_sha256(Path(paths["raw"])),
            encoded_artifact_path=Path(paths["encoded"]),
            expected_encoded_artifact_sha256=file_sha256(
                Path(paths["encoded"])
            ),
            decoded_artifact_path=Path(paths["decoded"]),
            expected_decoded_artifact_sha256=file_sha256(
                Path(paths["decoded"])
            ),
        )

    def test_optical_axis_is_uniquely_supported(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._validate(
                self._write_case(Path(temp_dir), mode="optical_axis")
            )

        self.assertEqual(result["schema_version"], SCHEMA_VERSION)
        self.assertEqual(result["claim"]["status"], "OPTICAL_AXIS_SUPPORTED")
        self.assertTrue(result["decision_flags"]["optical_axis_supported"])
        self.assertFalse(result["decision_flags"]["ray_range_supported"])
        self.assertTrue(result["decision_flags"]["boundary_pass"])
        self.assertTrue(result["design_distinguishability"]["pass"])
        fronto = result["fixture_results"]["fronto"]
        self.assertEqual(fronto["total"], 1)
        self.assertEqual(fronto["valid"], 1)
        self.assertEqual(fronto["invalid"], 0)
        self.assertEqual(
            fronto["conventions"]["optical_axis"]["mismatch_count"],
            0,
        )
        self.assertGreater(
            fronto["conventions"]["ray_range"]["mismatch_count"],
            0,
        )
        for source in ("raw_artifact", "encoded_artifact", "decoded_artifact"):
            self.assertTrue(result["provenance"][source]["hash_verified"])

    def test_ray_range_is_uniquely_supported(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._validate(
                self._write_case(Path(temp_dir), mode="ray_range")
            )

        self.assertEqual(result["claim"]["status"], "RAY_RANGE_SUPPORTED")
        self.assertFalse(result["decision_flags"]["optical_axis_supported"])
        self.assertTrue(result["decision_flags"]["ray_range_supported"])

    def test_both_pass_is_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._validate(
                self._write_case(
                    Path(temp_dir),
                    mode="midpoint",
                    midpoint_tolerances=True,
                )
            )

        self.assertEqual(result["claim"]["status"], "INCONCLUSIVE")
        self.assertEqual(
            result["claim"]["inconclusive_reason"],
            "both_conventions_passed",
        )
        self.assertTrue(
            result["convention_decisions"]["optical_axis"][
                "all_required_fixtures_pass"
            ]
        )
        self.assertTrue(
            result["convention_decisions"]["ray_range"][
                "all_required_fixtures_pass"
            ]
        )

    def test_both_fail_is_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._validate(
                self._write_case(Path(temp_dir), mode="neither")
            )

        self.assertEqual(result["claim"]["status"], "INCONCLUSIVE")
        self.assertEqual(
            result["claim"]["inconclusive_reason"],
            "both_conventions_failed",
        )

    def test_missing_observation_is_partial(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._validate(
                self._write_case(
                    Path(temp_dir),
                    omit_samples={"fronto_edge"},
                )
            )

        self.assertEqual(result["claim"]["status"], "PARTIAL")
        completeness = result["denominator_and_completeness"]
        self.assertEqual(completeness["total_missing"], 1)
        self.assertIn("missing_observations", completeness["partial_reasons"])
        self.assertIn(
            "normal_fixture_coverage_below_minimum",
            completeness["partial_reasons"],
        )

    def test_invalid_normal_observation_is_partial(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._validate(
                self._write_case(
                    Path(temp_dir),
                    invalid_normal_sample="fronto_edge",
                )
            )

        self.assertEqual(result["claim"]["status"], "PARTIAL")
        self.assertEqual(
            result["denominator_and_completeness"]["normal_invalid_count"],
            1,
        )
        self.assertIn(
            "invalid_observations_in_normal_fixtures",
            result["denominator_and_completeness"]["partial_reasons"],
        )

    def test_boundary_failure_is_separate_and_partial(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._validate(
                self._write_case(
                    Path(temp_dir),
                    boundary_label_override=("lower_pixel", "none"),
                )
            )

        self.assertEqual(result["claim"]["status"], "PARTIAL")
        self.assertFalse(result["decision_flags"]["boundary_pass"])
        lower = result["fixture_results"]["boundary_lower"]
        self.assertFalse(lower["boundary"]["pass"])
        self.assertEqual(lower["boundary"]["mismatch_count"], 1)

    def test_hash_mismatches_raise_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = self._write_case(Path(temp_dir))
            with self.assertRaisesRegex(ValueError, "frozen config SHA-256 mismatch"):
                validate_depth_canary(
                    Path(paths["config"]),
                    Path(paths["manifest"]),
                    Path(paths["observations"]),
                    expected_config_sha256="0" * 64,
                    expected_observations_sha256=file_sha256(
                        Path(paths["observations"])
                    ),
                    raw_artifact_path=Path(paths["raw"]),
                    expected_raw_artifact_sha256=file_sha256(
                        Path(paths["raw"])
                    ),
                    encoded_artifact_path=Path(paths["encoded"]),
                    expected_encoded_artifact_sha256=file_sha256(
                        Path(paths["encoded"])
                    ),
                    decoded_artifact_path=Path(paths["decoded"]),
                    expected_decoded_artifact_sha256=file_sha256(
                        Path(paths["decoded"])
                    ),
                )

            with self.assertRaisesRegex(ValueError, "raw artifact SHA-256 mismatch"):
                validate_depth_canary(
                    Path(paths["config"]),
                    Path(paths["manifest"]),
                    Path(paths["observations"]),
                    expected_config_sha256=file_sha256(Path(paths["config"])),
                    expected_observations_sha256=file_sha256(
                        Path(paths["observations"])
                    ),
                    raw_artifact_path=Path(paths["raw"]),
                    expected_raw_artifact_sha256="0" * 64,
                    encoded_artifact_path=Path(paths["encoded"]),
                    expected_encoded_artifact_sha256=file_sha256(
                        Path(paths["encoded"])
                    ),
                    decoded_artifact_path=Path(paths["decoded"]),
                    expected_decoded_artifact_sha256=file_sha256(
                        Path(paths["decoded"])
                    ),
                )

    def test_schema_and_manifest_hash_mismatches_raise(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_case(root)
            config_path = Path(paths["config"])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["schema_version"] = "wrong-schema"
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "schema_version mismatch"):
                self._validate(paths)

            config["schema_version"] = CONFIG_SCHEMA_VERSION
            config["fixture_manifest_sha256"] = "f" * 64
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "fixture manifest SHA-256 mismatch",
            ):
                self._validate(paths)

    def test_csv_schema_codec_and_design_mismatches_raise(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_case(root)
            observations_path = Path(paths["observations"])
            with observations_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as stream:
                rows = list(csv.DictReader(stream))
            reduced_fields = [
                field
                for field in OBSERVATION_FIELDS
                if field != "observed_boundary"
            ]
            with observations_path.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=reduced_fields,
                    extrasaction="ignore",
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(
                ValueError,
                "observations CSV schema mismatch",
            ):
                self._validate(paths)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_case(root)
            config_path = Path(paths["config"])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["codec"]["max_depth_m"] = 4000.0
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "codec config does not match",
            ):
                self._validate(paths)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_case(root)
            config_path = Path(paths["config"])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["discriminative_fixture_ids"] = ["fronto"]
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "must include both fronto_parallel and slanted/off_axis",
            ):
                self._validate(paths)

    def test_deterministic_json_and_cli_output_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_case(root)
            result = self._validate(paths)
            first = root / "first.json"
            second = root / "second.json"
            self.assertEqual(_write_json(first, result), _write_json(second, result))
            self.assertEqual(first.read_bytes(), second.read_bytes())

            output = root / "cli.json"
            argv = [
                "validate_depth_canary.py",
                "--config",
                str(paths["config"]),
                "--expected-config-sha256",
                file_sha256(Path(paths["config"])),
                "--fixture-manifest",
                str(paths["manifest"]),
                "--observations",
                str(paths["observations"]),
                "--expected-observations-sha256",
                file_sha256(Path(paths["observations"])),
                "--raw-artifact",
                str(paths["raw"]),
                "--expected-raw-artifact-sha256",
                file_sha256(Path(paths["raw"])),
                "--encoded-artifact",
                str(paths["encoded"]),
                "--expected-encoded-artifact-sha256",
                file_sha256(Path(paths["encoded"])),
                "--decoded-artifact",
                str(paths["decoded"]),
                "--expected-decoded-artifact-sha256",
                file_sha256(Path(paths["decoded"])),
                "--output-json",
                str(output),
            ]
            captured = io.StringIO()
            with patch.object(sys, "argv", argv), redirect_stdout(captured):
                main()
            self.assertTrue(output.is_file())
            self.assertIn(
                f"output_sha256={file_sha256(output)}",
                captured.getvalue(),
            )
            decoded = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(list(decoded), sorted(decoded))


if __name__ == "__main__":
    unittest.main()
