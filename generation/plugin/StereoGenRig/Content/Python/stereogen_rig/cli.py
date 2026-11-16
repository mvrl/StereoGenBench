"""Host command line: install the plugin, check a config, run a batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import user_config
from .user_config import ConfigError, UserConfig


PLUGIN_NAME = "StereoGenRig"
MANIFEST_NAME = "install_manifest.json"
STATUS_FILE_NAME = "run_status.json"

# Host-side packages the scene postprocess imports.
_HOST_MODULES = ("numpy", "OpenEXR", "av")
# Engine sources, relative to the repository's generation/ directory, and where
# they live inside the plugin. The plugin mirrors generation/script and
# generation/tools so the engine finds its postprocess scripts unchanged.
_ENGINE_SOURCES = (
    ("script/ue_dataset_engine", "Content/Python/ue_dataset_engine", "*.py"),
    ("script", "Content/Python", "postprocess_*.py"),
    ("script", "Content/Python", "convert_depth_archives_uint16_m.py"),
    ("script", "Content/Python", "depth_archive_utils.py"),
    ("script", "Content/Python", "launch_config.py"),
    ("tools", "Content/tools", "depth_npz_ffv1_roundtrip.py"),
    ("stereogenbench_io", "Content/stereogenbench_io", "*.py"),
)
_TEMPLATE_PATTERNS = (
    f"{PLUGIN_NAME}.uplugin",
    "Content/Python/init_unreal.py",
    "Content/Python/stereogen_rig/*.py",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stereogen",
        description="Multi-camera RGB and depth generation in your own Unreal project.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    install = commands.add_parser("install", help="Copy the plugin into an Unreal project.")
    install.add_argument("--project", required=True, help="Path to the .uproject file.")

    doctor = commands.add_parser("doctor", help="Check a config, the project, and host tools.")
    doctor.add_argument("--config", required=True, help="Generation config (.toml or .json).")

    run = commands.add_parser("run", help="Render and postprocess the configured scenes.")
    run.add_argument("--config", required=True, help="Generation config (.toml or .json).")
    run.add_argument("--keep-open", action="store_true", help="Leave the editor open afterwards.")
    run.add_argument("--timeout-min", type=float, default=0.0, help="Stop waiting after this many minutes.")
    run.add_argument(
        "--editor-arg",
        action="append",
        default=[],
        help="Extra Unreal Editor argument; repeat for several.",
    )

    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    try:
        if args.command == "install":
            return _install(Path(args.project))
        config = user_config.load_config(args.config)
        if args.command == "doctor":
            return 0 if _doctor(config) else 1
        return _run(config, args.keep_open, args.timeout_min, args.editor_arg)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


# --- install -----------------------------------------------------------------


def _install(uproject: Path) -> int:
    uproject = uproject.expanduser().resolve()
    if uproject.suffix.lower() != ".uproject" or not uproject.is_file():
        raise ConfigError(f"Not a .uproject file: {uproject}")
    files = _plugin_files()
    destination = uproject.parent / "Plugins" / PLUGIN_NAME
    if destination.exists():
        shutil.rmtree(destination)
    for relative_path, source in files.items():
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    manifest = {relative_path: _sha256(source) for relative_path, source in files.items()}
    (destination / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Installed {PLUGIN_NAME} ({len(files)} files) into {destination}")
    return 0


def _plugin_files() -> Dict[str, Path]:
    """Plugin-relative path -> source file, assembled from this checkout."""
    template_root = Path(__file__).resolve().parents[3]
    generation_root = template_root.parents[1]
    if not (generation_root / "script" / "ue_dataset_engine").is_dir():
        raise ConfigError(
            "`install` assembles the plugin from the repository checkout; "
            f"no engine sources were found under {generation_root}."
        )
    files: Dict[str, Path] = {}
    for pattern in _TEMPLATE_PATTERNS:
        for source in sorted(template_root.glob(pattern)):
            files[source.relative_to(template_root).as_posix()] = source
    for source_dir, target_dir, pattern in _ENGINE_SOURCES:
        matches = sorted((generation_root / source_dir).glob(pattern))
        if not matches:
            raise ConfigError(f"Missing engine source: {generation_root / source_dir / pattern}")
        for source in matches:
            files[f"{target_dir}/{source.name}"] = source
    return files


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- doctor ------------------------------------------------------------------


def _doctor(config: UserConfig) -> bool:
    checks: List[Tuple[bool, str]] = []

    def check(passed: bool, message: str) -> bool:
        checks.append((bool(passed), message))
        return bool(passed)

    uproject = Path(config.uproject) if config.uproject else None
    project_found = uproject is not None and uproject.is_file()
    if check(project_found, f"Unreal project: {config.uproject or '[project] uproject is unset'}"):
        content_root = uproject.parent / "Content"
        engine_root = _find_engine_root(config, uproject)
        editor = _editor_executable(engine_root) if engine_root else None
        check(editor is not None and editor.is_file(), f"Unreal Editor: {editor or 'set [project] engine_root'}")
        check(*_installed_plugin_state(uproject))
        asset_groups = (("map", config.maps), ("character", config.characters), ("animation", config.animations))
        for label, entries in asset_groups:
            for asset_path in entries:
                exists = _asset_exists(content_root, asset_path, maps_only=label == "map")
                if exists is None:
                    check(True, f"{label} {asset_path} (outside /Game, checked in the editor)")
                else:
                    check(exists, f"{label} {asset_path}")

    for module_name in _HOST_MODULES:
        check(
            _host_python_imports(config.host_python, module_name),
            f"host Python module {module_name} ({config.host_python})",
        )
    check(
        any(_host_python_imports(config.host_python, name) for name in ("cv2", "imageio", "PIL")),
        "host Python 16-bit PNG writer (one of cv2, imageio, PIL)",
    )
    for tool in (config.ffmpeg, config.ffprobe):
        check(shutil.which(tool) is not None or Path(tool).is_file(), f"{tool} executable")
    check(_writable(Path(config.output_dir)), f"output directory: {config.output_dir}")

    for passed, message in checks:
        print(f"[{'ok' if passed else 'FAIL'}] {message}")
    failures = sum(1 for passed, _message in checks if not passed)
    print(f"{len(checks) - failures} passed, {failures} failed")
    return failures == 0


def _find_engine_root(config: UserConfig, uproject: Path) -> Optional[Path]:
    if config.engine_root:
        return Path(config.engine_root)
    association = ""
    try:
        association = str(json.loads(uproject.read_text(encoding="utf-8")).get("EngineAssociation", ""))
    except Exception:
        pass
    program_data = Path(os.environ.get("PROGRAMDATA", "C:/ProgramData"))
    launcher_file = program_data / "Epic/UnrealEngineLauncher/LauncherInstalled.dat"
    try:
        installations = json.loads(launcher_file.read_text(encoding="utf-8")).get("InstallationList", [])
    except Exception:
        installations = []
    engines = {
        str(item.get("AppName", "")): Path(str(item.get("InstallLocation", "")))
        for item in installations
        if str(item.get("AppName", "")).startswith("UE_")
    }
    if f"UE_{association}" in engines:
        return engines[f"UE_{association}"]
    if len(engines) == 1:
        return next(iter(engines.values()))
    return None


def _editor_executable(engine_root: Path) -> Path:
    if sys.platform == "win32":
        return engine_root / "Engine/Binaries/Win64/UnrealEditor.exe"
    if sys.platform == "darwin":
        return engine_root / "Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor"
    return engine_root / "Engine/Binaries/Linux/UnrealEditor"


def _installed_plugin_state(uproject: Path) -> Tuple[bool, str]:
    destination = uproject.parent / "Plugins" / PLUGIN_NAME
    manifest_path = destination / MANIFEST_NAME
    if not manifest_path.is_file():
        return False, f"{PLUGIN_NAME} plugin installed (run `install --project {uproject}`)"
    try:
        current = {relative_path: _sha256(source) for relative_path, source in _plugin_files().items()}
    except ConfigError:
        return True, f"{PLUGIN_NAME} plugin installed"
    installed = json.loads(manifest_path.read_text(encoding="utf-8"))
    if installed != current:
        return False, f"{PLUGIN_NAME} plugin matches this checkout (run `install` again)"
    return True, f"{PLUGIN_NAME} plugin installed and current"


def _asset_exists(content_root: Path, asset_path: str, *, maps_only: bool) -> Optional[bool]:
    if not asset_path.startswith("/Game/"):
        return None
    base = content_root / asset_path[len("/Game/"):]
    if maps_only:
        return base.with_name(base.name + ".umap").is_file()
    return base.is_dir() or base.with_name(base.name + ".uasset").is_file()


def _host_python_imports(host_python: str, module_name: str) -> bool:
    try:
        completed = subprocess.run(
            [host_python, "-c", f"import {module_name}"],
            capture_output=True,
            timeout=120,
        )
    except Exception:
        return False
    return completed.returncode == 0


def _writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / ".stereogen_write_probe"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return True
    except Exception:
        return False


# --- run ---------------------------------------------------------------------


def _run(config: UserConfig, keep_open: bool, timeout_min: float, editor_args: Sequence[str]) -> int:
    if not _doctor(config):
        print("Fix the failed checks above, then run again.", file=sys.stderr)
        return 1
    uproject = Path(config.uproject)
    editor = _editor_executable(_find_engine_root(config, uproject))
    status_path = Path(config.state_dir) / STATUS_FILE_NAME
    status_path.unlink(missing_ok=True)

    environment = dict(os.environ)
    environment["STEREOGEN_CONFIG"] = config.source_path
    environment["STEREOGEN_QUIT_ON_FINISH"] = "0" if keep_open else "1"
    command = [str(editor), str(uproject), "-unattended", "-nosplash", *editor_args]
    print("Launching:", " ".join(command))
    process = subprocess.Popen(command, env=environment)
    try:
        process.wait(timeout=timeout_min * 60.0 if timeout_min > 0 else None)
    except subprocess.TimeoutExpired:
        process.kill()
        print(f"Stopped the editor after {timeout_min:g} minutes.", file=sys.stderr)
        return 3

    if not status_path.is_file():
        log_path = uproject.parent / "Saved" / "Logs" / f"{uproject.stem}.log"
        print(f"The editor exited before the run reported a status. Editor log: {log_path}", file=sys.stderr)
        return 1
    status = json.loads(status_path.read_text(encoding="utf-8"))
    state = status.get("state")
    if state in ("starting", "running"):
        log_path = uproject.parent / "Saved" / "Logs" / f"{uproject.stem}.log"
        print(f"The editor exited while the run was in progress. Editor log: {log_path}", file=sys.stderr)
        return 1
    if state == "failed":
        error_lines = str(status.get("error", "")).strip().splitlines()
        print(f"Run failed: {error_lines[-1] if error_lines else 'see the editor log'}", file=sys.stderr)
        print(f"Full traceback: {status_path}", file=sys.stderr)
        return 1
    print(
        f"Run {state}: rendered {status.get('rendered_scenes', 0)} scene(s), "
        f"{status.get('existing_scenes', 0)} already present, output in {config.output_dir}"
    )
    if status.get("skipped_maps"):
        print("Skipped maps:", ", ".join(status["skipped_maps"]))
    return 0 if state == "completed" else 1
