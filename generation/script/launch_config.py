"""Environment settings shared by the Unreal production launchers."""
import os


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, '').strip()
    if not value:
        return int(default)
    try:
        return int(value)
    except ValueError:
        return int(default)


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, '').strip() or str(default)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, '').strip().lower()
    if value in {'1', 'true', 'yes', 'y', 'on'}:
        return True
    if value in {'0', 'false', 'no', 'n', 'off'}:
        return False
    return bool(default)


