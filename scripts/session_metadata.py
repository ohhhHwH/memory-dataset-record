"""Shared metadata for raw and extracted patrol sessions."""

from pathlib import Path

GO2_PLATFORM = "Unitree GO2"
MOTION_MIN_DISTANCE_M = 0.04


def load_session_metadata(directory: str | Path) -> dict:
    path = Path(directory) / "meta.yaml"
    try:
        import yaml
    except ImportError:
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def session_topic(metadata: dict, role: str, default: str | None = None) -> str | None:
    topics = metadata.get("topics")
    value = topics.get(role, default) if isinstance(topics, dict) else default
    return value if isinstance(value, str) and value else None


def capture_contains(metadata: dict, receive_ns: int) -> bool:
    start = metadata.get("capture_start_ns")
    end = metadata.get("capture_end_ns")
    return start is None or end is None or start <= receive_ns < end


def stamp_ns(stamp) -> int | None:
    return (stamp.sec * 1_000_000_000 + stamp.nanosec) or None
