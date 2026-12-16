"""Scored runs must match a complete, frozen configuration (configs/main.json)."""
import json
from pathlib import Path

REQUIRED = (
    ("model", "revision"), ("model", "processor_revision"), ("model", "backend"),
    ("model", "quantization"), ("model", "processor_pixel_budget"), ("model", "max_new_tokens"),
    ("clip", "revision"), ("dataset", "manifest_sha256"),
)


def _get(config, path):
    value = config
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def missing_fields(config: dict) -> list[str]:
    """Dotted names of unfrozen fields. `quantization` may be the string "none"."""
    return [".".join(path) for path in REQUIRED if _get(config, path) in (None, "")]


def load_frozen(path, *, settings, manifest_sha256, clip_revision=None):
    """Return the config, or raise if incomplete or inconsistent with this run."""
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = missing_fields(config)
    if missing:
        raise ValueError("preregistration incomplete; unfrozen fields: " + ", ".join(missing))
    checks = {
        "model.revision": (config["model"]["revision"], settings.revision),
        "model.processor_revision": (config["model"]["processor_revision"], settings.processor_revision),
        "model.max_new_tokens": (config["model"]["max_new_tokens"], settings.max_new_tokens),
        "dataset.manifest_sha256": (config["dataset"]["manifest_sha256"], manifest_sha256),
    }
    if clip_revision is not None:
        checks["clip.revision"] = (config["clip"]["revision"], clip_revision)
    wrong = [name for name, (frozen, actual) in checks.items() if frozen != actual]
    if wrong:
        raise ValueError("run differs from preregistration: " + ", ".join(wrong))
    if config.get("status") != "frozen":
        raise ValueError('set "status": "frozen" in the config before a scored run')
    return config
