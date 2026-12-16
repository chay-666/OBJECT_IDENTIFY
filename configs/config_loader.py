"""
Centralized configuration loader.
Loads YAML configs from configs/*.yaml relative to the project root,
merges them into a single cfg namespace, and exposes backward-compatible constants.
"""
import os
import yaml
from types import SimpleNamespace
from pathlib import Path


def get_root() -> str:
    """Return absolute path to the project root directory."""
    return os.environ.get(
        "OBJDET_ROOT",
        str(Path(__file__).resolve().parent.parent),
    )


def _to_ns(obj):
    """Recursively convert dicts to SimpleNamespace; leave lists and scalars as-is."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{str(k): _to_ns(v) for k, v in obj.items()})
    elif isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def _load_yaml(path: str) -> dict:
    """Load a YAML file and return a dict (empty dict if file missing)."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _load_all() -> SimpleNamespace:
    root       = get_root()
    config_dir = os.path.join(root, "configs")
    combined   = {
        name: _load_yaml(os.path.join(config_dir, f"{name}.yaml"))
        for name in ["dataset", "model", "training", "inference"]
    }
    return _to_ns(combined)


cfg = _load_all()


# ---------------------------------------------------------------------------
# Backward-compatible flat constants (imported throughout the project)
# ---------------------------------------------------------------------------

def _attr(obj, *keys, default=None):
    """Safely traverse nested SimpleNamespace by dotted keys."""
    cur = obj
    for k in keys:
        cur = getattr(cur, k, None)
        if cur is None:
            return default
    return cur


MICRO_AREA_THRESHOLD  = _attr(cfg, "dataset", "size_thresholds", "micro",  default=0.000625)
TINY_AREA_THRESHOLD   = _attr(cfg, "dataset", "size_thresholds", "tiny",   default=0.0015)
SMALL_AREA_THRESHOLD  = _attr(cfg, "dataset", "size_thresholds", "small",  default=0.009)
MEDIUM_AREA_THRESHOLD = _attr(cfg, "dataset", "size_thresholds", "medium", default=0.035)
RESULTS_DIR           = str(Path(get_root()) / _attr(cfg, "training", "checkpoint_dir", default="results"))

# Weather constants — SOURCE_WEATHER is a list, DOMAIN_LABEL_MAP is a plain dict
SOURCE_WEATHER = _attr(cfg, "dataset", "weather", "source", default=[])
NUM_SOURCE_DOMAINS = _attr(cfg, "dataset", "weather", "num_source_domains", default=0)

# Convert domain_label_map from SimpleNamespace → plain dict
_raw_dlm = _attr(cfg, "dataset", "weather", "domain_label_map", default=None)
if isinstance(_raw_dlm, SimpleNamespace):
    DOMAIN_LABEL_MAP: dict = vars(_raw_dlm)
elif isinstance(_raw_dlm, dict):
    DOMAIN_LABEL_MAP: dict = _raw_dlm
else:
    DOMAIN_LABEL_MAP: dict = {}


def get_data_dir() -> str:
    """Absolute path to the processed dataset directory."""
    data_dir = _attr(cfg, "dataset", "data_dir", default="data/processed")
    return str(Path(get_root()) / data_dir)


def get_profile(name: str) -> dict:
    """
    Return inference profile as a plain dict.
    Accepts profile name ('fast', 'balanced', 'tiny_object', 'max_recall').
    Returns 'balanced' if name unknown.
    """
    profiles_ns = _attr(cfg, "inference", "profiles", default=SimpleNamespace())
    profile_ns  = getattr(profiles_ns, name, None) or getattr(profiles_ns, "balanced", None)
    if profile_ns is None:
        return {"conf_thresh": 0.30, "iou_thresh": 0.50, "use_tiling": True,
                "image_size": 640, "description": "Default fallback"}
    return vars(profile_ns) if isinstance(profile_ns, SimpleNamespace) else {}
