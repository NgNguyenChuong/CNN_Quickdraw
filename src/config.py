"""Đọc YAML: base (đường dẫn file khác) + inherit (artifact của stage trước) + overrides.

Thứ tự gộp (sau ghi đè trước): base < inherit < các mục còn lại của file (data, tuning, ...) < overrides.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HP_KEYS = ("n_blocks", "use_bn", "dropout", "hidden", "lr", "batch_size",
           "optimizer", "weight_decay", "epochs", "patience")
ARCH_KEYS = ("n_blocks", "use_bn", "dropout")


def _read(path):
    return yaml.safe_load(open(ROOT / path)) or {}


def load_config(path):
    raw = _read(path)
    cfg = _read(raw["base"]) if "base" in raw else {}
    for p in raw.get("inherit", []):
        if not (ROOT / p).exists():
            raise FileNotFoundError(f"Thiếu {p}: chạy stage trước (ablation -> tune -> final) để tạo file này.")
        cfg.update(_read(p))
    cfg.update({k: v for k, v in raw.items() if k not in ("base", "inherit", "overrides")})
    cfg.update(raw.get("overrides") or {})
    return cfg


def hp_of(cfg):
    return {k: cfg[k] for k in HP_KEYS}


def save_yaml(path, obj):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(obj, open(path, "w"), sort_keys=False)
