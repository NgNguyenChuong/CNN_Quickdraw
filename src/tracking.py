"""Thiết lập MLflow dùng chung cho train.py / register_model.py / promote_model.py."""
import os
import platform
import subprocess
import sys

import mlflow
import torch

from src.config import ROOT, load_config
from src.utils import get_git_commit


def setup(cfg=None):
    """chdir về quick-draw/ để đường dẫn tương đối (sqlite:///mlflow.db, mlruns/) luôn trỏ đúng chỗ."""
    os.chdir(ROOT)
    m = (cfg or load_config("configs/base.yaml"))["mlflow"]
    mlflow.set_tracking_uri(m["tracking_uri"])
    mlflow.set_experiment(m["experiment"])
    return m


def log_environment(device):
    """Gắn vào run đang mở: git commit (+ cây code có sửa dở không), GPU/phiên bản, và pip freeze."""
    try:
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        dirty = "unknown"
    tags = {"git_commit": get_git_commit(), "git_dirty": str(dirty), "device": str(device),
            "python": platform.python_version(), "os": platform.platform(), "torch": torch.__version__}
    if str(device).startswith("cuda"):
        p = torch.cuda.get_device_properties(device)
        tags.update(gpu_name=p.name, gpu_memory_gb=f"{p.total_memory / 2**30:.0f}", cuda=torch.version.cuda)
    mlflow.set_tags(tags)
    mlflow.log_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), "pip_freeze.txt")
