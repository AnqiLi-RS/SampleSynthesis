"""Configuration, path, table, and validation helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict[str, Any]:
    path = path.resolve()
    with path.open("r", encoding="utf-8") as stream:
        cfg = json.load(stream)
    cfg["_config_path"] = str(path)
    return cfg


def project_path(value: str | Path) -> Path:
    """Resolve every configured path inside this GitHub-ready project."""
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"Absolute paths are forbidden in configs: {path}")
    result = (PROJECT_ROOT / path).resolve()
    if PROJECT_ROOT not in result.parents and result != PROJECT_ROOT:
        raise ValueError(f"Path escapes project root: {value}")
    return result


def require(path: Path, description: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return path


def write_workbook(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)

