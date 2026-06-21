from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_expression_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.Series(payload).to_json(path, indent=2)
