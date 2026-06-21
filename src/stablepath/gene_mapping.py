from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .geo_download import read_text_maybe_gzip


SYMBOL_COLUMNS = [
    "Gene Symbol",
    "Gene symbol",
    "GENE_SYMBOL",
    "gene_assignment",
    "Gene Assignment",
    "Symbol",
]


def _first_symbol(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text in {"---", "nan", "NA", "N/A"}:
        return None
    if "///" in text:
        text = text.split("///")[0]
    if "//" in text:
        parts = [p.strip() for p in text.split("//")]
        candidates = [p for p in parts if re.fullmatch(r"[A-Za-z0-9_.-]+", p)]
        if candidates:
            text = candidates[-1]
    for sep in [";", ",", " ", "\t"]:
        if sep in text:
            text = text.split(sep)[0]
    text = text.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", text):
        return None
    return text.upper()


def parse_platform_annotation(path: str | Path) -> pd.DataFrame:
    text = read_text_maybe_gzip(path)
    table_lines = []
    in_table = False
    for raw in text.splitlines():
        if raw.startswith("!platform_table_begin"):
            in_table = True
            continue
        if raw.startswith("!platform_table_end"):
            in_table = False
            continue
        if in_table:
            table_lines.append(raw)
    if not table_lines:
        # Annotation files often omit SOFT markers and are already tabular after comments.
        table_lines = [line for line in text.splitlines() if line and not line.startswith(("#", "!", "^"))]
    table = pd.read_csv(io.StringIO("\n".join(table_lines)), sep="\t", dtype=str, low_memory=False)
    if "ID" not in table.columns:
        raise ValueError(f"Platform annotation lacks ID column: {path}")
    symbol_col = next((c for c in SYMBOL_COLUMNS if c in table.columns), None)
    if symbol_col is None:
        symbol_col = next((c for c in table.columns if "symbol" in c.lower()), None)
    if symbol_col is None:
        raise ValueError(f"Platform annotation lacks a recognizable gene-symbol column: {path}")
    mapping = table[["ID", symbol_col]].copy()
    mapping.columns = ["probe_id", "gene_symbol_raw"]
    mapping["gene_symbol"] = mapping["gene_symbol_raw"].map(_first_symbol)
    return mapping.dropna(subset=["gene_symbol"]).drop_duplicates(subset=["probe_id", "gene_symbol"])


def aggregate_probes_to_genes(expr: pd.DataFrame, mapping: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    joined = mapping[mapping["probe_id"].isin(expr.index)].copy()
    if joined.empty:
        raise ValueError("No expression probes matched platform gene-symbol mapping.")
    values = expr.loc[joined["probe_id"]].copy()
    values["gene_symbol"] = joined.set_index("probe_id").loc[values.index, "gene_symbol"].to_numpy()
    gene_expr = values.groupby("gene_symbol").median(numeric_only=True)
    summary = (
        joined.groupby("gene_symbol")
        .agg(probes_collapsed=("probe_id", "nunique"), example_probe=("probe_id", "first"))
        .reset_index()
        .sort_values(["probes_collapsed", "gene_symbol"], ascending=[False, True])
    )
    return gene_expr, summary
