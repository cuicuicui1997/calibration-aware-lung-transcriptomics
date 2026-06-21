from __future__ import annotations

import io
import json
import logging
import re
from pathlib import Path

import pandas as pd

from .geo_download import read_text_maybe_gzip


LOG = logging.getLogger(__name__)


def _clean_geo_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    return value


def parse_series_matrix(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    text = read_text_maybe_gzip(path)
    metadata_rows: dict[str, list[str]] = {}
    table_lines: list[str] = []
    in_table = False
    platform_ids: list[str] = []
    for raw in text.splitlines():
        if raw.startswith("!series_matrix_table_begin"):
            in_table = True
            continue
        if raw.startswith("!series_matrix_table_end"):
            in_table = False
            continue
        if in_table:
            table_lines.append(raw)
            continue
        if raw.startswith("!Sample_"):
            key, *values = raw.split("\t")
            key = key.replace("!Sample_", "")
            metadata_rows.setdefault(key, [])
            cleaned = [_clean_geo_value(v) for v in values]
            if key == "characteristics_ch1" and metadata_rows[key]:
                metadata_rows[key] = [f"{old}; {new}" for old, new in zip(metadata_rows[key], cleaned)]
            else:
                metadata_rows[key] = cleaned
        elif raw.startswith("!Series_platform_id"):
            platform_ids.extend(_clean_geo_value(v) for v in raw.split("\t")[1:])
    if not table_lines:
        raise ValueError(f"No expression table found in series matrix: {path}")
    expr = pd.read_csv(io.StringIO("\n".join(table_lines)), sep="\t", dtype=str)
    expr.columns = [_clean_geo_value(c) for c in expr.columns]
    if "ID_REF" not in expr.columns:
        raise ValueError(f"Expression table lacks ID_REF column: {path}")
    expr = expr.set_index("ID_REF")
    expr = expr.apply(pd.to_numeric, errors="coerce")
    sample_ids = list(expr.columns)
    meta = pd.DataFrame({"sample_id": sample_ids})
    for key, values in metadata_rows.items():
        if len(values) == len(sample_ids):
            meta[key] = values
    if "geo_accession" in meta.columns:
        meta["gsm_id"] = meta["geo_accession"]
    else:
        meta["gsm_id"] = meta["sample_id"]
    platform = platform_ids[0] if platform_ids else ""
    if "platform_id" in meta.columns and meta["platform_id"].notna().any():
        platform = str(meta["platform_id"].dropna().iloc[0])
    info = {"platform": platform, "matrix_file": str(path), "sample_count": len(sample_ids), "probe_count": len(expr)}
    return expr, meta, info


def standardize_disease_label(row: pd.Series) -> tuple[str, str, bool]:
    title = str(row.get("title", ""))
    source = str(row.get("source_name_ch1", ""))
    chars = str(row.get("characteristics_ch1", ""))
    text = " ".join([title, source, chars]).lower()
    structured = " ".join([source, chars]).lower()
    if re.search(r"(tissue type|cell type|sample type)\s*:\s*(healthy|normal|non[- ]?tumou?r|non[- ]?cancer)", structured):
        return "normal", "structured metadata indicates healthy/normal tissue", False
    if re.search(r"(tissue type|cell type|sample type)\s*:\s*(tumou?r|cancer|adenocarcinoma|carcinoma)", structured):
        return "tumor", "structured metadata indicates tumor tissue", False
    # Conservative label rules from sample metadata, not filename paths.
    normal_terms = [
        r"\bnormal\b",
        r"\bnon[- ]?tumou?r\b",
        r"\badjacent\b",
        r"\bcontrol\b",
        r"\bnon[- ]?cancer(?:ous)?\b",
        r"\bhealthy\b",
        r"\bparacancerous\b",
    ]
    tumor_terms = [
        r"\btumou?r\b",
        r"\bcancer\b",
        r"\badenocarcinoma\b",
        r"\bnsclc\b",
        r"\bcarcinoma\b",
        r"\blc\b",
    ]
    normal_hit = any(re.search(p, text) for p in normal_terms)
    tumor_hit = any(re.search(p, text) for p in tumor_terms)
    if normal_hit and not tumor_hit:
        return "normal", "normal/control metadata term", False
    if tumor_hit and not normal_hit:
        return "tumor", "tumor/cancer metadata term", False
    if normal_hit and tumor_hit:
        # Paired studies often include phrases like "adjacent normal lung tissue".
        if re.search(r"adjacent\s+normal|normal\s+lung|non[- ]?tumou?r|non[- ]?cancer", text):
            return "normal", "normal term disambiguated from study disease wording", False
        return "uncertain", "conflicting tumor and normal metadata terms", True
    return "uncertain", "no clear tumor/normal metadata term", True


def build_label_audit(meta: pd.DataFrame, dataset_id: str) -> pd.DataFrame:
    rows = []
    for _, row in meta.iterrows():
        label, reason, manual = standardize_disease_label(row)
        include = label in {"tumor", "normal"}
        rows.append(
            {
                "sample_id": row.get("sample_id", row.get("gsm_id", "")),
                "gsm_id": row.get("gsm_id", row.get("geo_accession", "")),
                "title": row.get("title", ""),
                "source_name_ch1": row.get("source_name_ch1", ""),
                "characteristics_ch1": row.get("characteristics_ch1", ""),
                "disease_label_raw": " | ".join(
                    str(row.get(c, "")) for c in ["title", "source_name_ch1", "characteristics_ch1"] if str(row.get(c, ""))
                ),
                "disease_label_standardized": label,
                "include_sample": include,
                "exclusion_reason": "" if include else reason,
                "manual_review_required": manual,
                "dataset_id": dataset_id,
            }
        )
    return pd.DataFrame(rows)


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
