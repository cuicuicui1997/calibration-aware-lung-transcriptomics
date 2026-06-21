from __future__ import annotations

import pandas as pd

from stablepath.geo_parse import build_label_audit


def test_label_audit_standardizes_clear_tumor_and_normal_metadata():
    meta = pd.DataFrame(
        {
            "sample_id": ["GSM1", "GSM2", "GSM3"],
            "gsm_id": ["GSM1", "GSM2", "GSM3"],
            "title": ["lung adenocarcinoma", "adjacent normal lung", "sample x"],
            "source_name_ch1": ["tumor tissue", "normal lung tissue", "unclear tissue"],
            "characteristics_ch1": ["", "", ""],
        }
    )
    audit = build_label_audit(meta, "GSETOY")
    assert audit.loc[0, "disease_label_standardized"] == "tumor"
    assert audit.loc[1, "disease_label_standardized"] == "normal"
    assert audit.loc[2, "disease_label_standardized"] == "uncertain"
    assert audit.loc[2, "include_sample"] == False


def test_structured_healthy_metadata_overrides_study_title_disease_word():
    meta = pd.DataFrame(
        {
            "sample_id": ["GSM1"],
            "gsm_id": ["GSM1"],
            "title": ["NSCLC EMC 2333N"],
            "source_name_ch1": ["frozen tissue"],
            "characteristics_ch1": ["tissue type: healthy; cell type: healthy"],
        }
    )
    audit = build_label_audit(meta, "GSE19188")
    assert audit.loc[0, "disease_label_standardized"] == "normal"
    assert audit.loc[0, "manual_review_required"] == False
