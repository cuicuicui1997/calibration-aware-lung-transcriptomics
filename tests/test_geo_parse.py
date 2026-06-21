from __future__ import annotations

from pathlib import Path

from stablepath.geo_parse import parse_series_matrix


def test_parse_series_matrix_toy_file(tmp_path: Path):
    matrix = tmp_path / "toy_series_matrix.txt"
    matrix.write_text(
        "\n".join(
            [
                '!Series_platform_id\t"GPL570"',
                '!Sample_title\t"Tumor sample"\t"Adjacent normal sample"',
                '!Sample_geo_accession\t"GSM1"\t"GSM2"',
                '!Sample_source_name_ch1\t"tumor tissue"\t"normal lung tissue"',
                "!series_matrix_table_begin",
                '"ID_REF"\t"GSM1"\t"GSM2"',
                '"100_at"\t1.0\t2.0',
                "!series_matrix_table_end",
            ]
        ),
        encoding="utf-8",
    )
    expr, meta, info = parse_series_matrix(matrix)
    assert expr.shape == (1, 2)
    assert info["platform"] == "GPL570"
    assert meta.loc[0, "gsm_id"] == "GSM1"
