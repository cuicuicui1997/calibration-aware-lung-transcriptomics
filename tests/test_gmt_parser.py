from __future__ import annotations

from pathlib import Path

from stablepath.gmt import detect_gmt_files, pathway_coverage


def test_gmt_detection_and_coverage(tmp_path: Path):
    gmt = tmp_path / "h.all.v2024.1.Hs.symbols.gmt"
    genes = [f"G{i}" for i in range(20)]
    gmt.write_text("PWAY\tdesc\t" + "\t".join(genes) + "\n", encoding="utf-8")
    files = detect_gmt_files(tmp_path)
    assert files == [gmt]
    cov = pathway_coverage(files, {"D1": set(genes[:12])})
    assert cov.loc[0, "usable_pathway"] == True
