from __future__ import annotations

from pathlib import Path

from stablepath.gmt import pathway_coverage


def test_pathway_coverage_applies_default_rule(tmp_path: Path):
    gmt = tmp_path / "h.all.v2026.1.Hs.symbols.gmt"
    gmt.write_text("HALLMARK_TOY\tdesc\t" + "\t".join(f"G{i}" for i in range(20)) + "\n", encoding="utf-8")
    genes = {"D1": {f"G{i}" for i in range(10)}}
    out = pathway_coverage([gmt], genes, min_genes=10, min_coverage=0.30)
    assert bool(out.loc[0, "usable_pathway"]) is True
    assert out.loc[0, "pathway_size_after_gene_intersection"] == 10
