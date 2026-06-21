from __future__ import annotations


ECM_TERMS = ("ECM", "COLLAGEN", "EXTRACELLULAR_MATRIX", "CAF", "TGF", "TGFB", "FIBROBLAST")


def wetlab_bridge_supported(pathway_names: list[str]) -> bool:
    upper = [p.upper().replace(" ", "_") for p in pathway_names]
    return any(any(term in name for term in ECM_TERMS) for name in upper)
