from __future__ import annotations


def require_calibration_tools():
    try:
        from sklearn.calibration import CalibratedClassifierCV
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scikit-learn calibration tools are required for Phase 1.") from exc
    return CalibratedClassifierCV
