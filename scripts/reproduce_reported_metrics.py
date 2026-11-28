"""Re-aggregate the manuscript metrics from packaged per-evaluation tables."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TOL = 5e-12
ABLATION_SHA256 = "4dfc4ff18be888c7a02d852564e929790faa0a31ba5b50a71a1ee376128200ca"


def close(actual: float, expected: float, label: str) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > TOL:
        raise AssertionError(f"{label}: {actual:.15g} != {expected:.15g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-ablation", type=Path,
                        help="authorized copy of the original paired calibration CSV")
    args = parser.parse_args()
    detail = pd.read_csv(ROOT / "results/validation/E0_E2_five_frequency_holdout_detail.csv")
    selected = detail[detail["scenario"] == "E2_weak_S2_prior"]
    metrics = {
        "relative_Z_L2": float(selected["relative_Z_L2"].mean()),
        "relative_Y_L2": float(selected["relative_Y_L2"].mean()),
        "magnitude_MAPE": float(selected["magnitude_MAPE"].mean()),
        "phase_MAE_deg": float(selected["phase_MAE_deg"].mean()),
    }
    expected = {
        "relative_Z_L2": 0.07248932352514488,
        "relative_Y_L2": 0.11221025025086662,
        "magnitude_MAPE": 0.051012205181862974,
        "phase_MAE_deg": 1.4585956612044686,
    }
    for key in expected:
        close(metrics[key], expected[key], key)

    no_para = pd.read_csv(ROOT / "results/no_parasitics/paired_e2_nopara_holdout.csv")
    np_metrics = {
        "relative_Z_L2": float(no_para["relative_Z_L2_NoParasitics_recalibrated"].mean()),
        "magnitude_MAPE": float(no_para["magnitude_MAPE_NoParasitics_recalibrated"].mean()),
        "phase_MAE_deg": float(no_para["phase_MAE_deg_NoParasitics_recalibrated"].mean()),
    }
    close(np_metrics["relative_Z_L2"], 0.30721563956543607, "no-parasitics relative_Z_L2")
    close(np_metrics["magnitude_MAPE"], 0.21694665987847198, "no-parasitics MAPE")
    close(np_metrics["phase_MAE_deg"], 1.4613390296959967, "no-parasitics phase")

    report = {
        "status": "PASS",
        "aggregation": "arithmetic mean over 21 loaded sweeps x 5 frequencies x 2 folds x 3 starts",
        "n_evaluations": len(selected),
        "selected_fixed_parasitics": metrics,
        "no_parasitics_recalibrated": np_metrics,
    }
    if args.calibration_ablation is not None:
        if not args.calibration_ablation.is_file():
            parser.error(f"Missing paired calibration CSV: {args.calibration_ablation}")
        raw = args.calibration_ablation.read_bytes()
        if hashlib.sha256(raw).hexdigest() != ABLATION_SHA256:
            parser.error("Paired calibration CSV SHA-256 differs from the A2 artifact")
        paired = pd.read_csv(io.BytesIO(raw))
        if len(paired) != 630:
            parser.error("Expected 630 paired calibration rows")
        before = float(paired["before_Z"].mean())
        close(float(paired["after_Z"].mean()), expected["relative_Z_L2"],
              "paired recalibrated relative_Z_L2")
        if not math.isclose(before, 0.183279, rel_tol=0, abs_tol=5e-7):
            parser.error(f"Transferred-baseline mean differs from A2: {before}")
        report["transferred_baseline_relative_Z_L2"] = before
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
