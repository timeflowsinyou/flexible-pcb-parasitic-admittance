"""Compare completed A4 outputs with archived references after fitting."""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from reproduce_validation import METRICS, ROOT, TOLERANCES

KEYS = ["restart_fraction", "frequency_hz", "source_file", "fold"]


def read_checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256: {path}")
    return pd.read_csv(io.BytesIO(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transferred-reference", type=Path)
    parser.add_argument("--unloaded-reference", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    actual = pd.read_csv(out / "A4_validation_results.csv")
    paired = pd.read_csv(ROOT / "results/no_parasitics/paired_e2_nopara_holdout.csv")
    refs = {}
    for config, tag in (("recalibrated", "E2_fixed_parasitics"),
                        ("no_parasitics", "NoParasitics_recalibrated")):
        refs[config] = paired.rename(columns={f"{name}_{tag}": name for name in METRICS})
    if args.transferred_reference:
        transferred = read_checked(args.transferred_reference,
            "4dfc4ff18be888c7a02d852564e929790faa0a31ba5b50a71a1ee376128200ca")
        refs["transferred"] = transferred.rename(columns=dict(zip(METRICS_INPUT, METRICS)))

    comparisons = []

    def compare(config, level, group, metric, new, old, tolerance):
        delta = abs(new - old)
        comparisons.append(dict(configuration=config, level=level, group=group, metric=metric,
                                archived=old, reproduced=new, absolute_difference=delta,
                                relative_difference=delta / abs(old) if old else np.nan,
                                absolute_tolerance=tolerance,
                                status="PASS" if delta <= tolerance else "FAIL"))

    for config, new in actual.groupby("configuration"):
        new = new.copy()
        new["frequency_hz"] = new["frequency_hz"].round(6)
        if config not in refs:
            for metric, reference in zip(("relative_Z_L2", "magnitude_MAPE", "phase_MAE_deg"),
                                         (0.1833, 0.1579, 4.42)):
                compare(config, "manuscript aggregate", "all", metric,
                        new[metric].mean(), reference, TOLERANCES[metric])
            continue
        old = refs[config][KEYS + list(METRICS)].copy()
        old["frequency_hz"] = old["frequency_hz"].round(6)
        matched = new.merge(old, on=KEYS, how="outer", validate="one_to_one",
                            indicator=True, suffixes=("_new", "_old"))
        if len(matched) != 630 or not matched["_merge"].eq("both").all():
            raise ValueError(f"Incomplete archived comparison keys for {config}")
        dimensions = ("frequency_hz", "condition", "active_sensors", "source_file",
                      "fold", "restart_fraction")
        groups = [("aggregate", "all", matched)]
        for dim in dimensions:
            groups.extend((dim, str(key), group) for key, group in matched.groupby(dim))
        groups.extend(("evaluation", "|".join(str(row[k]) for k in KEYS), matched.loc[[i]])
                      for i, row in matched.iterrows())
        for level, key, group in groups:
            for metric, tolerance in TOLERANCES.items():
                compare(config, level, key, metric, group[f"{metric}_new"].mean(),
                        group[f"{metric}_old"].mean(), tolerance)

    unloaded = pd.read_csv(out / "supporting/unloaded_calibration.csv")
    old_unloaded = {"recalibrated": 0.0589, "no_parasitics": 0.2330}
    if args.unloaded_reference:
        reference = read_checked(args.unloaded_reference,
            "42159a4576ebb6c4d849945bebf1bec3f43bd397f08656e259cb7f767b868952")
        refs_by_method = reference.groupby("method")["baseline_relative_Y_residual"].mean()
        old_unloaded = dict(zip(("recalibrated", "no_parasitics"),
                               refs_by_method[["E2_fixed_parasitics", "NoParasitics_recalibrated"]]))
    for config, group in unloaded.groupby("configuration"):
        compare(config, "unloaded aggregate", "all", "relative_Y_residual",
                group["relative_Y_residual"].mean(), old_unloaded[config], 5e-5)

    detailed = pd.DataFrame(comparisons)
    detailed.to_csv(out / "A4_metric_comparison.csv", index=False)
    for dimensions, name in ((["configuration", "frequency_hz"], "frequency_metrics"),
                             (["configuration", "source_file", "condition"], "sweep_metrics"),
                             (["configuration", "condition"], "condition_metrics")):
        actual.groupby(dimensions)[list(METRICS)].mean().to_csv(out / f"supporting/{name}.csv")
    print(detailed.groupby(["configuration", "status"]).size().to_string())
    if detailed["status"].ne("PASS").any():
        raise SystemExit(1)


METRICS_INPUT = ("before_Z", "before_Y", "before_magnitude_MAPE", "before_phase_MAE_deg")


if __name__ == "__main__":
    main()
