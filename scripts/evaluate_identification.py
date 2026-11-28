"""Compare completed A6 exports and optionally evaluate them using frozen A4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FRACTIONS = (0.05, 0.30, 0.70)
BENCHMARKS = {
    ("transferred", "relative_Z_L2"): 0.183279,
    ("recalibrated", "relative_Z_L2"): 0.072489,
    ("recalibrated", "magnitude_MAPE"): 0.051012,
    ("recalibrated", "phase_MAE_deg"): 1.4586,
    ("recalibrated", "relative_Y_residual"): 0.058944,
    ("no_parasitics", "relative_Z_L2"): 0.307216,
}
RTOL = 1e-6


def compare_parameters(exports, output, history_root):
    rows = []

    def compare(fraction, kind, index, old, new, floor):
        difference = abs(new - old)
        tolerance = floor + RTOL * abs(old)
        rows.append(dict(trajectory=fraction, parameter_type=kind, sensor_or_pair_index=index,
                         archived=old, reproduced=new, absolute_difference=difference,
                         absolute_tolerance=tolerance,
                         status="PASS" if np.isfinite(new) and difference <= tolerance else "FAIL"))

    for fraction in FRACTIONS:
        tag = f"init_{round(100 * fraction):02d}pct"
        old = ROOT / "parameters/selected_weak_s2_prior" / tag
        new = exports / tag
        for filename, key, columns in (
            ("parasitic_parameters.csv", "pair_index", ("Gp_S", "Cp_F")),
            ("baseline_sensor_parameters.csv", "sensor", ("G_S", "B_S")),
        ):
            a, b = (pd.read_csv(path / filename) for path in (old, new))
            if len(a) != len(b) or not a[key].equals(b[key]):
                raise ValueError(f"Unexpected parameter keys for {tag}: {filename}")
            for column in columns:
                if not np.isfinite(b[column]).all() or not (b[column] > 0).all():
                    raise ValueError(f"Nonphysical or nonfinite {column} in {tag}")
                for index, reference, actual in zip(a[key], a[column], b[column], strict=True):
                    compare(fraction, column, index, reference, actual,
                            1e-22 if column == "Cp_F" else 1e-16)
        a, b = (json.loads((path / "fit_summary.json").read_text(encoding="utf-8"))
                for path in (old, new))
        for metric in ("unregularized_RMS_Y", "unregularized_squared_Y_loss",
                       "S2_prior_log_squared", "mean_sample_relative_Z_L2"):
            compare(fraction, metric, "final", a[metric], b[metric], 1e-10)
        compare(fraction, "regularized_squared_Y_loss", "final",
                a["unregularized_squared_Y_loss"] + a["lambda"] * a["S2_prior_log_squared"],
                b["unregularized_squared_Y_loss"] + b["lambda"] * b["S2_prior_log_squared"], 1e-10)
        if history_root:
            name = "optimization_history.csv"
            hist = pd.read_csv(history_root / tag / name)
            generated = pd.read_csv(new / name)
            if not hist["epoch"].equals(generated["epoch"]):
                raise ValueError(f"History epoch mismatch for {tag}")
            for metric in ("total_loss", "unregularized_normalized_squared_Y_loss",
                           "S2_prior_log_squared", "S2_Z_abs_ohm"):
                for epoch, ref, value in zip(hist.epoch, hist[metric], generated[metric], strict=True):
                    compare(fraction, metric, int(epoch), ref, value, 1e-10)
    result = pd.DataFrame(rows)
    result.to_csv(output / "A6_parameter_comparison.csv", index=False)
    print(result.groupby("status").size().to_string(), flush=True)


def validation(exports, output, reference, existing):
    a4 = runpy.run_path(str(HERE / "reproduce_validation.py"))
    if not existing:
        api = runpy.run_path(str(HERE / "preflight_validation.py"))
        kernels = api["load_kernels"]()
        a4["verify_topology"](kernels.model)
        data, parameters, _ = api["load_inputs"](
            kernels, ROOT / "data/validation/V1_measurements.npz", exports)
        existing = output / "downstream"
        (existing / "supporting").mkdir(parents=True)
        torch.set_num_threads(1)
        now = time.perf_counter()
        a4["evaluate"](kernels, data, parameters, api["FREQUENCIES"], existing)
        (existing / "runtime_seconds.txt").write_text(str(time.perf_counter() - now), encoding="utf-8")
    actual = pd.read_csv(existing / "A4_validation_results.csv")
    calibration = pd.read_csv(existing / "supporting/unloaded_calibration.csv")
    rows = []

    def compare(config, group, identity, metric, archived, reproduced):
        difference = abs(archived - reproduced)
        tolerance = a4["TOLERANCES"].get(metric, 5e-5)
        rows.append(dict(configuration=config, grouping=group, group=identity, metric=metric,
                         archived=archived, reproduced=reproduced, absolute_difference=difference,
                         absolute_tolerance=tolerance,
                         status="PASS" if difference <= tolerance else "FAIL"))

    for (config, metric), old in BENCHMARKS.items():
        frame = calibration if metric == "relative_Y_residual" else actual
        compare(config, "manuscript aggregate", "all", metric, old,
                frame.loc[frame.configuration.eq(config), metric].mean())
    if reference:
        original = pd.read_csv(reference / "A4_validation_results.csv")
        keys = ["configuration", "restart_fraction", "frequency_hz", "source_file", "fold"]
        pairs = original.merge(actual, on=keys, how="outer", validate="one_to_one",
                               suffixes=("_old", "_new"), indicator=True)
        if len(pairs) != 1890 or not pairs["_merge"].eq("both").all():
            raise ValueError("Expected 1,890 complete one-to-one downstream matches")
        for dims in (["configuration"], ["configuration", "frequency_hz"],
                     ["configuration", "condition_old"], ["configuration", "source_file"]):
            for key, group in pairs.groupby(dims):
                for metric in a4["METRICS"]:
                    compare(key[0], dims[-1], key[-1], metric, group[f"{metric}_old"].mean(),
                            group[f"{metric}_new"].mean())
    result = pd.DataFrame(rows)
    result.to_csv(output / "A6_validation_comparison.csv", index=False)
    print(result.groupby("status").size().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archived-history", type=Path)
    parser.add_argument("--a4-reference", type=Path)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output == ROOT or ROOT in output.parents:
        parser.error("Use a new output directory outside the repository")
    output.mkdir(parents=True)
    compare_parameters(args.exports, output, args.archived_history)
    if args.validate:
        validation(args.exports, output, args.a4_reference, None)


if __name__ == "__main__":
    main()
