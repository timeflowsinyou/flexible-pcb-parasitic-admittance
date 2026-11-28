"""Recompute the three archived experimental validation configurations on CPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import runpy
import time

import numpy as np
import pandas as pd
import scipy
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIGS = ("transferred", "recalibrated", "no_parasitics")
METRICS = ("relative_Z_L2", "relative_Y_L2", "magnitude_MAPE", "phase_MAE_deg")
# Absolute allowances in fractional error or degrees. Set before running:
# allow solver/library drift below the manuscript reporting granularity.
TOLERANCES = dict(zip(METRICS, (5e-5, 5e-5, 5e-5, 0.005)))


def verify_topology(model):
    edges = pd.read_csv(ROOT / "data/metadata/physical_edges.csv")
    pairs = pd.read_csv(ROOT / "data/metadata/terminal_pairs.csv")
    if ([tuple(row) for row in edges[["node_u", "node_v"]].to_numpy()]
            != list(model.PHYSICAL_EDGES)
            or pairs["identification_pair"].tolist() != [f"{u}-{v}" for u, v in model.PAIRS]):
        raise ValueError("Packaged topology metadata differs from archived forward model")


def evaluate(kernels, data, parameters, frequencies, output):
    fit_module, forward, model = kernels.fit, kernels.forward, kernels.model
    A, C = model.incidence_matrices("cpu")
    observed = data["Z_measured"]
    masks = data["known_pressed_mask"]
    unloaded = int(np.flatnonzero(~masks.any(axis=1))[0])
    loaded = np.flatnonzero(masks.any(axis=1))
    pairs = np.arange(91)
    rows, diagnostics, figure_rows = [], [], []
    for fraction, (base100, yp100) in parameters.items():
        for target in frequencies:
            fi = int(np.argmin(abs(data["frequencies_hz"] - target)))
            frequency = float(data["frequencies_hz"][fi])
            prior = fit_module.ref_baseline_at_frequency(base100, frequency)
            parasitics = fit_module.frozen_yp_at_frequency(yp100, frequency)
            for configuration in CONFIGS:
                yp = np.zeros_like(parasitics) if configuration == "no_parasitics" else parasitics
                yp.setflags(write=False)
                baseline = prior
                key = dict(configuration=configuration, restart_fraction=fraction,
                           frequency_hz=frequency)
                if configuration != "transferred":
                    baseline, diag = fit_module.calibrate_baseline(
                        forward, model, A, C, 1 / observed[unloaded, fi], prior, yp)
                    diagnostics.append({**key, **diag})
                    if not diag["success"]:
                        raise RuntimeError(f"Unloaded calibration failed: {key}, {diag}")
                if configuration == "recalibrated" and np.isclose(frequency, 100_000):
                    add_curve(figure_rows, data, key, unloaded, None, observed[unloaded, fi],
                              forward, model, A, C, baseline, yp)
                for ix in loaded:
                    active = np.flatnonzero(masks[ix])
                    z = observed[ix, fi]
                    for fold in (0, 1):
                        training = pairs[pairs % 2 == fold]
                        held_out = pairs[pairs % 2 != fold]
                        case = {**key, "source_file": str(data["filenames"][ix]),
                                "condition": str(data["condition_labels"][ix]), "fold": fold}
                        fitted, diag = fit_module.fit_pressed(
                            forward, model, A, C, z, baseline, yp, active, training)
                        if fitted is None or not diag["fit_success"]:
                            raise RuntimeError(f"Loaded fit failed: {case}, {diag}")
                        inactive = ~masks[ix].astype(bool)
                        if not np.array_equal(fitted[inactive], baseline[inactive]):
                            raise RuntimeError(f"Inactive branches changed: {case}")
                        prediction = forward.predict_z(model, A, C, fitted, yp)
                        metrics = kernels.metrics.metrics(z[held_out], prediction[held_out])
                        if not all(np.isfinite(metrics[name]) for name in METRICS):
                            raise RuntimeError(f"Invalid held-out metrics: {case}")
                        rows.append({**case, "active_sensors": " ".join(f"S{i+1}" for i in active),
                                     "n_train": len(training), "n_holdout": len(held_out),
                                     **diag, **metrics})
                        if (configuration == "recalibrated" and np.isclose(frequency, 100_000)
                                and fraction == 0.30 and fold == 0
                                and tuple(active) in ((5,), (1, 15))):
                            add_curve(figure_rows, data, key, ix, fold, z,
                                      forward, model, A, C, fitted, yp)
            print(f"Completed {fraction:.2f}, {frequency:.6f} Hz", flush=True)
    result = pd.DataFrame(rows)
    keys = ["configuration", "restart_fraction", "frequency_hz", "source_file", "fold"]
    if result.duplicated(keys).any() or result.groupby("configuration").size().to_dict() != {
        name: 630 for name in CONFIGS
    }:
        raise RuntimeError("Expected 630 unique successful evaluations per configuration")
    result.to_csv(output / "A4_validation_results.csv", index=False)
    supporting = output / "supporting"
    pd.DataFrame(diagnostics).to_csv(supporting / "unloaded_calibration.csv", index=False)
    pd.DataFrame(figure_rows).to_csv(supporting / "a5_complex_curves.csv", index=False)


def add_curve(rows, data, key, ix, fold, measured, forward, model, A, C, branches, yp):
    intrinsic_y = forward.intrinsic_y(model, A, C, branches)
    for k, pair in enumerate(data["pair_ids"]):
        rows.append({**key, "source_file": str(data["filenames"][ix]),
                     "condition": str(data["condition_labels"][ix]), "fold": fold,
                     "pair_index_1based": k + 1, "pair": str(pair),
                     "held_out": None if fold is None else k % 2 != fold,
                     "measured": measured[k], "compensated": 1 / (1 / measured[k] - yp[k]),
                     "intrinsic": 1 / intrinsic_y[k], "complete": 1 / (intrinsic_y[k] + yp[k])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path,
                        help="new output directory outside the repository")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents or output.exists():
        parser.error("Choose a new output directory outside the repository")
    torch.set_num_threads(1)
    start = time.perf_counter()
    api = runpy.run_path(str(HERE / "preflight_validation.py"))
    kernels = api["load_kernels"]()
    verify_topology(kernels.model)
    data, parameters, hashes = api["load_inputs"](
        kernels, ROOT / "data/validation/V1_measurements.npz",
        ROOT / "parameters/selected_weak_s2_prior")
    (output / "supporting").mkdir(parents=True)
    metadata = dict(python=platform.python_version(), platform=platform.platform(),
                    numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                    torch=torch.__version__, device="CPU", torch_threads=1,
                    random_settings="Deterministic archived least-squares starts; no RNG invoked",
                    parameter_sha256={str(Path(p).relative_to(ROOT)): h for p, h in hashes.items()},
                    comparison_absolute_tolerances=TOLERANCES)
    try:
        evaluate(kernels, data, parameters, api["FREQUENCIES"], output)
    except Exception as exc:
        metadata.update(status="FAIL", error=str(exc))
        raise
    else:
        metadata.update(status="PASS", evaluations_per_configuration=630,
                        missing_evaluations=0, failed_cases=0)
    finally:
        metadata["elapsed_seconds"] = time.perf_counter() - start
        (output / "supporting/run.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
