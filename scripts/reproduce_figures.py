"""Generate manuscript Figures 2–6 from a completed A4 run."""
import argparse
import os
from pathlib import Path
import runpy

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "src/scientific"
METRICS = ["relative_Z_L2", "relative_Y_L2", "magnitude_MAPE", "phase_MAE_deg"]


def corrected_frequency(rows, output):
    """Recover six predictions that A4 did not save and apply the archived score mask."""
    api = runpy.run_path(str(HERE / "preflight_validation.py"))
    kernels = api["load_kernels"]()
    data, parameters, _ = api["load_inputs"](
        kernels, ROOT / "data/validation/V1_measurements.npz",
        ROOT / "parameters/selected_weak_s2_prior")
    model, fit, forward = kernels.model, kernels.fit, kernels.forward
    A, C = model.incidence_matrices("cpu")
    fi = int(np.argmin(abs(data["frequencies_hz"] - 46415.8883361278)))
    frequency = data["frequencies_hz"][fi]
    ix, = np.flatnonzero(data["condition_labels"] == "sensor1")
    unloaded, = np.flatnonzero(~data["known_pressed_mask"].any(axis=1))
    pairs = np.arange(91)
    train, test = pairs[1::2], pairs[::2]
    assert tuple(model.PAIRS[0]) == (1, 2)
    z = data["Z_measured"][ix, fi]
    active = np.flatnonzero(data["known_pressed_mask"][ix])
    corrected = rows[rows.configuration.isin(["transferred", "recalibrated"])].copy()
    assert len(corrected) == 1260
    recovery = []
    for fraction, (base100, yp100) in parameters.items():
        prior = fit.ref_baseline_at_frequency(base100, frequency)
        yp = fit.frozen_yp_at_frequency(yp100, frequency)
        for method in ("transferred", "recalibrated"):
            base = prior
            if method == "recalibrated":
                base, diag = fit.calibrate_baseline(
                    forward, model, A, C, 1 / data["Z_measured"][unloaded, fi], prior, yp)
                if not diag["success"]:
                    raise RuntimeError("Figure 3 recovery unloaded calibration failed")
            branches, diag = fit.fit_pressed(forward, model, A, C, z, base, yp, active, train)
            if not diag["fit_success"]:
                raise RuntimeError("Figure 3 recovery loaded fit failed")
            prediction = forward.predict_z(model, A, C, branches, yp)
            match = corrected.configuration.eq(method) & corrected.restart_fraction.eq(fraction)
            match &= corrected.source_file.eq(str(data["filenames"][ix])) & corrected.fold.eq(1)
            match &= np.isclose(corrected.frequency_hz, frequency)
            if match.sum() != 1:
                raise ValueError("Missing or ambiguous full-fold A4 row")
            score = kernels.metrics.metrics
            full = score(z[test], prediction[test])
            np.testing.assert_allclose(corrected.loc[match, METRICS].to_numpy()[0],
                                       [full[k] for k in METRICS], atol=1e-8, rtol=1e-7)
            masked = score(z[test[1:]], prediction[test[1:]])
            corrected.loc[match, METRICS] = [masked[k] for k in METRICS]
            recovery.append(dict(configuration=method, restart_fraction=fraction,
                                 frequency_hz=frequency, source_file=str(data["filenames"][ix]),
                                 fold=1, excluded_pair="1-2",
                                 **{f"full_{k}": full[k] for k in METRICS},
                                 **{f"corrected_{k}": masked[k] for k in METRICS}))
    pd.DataFrame(recovery).to_csv(output / "Fig3_recovered_rows.csv", index=False)
    summary = corrected.groupby(["frequency_hz", "configuration"])[METRICS].mean().unstack()
    summary.columns = [f"{'before' if method == 'transferred' else 'after'}_{k}"
                       for k, method in summary.columns]
    return summary.reset_index()


def plot_frequency(frame, save, output):
    fig, ax = plt.subplots(figsize=(6.9, 4.0))
    x = np.arange(5)
    ax.plot(x, 100 * frame.before_relative_Z_L2, "-o", color="#2878B5",
            label="Original unloaded baseline")
    ax.plot(x, 100 * frame.after_relative_Z_L2, "-s", color="#EF8123",
            label="Recalibrated unloaded baseline")
    ax.set_xticks(x, ["46.4", "100", "215.4", "464.2", "1000"])
    ax.set_xlabel("Frequency / kHz")
    ax.set_ylabel(r"Relative $L_2$ error of $Z$ / %")
    ax.set_ylim(0, 30)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, output, "Fig3_frequency_validation")


def curve_rows(curves, condition, fraction=0.30):
    result = curves[curves.condition.eq(condition) & curves.restart_fraction.eq(fraction)]
    result = result.sort_values("pair_index_1based").copy()
    if (len(result) != 91 or result.pair_index_1based.tolist() != list(range(1, 92))
            or not np.allclose(result.frequency_hz, 100_000)):
        raise ValueError(f"Expected 91 ordered 100 kHz pairs for {condition}")
    canonical = pd.read_csv(ROOT / "data/metadata/terminal_pairs.csv").validation_pair
    if result.pair.tolist() != canonical.tolist():
        raise ValueError(f"Unexpected terminal-pair order for {condition}")
    return result


def plot_loaded(curve, condition, builder, output):
    frame = curve[["pair_index_1based", "pair"]].copy()
    frame["is_holdout_pair"] = curve.held_out.eq(True)
    if not curve.fold.eq(0).all() or not np.array_equal(
            frame.is_holdout_pair, np.arange(91) % 2 == 1):
        raise ValueError(f"Unexpected fold or held-out mask for {condition}")
    for key, legacy in (("measured", "measured"), ("compensated", "compensated"),
                        ("intrinsic", "intrinsic_forward"), ("complete", "full_model_measured")):
        z = curve[key].map(complex).to_numpy()
        frame[f"Z_{legacy}_real_ohm"] = z.real
        frame[f"Z_{legacy}_imag_ohm"] = z.imag
        frame[f"abs_Z_{legacy}_ohm"] = abs(z)
        frame[f"phase_Z_{legacy}_deg"] = np.angle(z, deg=True)
    stem = f"Fig_loaded_recovery_{condition}_100000Hz_init30pct_fold0"
    frame.to_csv(output / f"{stem}_91pair_data.csv", index=False)
    # Reuse the archived figure layout and export the same figure as SVG.
    from matplotlib.figure import Figure
    from unittest.mock import patch
    savefig = Figure.savefig

    def save_svg(fig, path, **kwargs):
        savefig(fig, path, **kwargs)
        if Path(path).suffix == ".pdf":
            savefig(fig, Path(path).with_suffix(".svg"), **kwargs)

    with plt.rc_context(), patch.object(Figure, "savefig", save_svg):
        builder(dict(dataframe=frame, condition=condition, frequency_hz=100_000,
                     restart_fraction=0.30, fold=0), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="completed A4 directory")
    parser.add_argument("--output", type=Path, required=True, help="new directory outside checkout")
    parser.add_argument("--figures", nargs="+", type=int, choices=range(2, 7),
                        default=list(range(2, 7)))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output == ROOT or ROOT in output.parents:
        parser.error("Choose a new output directory outside the repository")
    source = args.input.resolve()
    output.mkdir(parents=True)
    archive = runpy.run_path(str(ARCHIVE / "rebuild_Fig2_Fig3_Fig4_E2_windows_fixed_download.py"))
    curves = pd.read_csv(source / "supporting/a5_complex_curves.csv")
    if len(curves) != 455:
        raise ValueError("Expected the complete 455-row A4 curve table")
    archive["figure_style"]()
    if 2 in args.figures:
        curve = curve_rows(curves, "noloads")
        frame = curve[["restart_fraction", "pair_index_1based", "pair"]].copy()
        for key, name in (("measured", "measured"), ("compensated", "compensated"),
                          ("intrinsic", "forward")):
            z = curve[key].map(complex).to_numpy()
            frame[f"{name}_Z_real"], frame[f"{name}_Z_imag"] = z.real, z.imag
        path = output / "Fig2_source.csv"
        frame.to_csv(path, index=False)
        plot_unloaded = archive["fig2"]
        save = archive["safe_plot"]

        def save_unloaded(fig, out, stem):
            # Match the archived export's headroom above the magnitude peaks.
            fig.axes[0].set_ylim(top=2_000)
            save(fig, out, stem)

        plot_unloaded.__globals__["safe_plot"] = save_unloaded
        try:
            plot_unloaded(path, output)
        finally:
            plot_unloaded.__globals__["safe_plot"] = save
    if 3 in args.figures:
        rows = pd.read_csv(source / "A4_validation_results.csv")
        corrected = corrected_frequency(rows, output)
        corrected.to_csv(output / "Fig3_corrected_frequency_source.csv", index=False)
        pd.read_csv(source / "supporting/frequency_metrics.csv").to_csv(
            output / "Fig3_full_frequency_source.csv", index=False)
        plot_frequency(corrected, archive["safe_plot"], output)
    if 4 in args.figures:
        sweep = pd.read_csv(source / "supporting/sweep_metrics.csv")
        sweep = sweep[sweep.configuration.eq("recalibrated")]
        repeated = sweep[sweep.condition.eq("sensor16")]
        if len(repeated) != 2:
            raise ValueError("Expected two distinct S16 acquisition summaries")
        repeated.to_csv(output / "Fig4_S16_acquisitions.csv", index=False)
        summary = pd.read_csv(source / "supporting/condition_metrics.csv")
        summary = summary[summary.configuration.eq("recalibrated")].set_index("condition")
        frame = summary.loc[[f"sensor{i}" for i in range(1, 20)], METRICS].reset_index(drop=True)
        frame.columns = ["complex_Z_L2_mean", "complex_Y_L2_mean", "magnitude_MAPE_mean",
                         "phase_MAE_deg_mean"]
        frame.insert(0, "sensor", [f"S{i}" for i in range(1, 20)])
        frame["physical_scans"] = [2 if i == 16 else 1 for i in range(1, 20)]
        frame["computational_evaluations"] = 30 * frame.physical_scans
        archive["fig4"](frame, output)
    if {5, 6}.intersection(args.figures):
        plt.rcdefaults()
        builder = runpy.run_path(str(ARCHIVE / "E2_loaded_recovery_figures_phase_legend.py"))
        for number, condition in ((5, "sensor6"), (6, "sensor2_16")):
            if number in args.figures:
                plot_loaded(curve_rows(curves, condition), condition, builder["plot_case"], output)


if __name__ == "__main__":
    main()
