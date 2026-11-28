"""Check the inputs and archived numerical functions needed by A4."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "src/scientific"
KERNELS = {
    "model": "experiment_I5_checkpointed_convergence.py",
    "forward": "V2_2_two_offset_hypotheses.py",
    "fit": "V2_4_fixed_parasitic_intrinsic_drift.py",
    "metrics": "V2_6_validate_22_sweeps_fixed_parasitics.py",
    "parameters": "validate_E2_locality_multifrequency.py",
}
FREQUENCIES = np.geomspace(1_000, 1_000_000, 10)[5:]


def load_kernels():
    """Load function definitions without calling the historical entry points."""
    os.environ["MPLBACKEND"] = "Agg"
    return SimpleNamespace(**{
        name: SimpleNamespace(**runpy.run_path(str(ARCHIVE / filename)))
        for name, filename in KERNELS.items()
    })


def load_inputs(kernels, measurement, parameter_root):
    """Resolve the A4 inputs without opening historical summaries or checkpoints."""
    if not measurement.is_file():
        raise FileNotFoundError(f"Missing extracted validation NPZ: {measurement}")
    pairs = [tuple(sorted((u, v))) for u, v in kernels.model.PAIRS]
    loader = kernels.parameters.e2_parameters
    loader.__globals__["E2_ROOT"] = parameter_root
    parameters, hashes = loader(pairs)
    with np.load(measurement, allow_pickle=False) as archive:
        data = {key: archive[key] for key in (
            "Z_measured", "frequencies_hz", "pair_ids",
            "known_pressed_mask", "condition_labels", "filenames",
        )}
    if [kernels.parameters.canon(label) for label in data["pair_ids"]] != pairs:
        raise ValueError("Validation terminal-pair order differs from the forward model")
    observed = data["Z_measured"]
    mask = data["known_pressed_mask"]
    frequencies = data["frequencies_hz"]
    if (observed.shape != (22, 10, 91) or not np.isfinite(observed).all()
            or np.any(observed == 0) or mask.shape != (22, 19)
            or frequencies.shape != (10,) or not np.isfinite(frequencies).all()
            or not np.isin(mask, (0, 1)).all()):
        raise ValueError("Invalid measurement dimensions, frequency grid or pressed mask")
    if np.count_nonzero(~mask.any(axis=1)) != 1:
        raise ValueError("Expected exactly one unloaded sweep")
    if not all(np.isclose(frequencies, frequency).sum() == 1 for frequency in FREQUENCIES):
        raise ValueError("Missing or ambiguous primary evaluation frequency")
    return data, parameters, hashes


def smoke_test(kernels, parameters):
    A, C = kernels.model.incidence_matrices("cpu")
    A_np, C_np = A.numpy(), C.numpy()
    for base, yp100 in parameters.values():
        for frequency in FREQUENCIES:
            ys = kernels.fit.ref_baseline_at_frequency(base, frequency)
            yp = kernels.fit.frozen_yp_at_frequency(yp100, frequency)
            laplacian = (A_np * ys) @ A_np.T
            intrinsic_z = np.sum(C_np * np.linalg.solve(laplacian, C_np), axis=0)
            expected = 1 / (1 / intrinsic_z + yp)
            actual = kernels.forward.predict_z(kernels.model, A, C, ys, yp)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-8)
            np.testing.assert_allclose(1 / (1 / actual - yp), intrinsic_z,
                                       rtol=1e-12, atol=1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path,
                        default=ROOT / "data/validation/V1_measurements.npz")
    parser.add_argument("--parameters", type=Path,
                        default=ROOT / "parameters/selected_weak_s2_prior")
    args = parser.parse_args()
    try:
        kernels = load_kernels()
        data, parameters, hashes = load_inputs(kernels, args.measurements, args.parameters)
        smoke_test(kernels, parameters)
    except (FileNotFoundError, ImportError, ValueError, KeyError, AssertionError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
    print(json.dumps({
        "status": "PASS",
        "measurement_shape": data["Z_measured"].shape,
        "parameter_files": len(hashes),
        "cpu_forward_checks": len(parameters) * len(FREQUENCIES),
    }, indent=2))


if __name__ == "__main__":
    main()
