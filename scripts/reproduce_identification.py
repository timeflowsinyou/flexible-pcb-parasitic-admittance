"""Run the original historical identification and selected weak-S2-prior fit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import runpy
import shutil
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "src/scientific"
INPUTS = ROOT / "data/identification"
SCENARIO = "E2_weak_S2_prior"
LAMBDA = 1e-4
ENDPOINT_HASHES = {
    "init_05pct": "9e0c0e042e743e20ddd4fdcfa2b42e1459d34efeae24c304194b0501f2b4e11c",
    "init_30pct": "747f54239c13ff699b17408fc43d12702406eedd75095182427bdcc1a67bb264",
    "init_70pct": "82ece00f7cb770b26911cf35409d94788d103237f42fe42e9da6a499bd6ffd64",
}


def tag(fraction):
    return f"init_{round(100 * fraction):02d}pct"


def check_hash(path, expected, sha256):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def benchmark(i5, y, mask, A, C, device, steps):
    target = torch.as_tensor(y, device=device)
    denom = target.abs().square().mean()
    model, optimizer = i5["make_model_state"](y, mask, 0.05, device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = (model(A, C)[-1] - target).abs().square().mean() / denom
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite smoke-test objective")
        loss.backward()
        optimizer.step()
        return float(loss.detach().cpu())

    initial = step()
    start = time.perf_counter()
    final = initial
    for _ in range(steps):
        final = step()
    return dict(seconds_per_step=(time.perf_counter() - start) / steps,
                initial_loss=initial, final_loss=final, measured_steps=steps)


def derive_priors(checkpoint, fractions):
    priors = {}
    for fraction, state in zip(fractions, checkpoint["models"], strict=True):
        g = np.exp(state["base_g_log"].cpu().numpy().astype(float)) * 1e-6
        b = np.exp(state["base_b_log"].cpu().numpy().astype(float)) * 1e-6
        if g.shape != (19,) or b.shape != (19,) or not (
            np.isfinite(g).all() and np.isfinite(b).all() and min(g.min(), b.min()) > 0
        ):
            raise ValueError("Invalid original I.5 branch state")
        priors[fraction] = dict(G_ref_S=float(np.median(np.delete(g, 1))),
                                B_ref_S=float(np.median(np.delete(b, 1))))
    return priors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("smoke", "checkpoint", "full"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="hash-pinned original I.5 checkpoint")
    parser.add_argument("--replay-endpoints", type=Path,
                        help="checkpoint mode only: replay the three hash-pinned E2 endpoints")
    parser.add_argument("--resume", action="store_true",
                        help="resume a trusted output directory made by this command")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if (args.mode == "checkpoint") != bool(args.checkpoint):
        parser.error("--checkpoint is required only for checkpoint mode")
    if args.replay_endpoints and (args.mode != "checkpoint" or args.resume):
        parser.error("Endpoint replay requires checkpoint mode and a new output directory")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents or output.exists() != args.resume:
        parser.error("Use a new directory outside the checkout, or explicitly resume a trusted run")
    torch.set_num_threads(1)
    time_start = time.perf_counter()
    i5_file = SOURCES / "experiment_I5_checkpointed_convergence.py"
    i5 = runpy.run_path(str(i5_file))
    weak = runpy.run_path(str(SOURCES / "experiment_I5_S2_E1_E2_E3.py"))
    sha = weak["sha256"]
    check_hash(i5_file, weak["EXPECTED_I5_SCRIPT_SHA256"], sha)
    manifest = pd.read_csv(ROOT / "docs/provenance.csv").set_index("repository_path")
    paths = [INPUTS / name for name in
             ("real_91pair_measurements.npz", "sample_manifest.csv", "extraction_audit.json")]
    for path in paths:
        check_hash(path, manifest.loc[path.relative_to(ROOT).as_posix(), "sha256"], sha)
    z, y, labels, mask = i5["load_inputs"](*paths[:2])
    if mask.sum() != 1801:
        raise ValueError("Unexpected historical support count")
    A, C = i5["incidence_matrices"](args.device)
    original = args.checkpoint.resolve() if args.checkpoint else None
    if original:
        check_hash(original, weak["EXPECTED_ORIGINAL_SHA256"], sha)
    config = dict(mode=args.mode, device=args.device, python=platform.python_version(),
                  torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
                  platform=platform.platform(), seed=i5["SENSOR_INIT_SEED"],
                  checkpoint_sha256=sha(original) if original else None,
                  replay_endpoints=bool(args.replay_endpoints))
    output.mkdir(parents=True, exist_ok=args.resume)
    config_path = output / "configuration.json"
    if args.resume:
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume configuration differs from requested run")
    else:
        weak["atomic_json_save"](config, config_path)
    smoke = benchmark(i5, y, mask, A, C, args.device, 20)
    smoke["projected_e2_optimizer_seconds"] = smoke["seconds_per_step"] * 5200 * 3
    smoke["projected_i5_optimizer_ceiling_seconds"] = smoke["seconds_per_step"] * 8000 * 3
    weak["atomic_json_save"](smoke, output / "benchmark.json")
    print(json.dumps(smoke), flush=True)
    if args.mode == "smoke":
        return
    if args.mode == "full":
        train = i5["main"]
        stage = output / "original_i5"
        train.__globals__.update(NPZ_PATH=paths[0], MANIFEST_PATH=paths[1], AUDIT_PATH=paths[2],
                                   OUTPUT_ROOT=stage, DEVICE=args.device)
        candidates = sorted(stage.glob("run_*/checkpoint.pt"))
        if len(candidates) > 1:
            raise ValueError("Ambiguous original I.5 run in output directory")
        if not candidates or not ((candidates[0].parent / "FINALIZED").exists()
                                  or (candidates[0].parent / "identifiability_summary.json").exists()
                                  and torch.load(candidates[0], map_location="cpu",
                                                 weights_only=False)["epoch"] >= i5["MAX_EPOCHS"]):
            train()
        original, = stage.glob("run_*/checkpoint.pt")
    # Historical inputs are hash-pinned. Full-mode and resume states must be locally owned.
    checkpoint = torch.load(original, map_location="cpu", weights_only=False)
    if (checkpoint["signature"] != i5["build_signature"](paths, y, mask)
            or len(checkpoint["models"]) != 3):
        raise ValueError("Original I.5 checkpoint signature mismatch")
    if checkpoint["epoch"] != 5200:
        raise ValueError(f"I.5 stopped at {checkpoint['epoch']}; historical endpoint is 5200")
    fractions = weak["FRACTIONS"]
    priors = derive_priors(checkpoint, fractions)
    signature = dict(script_version=weak["VERSION"], source_script_sha256=sha(i5_file),
                     original_checkpoint_sha256=sha(original),
                     raw_sha256={p.name: sha(p) for p in paths}, n_samples=len(y), n_pairs=91,
                     n_active=int(mask.sum()), max_epochs=weak["MAX_EPOCHS"],
                     check_every=weak["CHECK_EVERY"], learning_rate=i5["LR"],
                     seed=i5["SENSOR_INIT_SEED"], scenarios=weak["SCENARIOS"], fractions=fractions)
    if args.replay_endpoints:
        for fraction in fractions:
            folder = tag(fraction)
            source = args.replay_endpoints / folder / "checkpoint.pt"
            check_hash(source, ENDPOINT_HASHES[folder], sha)
            saved = torch.load(source, map_location="cpu", weights_only=False)
            expected = dict(signature, scenario=SCENARIO, fraction=fraction)
            expected["lambda"] = LAMBDA
            if saved["epoch"] != 5200 or saved["signature"] != expected:
                raise ValueError(f"Incompatible E2 endpoint: {source}")
            target = output / SCENARIO / folder / "checkpoint.pt"
            target.parent.mkdir(parents=True)
            shutil.copyfile(source, target)
            check_hash(target, ENDPOINT_HASHES[folder], sha)
    weak["atomic_json_save"](dict(signature=signature, priors=priors,
                                 i5_epoch=checkpoint["epoch"]), output / "study.json")
    fit = weak["run_one"]
    fit.__globals__.update(OUT_ROOT=output, DEVICE=args.device)
    i5_api = type("HistoricalKernel", (), i5)
    target = torch.as_tensor(y, device=args.device)
    denom = target.abs().square().mean()
    for fraction in fractions:
        fit(i5_api, y, mask, A, C, priors, signature, SCENARIO, LAMBDA, fraction, target, denom)
    weak["atomic_json_save"](dict(mode=args.mode, endpoint_replay=bool(args.replay_endpoints),
                                 elapsed_seconds=time.perf_counter() - time_start),
                            output / "completed.json")


if __name__ == "__main__":
    main()
