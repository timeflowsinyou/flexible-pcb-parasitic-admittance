# Portable reproduction and provenance

Use an isolated environment and the repository's requirements file.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B scripts/validate_repository.py --verify-provenance
.\.venv\Scripts\python.exe -B scripts/reproduce_reported_metrics.py
.\.venv\Scripts\python.exe -B scripts/preflight_validation.py
```

For calls from another working directory, pass the absolute script path. Default data
paths are resolved from the script location. Preflight also accepts explicit
`--measurements` and `--parameters` paths. It loads archived forward, fitting and
metric functions with an Agg plotting backend, validates CSV and NPZ inputs, and
checks CPU forward prediction and inverse compensation. Its preparation scope is
the selected weak-S2-prior parameterization and the packaged 22-sweep NPZ.

The exercised Windows environment is CPython 3.10.15 with NumPy 2.2.6, pandas 2.3.1,
SciPy 1.15.3, Matplotlib 3.10.3 and PyTorch 2.13.0+cpu. These versions describe the
tested environment. The historical environment and new dependency resolution from
the minimum-version requirements remain unverified. No preflight step deserializes
PyTorch checkpoints. Exact historical replay requires a trusted, hash-checked
checkpoint and separately reviewed loading semantics.

## Byte preservation

Git attributes disable text conversion in the archived artifact directories.
SHA-256 values in the existing provenance manifest continue to identify original
bytes. Check both worktree hashes and staged Git blob hashes when preparing the
manual A3 commit. Stage the attribute change and explicitly restage the archived
paths whose current bytes match provenance. The prior commit contains normalized
blobs for 70 of the 93 artifacts. Git attributes alone do not rewrite those blobs.

## Optional and deferred dependencies

Authorized users can supply the exact historical paired calibration CSV via
`reproduce_reported_metrics.py --calibration-ablation PATH`. The script checks its
recorded hash and recomputes the transferred and recalibrated complex-Z comparison.
Without that input the script verifies the packaged recalibrated and control results.

Keep the historical checkpoint, V2.7 summary, Figure 2 source, corrected Figure 3
upstream source, calibration ablation, and diagnostic tables in an approved local
handoff outside the checkout. Verify against the A2/A3 dependency manifests before
use. The packaged Figure 3–6 plotting tables already cover the saved numerical
curves. Approval is needed before adding new historical files to the public checkout.

A4 calls the archived fitting and metric functions using the inputs checked by
preflight. The driver uses the packaged NPZ and all three CSV starts and writes
to an explicit new output directory. The archived standalone drivers retain their
historical paths. Figure regeneration belongs to A5 and full
historical fitting to A6. The historical selection decision record remains unavailable.
Public release and final documentation belong to A7.

## A4 validation and comparison

From the repository root, with the environment above activated:

```powershell
python -B scripts/validate_repository.py --verify-provenance
python -B scripts/reproduce_validation.py --output ../repository_audits/A4-new
python -B scripts/compare_validation.py --output ../repository_audits/A4-new
```

The output path must be new and outside the checkout. Fitting uses only the packaged
validation NPZ, topology, and the selected parameter exports. The comparison runs
separately. For full row-level comparison of the transferred baseline, pass the
authorized A2 paired ablation table with `--transferred-reference`. For comparison
against the exact archived unloaded residuals, pass the A2 calibration diagnostics
table with `--unloaded-reference`. Both optional tables are hash-checked.

## A5 figure generation

Use a completed A4 directory and a new output path outside the checkout.

```powershell
python -B scripts/reproduce_figures.py --input ../repository_audits/A4 --output ../repository_audits/A5-new
```

Use `--figures 2 4 6` to select figures. The command saves PNG, PDF, SVG and
numerical source CSVs. It uses the A4 curve table, grouped results and full
evaluation results. Figure 3 recovers six original-case predictions from the
packaged measurements and frozen parameters to apply the historical symmetric
holdout mask. It checks the recovered full-fold scores against A4 first and
saves the corrected and full frequency summaries separately. This step uses
the A4 numerical dependencies on CPU. Historical figure sources can be used
by reviewers for comparison and are unnecessary for execution.

## A6 historical identification

Use a new output directory outside the checkout. The input is the packaged 804-state
extraction, with the archived loader selecting rows 0–643.

```powershell
python -B scripts/reproduce_identification.py --mode smoke --output ../repository_audits/A6-smoke
python -B scripts/reproduce_identification.py --mode full --output ../repository_audits/A6-full
```

Full mode runs the archived original I.5 convergence procedure before estimating
the weak-S2-prior parameters. It checks the historical epoch-5200 handoff. A different
I.5 stopping epoch must be investigated and is reported explicitly.

Checkpoint mode takes the original hash-pinned I.5 checkpoint via `--checkpoint PATH`.
This starts the three weak-prior fits from their original initialization, using
the fitted I.5 state to compute the frozen S2 prior. Add `--resume` only for a
trusted, locally owned output directory previously created by the same command.
Optional `--replay-endpoints PATH` in checkpoint mode verifies and re-exports the
three historical 5200-epoch weak-prior checkpoints. This option performs endpoint
replay and computes residuals. Fresh fitting uses checkpoint mode without it.

For an authorized local handoff:

```powershell
$i5Checkpoint = Read-Host 'Path to verified original I.5 checkpoint.pt'
$e2Endpoints = Read-Host 'Path to verified directory containing the three endpoint folders'
python -B scripts/reproduce_identification.py --mode checkpoint --checkpoint "$i5Checkpoint" --output ../identification-checkpoint-run
python -B scripts/reproduce_identification.py --mode checkpoint --checkpoint "$i5Checkpoint" --replay-endpoints "$e2Endpoints" --output ../identification-endpoint-replay
```

The checkpoint format requires trusted PyTorch deserialization. Keep the original
checkpoint and historical endpoint files in an authorized local handoff. The
entry point checks their byte hashes before loading them. CPU is the default.
Budget CPU time using the measured smoke output and keep a completed run's
checkpoints and histories outside the repository.

```powershell
python -B scripts/evaluate_identification.py --exports ../repository_audits/A6-full/E2_weak_S2_prior --output ../repository_audits/A6-full-review --validate --a4-reference ../repository_audits/A4
```

The comparator checks all 660 fitted coefficients, endpoint losses and optionally
an explicitly supplied historical history tree. Downstream evaluation calls the
unchanged A4 solver with the new exports. Archived A4 rows are opened after fitting
and serve as comparison references.

### Manual restaging of normalized archive blobs

Run the integrity check above first. The following commands assume HEAD is still
the A3 baseline `a5e6fb5`. Review the archive-release scope before staging.

```powershell
if ((git rev-parse --short=7 HEAD) -ne 'a5e6fb5') { throw 'Re-audit HEAD first' }
$manifest = Import-Csv ../repository_audits/A3/A3_artifact_and_change_manifest.csv
$paths = @($manifest | Where-Object {
    $_.'Change type' -eq 'Restore original blob on manual staging'
} | ForEach-Object { $_.'File path' })
if ($paths.Count -ne 70) { throw 'Expected exactly 70 paths' }
git add -- .gitattributes
if ($LASTEXITCODE) { throw 'Attribute staging failed' }
git add -- $paths
if ($LASTEXITCODE) { throw 'Archive staging failed' }
foreach ($entry in (Import-Csv docs/provenance.csv)) {
    $p = $entry.repository_path
    $sha = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash
    $blob = git hash-object --no-filters -- $p
    $indexed = git rev-parse --verify (':' + $p)
    if ($LASTEXITCODE -or $sha -ne $entry.sha256 -or $blob -cne $indexed) {
        throw "Provenance mismatch in index: $p"
    }
}
git diff --cached --stat
```

The final loop confirms the 93 staged blobs identify the exact working-tree bytes
and that those bytes match the original SHA-256 manifest, regardless of global Git
line-ending settings.
