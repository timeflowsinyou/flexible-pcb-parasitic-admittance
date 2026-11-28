# Forward-Model-Based Estimation and Compensation of Distributed Parasitic Admittances in a Flexible PCB Sensor Matrix

Electrical impedance spectroscopy (EIS) can read a flexible PCB sensor matrix through its terminal pairs. Distributed leakage and capacitive coupling also contribute to those measurements, making the terminal response difficult to interpret from sensing-element impedances alone. This project uses complex-valued circuit modeling and physics-based inverse parameter estimation in Python and PyTorch to estimate those contributions and predict terminal responses.

## Sensor network and measurement model

The matrix has **14 terminal nodes**, **19 sensing elements**, and **91 unordered terminal pairs**. Each sensing element is modeled as a complex branch admittance. A grounded nodal solve on the complex Laplacian $L=A\,\mathrm{diag}(Y_s)A^\mathsf{T}$ gives the intrinsic terminal admittance $F_\omega(Y_s)_k$. The path-dependent parallel RC term and complete measurement model are

$$Y_{p,k}(\omega)=G_{p,k}+j\omega C_{p,k},\qquad \widehat Y_{\mathrm{meas},k}=F_\omega(Y_s)_k+Y_{p,k}(\omega).$$

<p align="center">
  <img src="figures/network_topology.svg" width="700" alt="Fourteen terminal nodes in two rows connected by nineteen labeled sensor branches">
</p>

*Intrinsic network schematic drawn from the packaged topology metadata. The numbers identify terminals and S1–S19 identify sensing elements. Node 14 is the solver reference.*

## Identification, compensation, and calibration

The joint inverse fit uses the first **644 of 804** historical states at **100 kHz**. Known loading labels determine which intrinsic branch parameters may vary by state. The fit uses a normalized complex-admittance objective and positive conductance and susceptance, with shared path parasitics estimated jointly across the states. The three parasitic initialization fractions are **0.05, 0.30, and 0.70**.

The selected weak-S2-prior parameterization (historically labeled `E2`) penalizes squared log deviations of unloaded S2 conductance and susceptance from the corresponding medians of the other 18 unloaded branches in the original fit. The penalty weight is $10^{-4}$. A complete historical selection decision record is unavailable.

Compensation subtracts the modeled parasitic admittance before converting back to impedance:

$$Y_{\mathrm{comp},k}=1/Z_{\mathrm{meas},k}-Y_{p,k},\qquad Z_{\mathrm{comp},k}=1/Y_{\mathrm{comp},k}.$$

For independent validation, the fitted $G_p$ and $C_p$ stay fixed. The intrinsic unloaded reference is either transferred across frequency or recalibrated using all 91 unloaded paths at each frequency.

```mermaid
flowchart LR
    H["Historical 100 kHz measurements"] --> J["Joint intrinsic and parasitic fit"]
    J --> P["Fixed path-dependent Gp and Cp"]
    P --> C["Frequency-specific unloaded calibration"]
    U["Independent unloaded sweep"] --> C
    C --> F["Fit active branches on one pair partition"]
    L["Loaded sweep and known active branches"] --> F
    F --> E["Score complete impedance on the held-out partition"]
```

## Experimental validation

The independent set consists of **22 separately acquired sweeps**, one unloaded reference and 21 loaded. The five evaluation frequencies are **46.4, 100, 215.4, 464.2, and 1,000 kHz**. Each loaded fit updates only the known active sensing elements on one of two complementary **46/45** terminal-pair partitions. The other partition scores measured impedance against the complete forward prediction. Each configuration yields **630 computational evaluations** from 21 loaded sweeps × five frequencies × two folds × three initialization trajectories.

| Configuration | Complex-Z relative L2 | Magnitude MAPE | Phase MAE |
|---|---:|---:|---:|
| Transferred unloaded baseline | 18.33% | 15.79% | 4.42° |
| Recalibrated unloaded baseline | 7.25% | 5.10% | 1.46° |
| Recalibrated no-parasitics control | 30.72% | 21.69% | 1.46° |

- **18.33% to 7.25%** is a **60.45% relative reduction** from recalibrating the unloaded reference while keeping parasitics fixed.
- **30.72% to 7.25%** is **76.40% lower relative error** with parasitic modeling compared with the recalibrated no-parasitics control. That control inherits the historical intrinsic reference as its starting prior.
- The unloaded complex-admittance calibration residual was **23.30% without** and **5.89% with** parasitics. The median ratio of compensated to measured unloaded impedance magnitude was **1.95**. The five recalibrated frequency means ranged from **6.47% to 8.73%**.

Frozen-parameter reproduction recomputed **1,890 held-out evaluations** in about **90 seconds** on Windows CPU. All **8,426 numerical comparisons** passed, with zero failed or missing evaluations. Inputs were packaged measurements and fitted parameter tables. The historical checkpoint and saved validation results were unnecessary for fitting.

## Publication figures

[Figure catalog and reproduction notes](figures/README.md) covers unloaded compensation (Fig. 2), frequency-dependent performance (Fig. 3), sensor-specific performance (Fig. 4), and S6 and S2–S16 loading (Figs. 5–6). The reproduced plots preserve the corrected symmetric subset for Fig. 3 and aggregate both S16 acquisitions in Fig. 4.

All five figures were regenerated as PNG, PDF, and SVG. Figures 2–4 passed their numerical checks. Figures 5–6 passed for measured and compensated curves, pair identities, and held-out markers. Some fitted predictions exceeded tolerance, with maximum differences of **0.326 Ω** in a real impedance component and **0.000040°** in phase. See the [release review](docs/RELEASE_REVIEW.md) for artwork permissions.

## Checkpoint-free parameter identification

The full run started from the packaged historical measurements. The original fit met its convergence criteria at epoch **5,200**, and all three weak-prior trajectories completed their **5,200-epoch** schedules. Identification took **18.9 minutes** on the tested Windows CPU.

| Metric | Archived parameters | Re-identified parameters |
|---|---:|---:|
| Transferred complex-Z relative L2 | 18.32793% | 18.3365% |
| Recalibrated complex-Z relative L2 | 7.24893% | 7.2496% |
| Magnitude MAPE | 5.10122% | 5.1027% |
| Wrapped-phase MAE | 1.458596° | 1.458660° |
| Unloaded complex-Y residual | 5.89439% | 5.8971% |

All **660 coefficients** were within **0.5%** relative deviation from the archive, **633/660 (95.9%)** were within **0.1%**, and the maximum deviation was **0.4194%**. These are descriptive thresholds. Under the original comparison tolerance of approximately **1 ppm relative** plus parameter-specific absolute floors, **428/660** exceeded tolerance and all **220** from the 70% trajectory passed. The four recalibrated headline metrics passed. The transferred-baseline and some grouped comparisons exceeded their original tolerances. The exact cause remains unverified.

Separate historical endpoint replay passed all **987** parameter, objective, and history checks and all **570** downstream comparisons.

## Installation and reproduction

From the repository root in PowerShell, with Python 3.10 available:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B scripts/validate_repository.py --verify-provenance
.\.venv\Scripts\python.exe -B scripts/reproduce_reported_metrics.py
.\.venv\Scripts\python.exe -B scripts/preflight_validation.py
.\.venv\Scripts\python.exe -B scripts/reproduce_validation.py --output ../validation-run
.\.venv\Scripts\python.exe -B scripts/reproduce_figures.py --input ../validation-run --output ../figure-run
.\.venv\Scripts\python.exe -B scripts/reproduce_identification.py --mode full --output ../identification-run
```

Use new output directories outside the checkout. [Execution and environment details](docs/PORTABILITY.md) covers optional historical comparisons, checkpoint-based fitting, endpoint replay, and resume. Runtime and results were verified on relocated Windows CPU checkouts. A fresh dependency installation, native Linux, and CUDA remain unverified.

| Workflow | Verification |
|---|---|
| Raw measurement extraction and 93-artifact provenance | PASS |
| Frozen-parameter experimental validation | PASS |
| Publication figure reproduction | PARTIAL |
| Historical checkpoint endpoint replay | PASS |
| Checkpoint-free identification | Completed, PARTIAL numerical agreement |
| Recalibrated headline predictive metrics | PASS |
| Relocated Windows CPU execution | PASS |

## Repository structure

- [data/](data/): raw acquisitions, extracted NPZ archives, and topology metadata.
- [parameters/](parameters/): archived weak-prior parameter sets.
- [src/scientific/](src/scientific/): byte-preserved historical implementations.
- [scripts/](scripts/): maintained reproduction entry points and checks.
- [results/](results/) and [figures/](figures/): archived outputs and figure-source evidence.
- [docs/](docs/): reproduction, provenance, and release documentation.

## Scientific limits, citation, and licensing

The unloaded calibration uses the same unloaded sweep for fit and consistency checks. The compensated curves are model-derived. The equivalent path terms and intrinsic branch estimates do not establish a unique decomposition or component-level ground truth. The five-frequency evaluation is exploratory because 100 kHz validation informed the historical parameter choice.

Cite Xiaohu Ma, Guozheng Wu, Olfa Kanoun, Alice Fischerauer, and Gerhard Fischerauer, “Forward-Model-Based Estimation and Compensation of Distributed Parasitic Admittances in a Flexible PCB Sensor Matrix,” manuscript. [Citation metadata](CITATION.cff)

Code, data, and artwork reuse terms require documented authorization. See the [release review](docs/RELEASE_REVIEW.md).
