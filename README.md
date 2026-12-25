# HPC IO Scheduler — FIAC

[![Python CI](https://github.com/v0ntr3n/hpc_io_scheduler/actions/workflows/ci.yml/badge.svg)](https://github.com/v0ntr3n/hpc_io_scheduler/actions/workflows/ci.yml)

**Forecast-Infor
med Adaptive Control** for HPC job I/O schedu
ling on MIT Supercloud.

3-layer hybrid pipel
ine: probabilistic DLinear → causal Kalman 
residual correction → XGBoost delta-IO → 
Qwen-LoRA gray-zone advisor, wrapped in a saf
ety-overriding guardrail.

> Migrated from `h
pc_final (5).ipynb`. Original notebook is the
 source of truth for the model architecture; 
this package is the production-ready refactor
.

---

## Why this exists

Naive FCFS submis
sion lets concurrent jobs saturate Lustre ban
dwidth and metadata RPCs, causing system-wide
 congestion. FIAC forecasts background I/O 30
 min ahead, adds predicted job delta-IO, appl
ies a causal Kalman correction, and decides `
SUBMIT | THROTTLE | HOLD` per job.

**Result 
(test split, MIT Supercloud)**: Decision Acc 
0.872 vs FCFS 0.683, False-Submit-Rate 0.082 
vs 0.317. Per ablation, the reasoning layer (
LLM) is load-bearing — without it, accuracy
 collapses to 0.317.

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["System Telemetry (5-min bins)"] --> B["Stage 1: Probabilistic DLinear + Conformal Bands"]
    B --> C["Stage 2: Online Causal Kalman Residual Correction"]
    J["Incoming Slurm Job Features"] --> D["Stage 3: XGBoost Per-Job Delta-I/O Predictor"]
    C --> E["Forecast Guardrail & Threshold Policy"]
    D --> E
    E -->|Gray-Zone Cases| F["Stage 4: Qwen-1.5B LoRA / Distilled Advisor"]
    E -->|Clear / Severe| G["Decision: SUBMIT | THROTTLE | HOLD"]
    F --> G
```

## Structure

```

hpc_io_scheduler/
├── pyproject.toml   
       # PEP 621, src layout, entry points
�
�── README.md
├── configs/
│   �
�── default.yaml        # balanced policy

│   ├── strict.yaml         # safety
-first (tighter thresholds, 1-bin trip)
│  
 └── permissive.yaml     # throughput-f
irst
├── src/hpc_io_scheduler/
│   �
�── config.py           # pydantic-valida
ted YAML config
│   ├── pipeline.py  
       # one-shot fit_all + save_bundle
│  
 ├── data/
│   │   ├── loader
.py       # CSV loaders + schema validation
�
��   │   ├── windowing.py    # slidin
g windows + scaler fit (train-only)
│   │
   └── splits.py       # GroupKFold, ch
ronological split, alignment
│   ├── 
models/
│   │   ├── dlinear.py     
 # Probabilistic DLinear (Zeng AAAI'23)
│  
 │   ├── conformal.py    # distributi
on-free uncertainty band
│   │   ├─�
� xgb_delta.py    # Layer 2: per-job delta-IO

│   │   ├── congestion.py   # XGB+
LSTM classifier + F2-Pareto policy
│   │ 
  └── lora_advisor.py # Qwen-1.5B + LoR
A + distilled surrogate
│   ├── guard
rail/
│   │   ├── thresholds.py   #
 empirical quantiles, train-only
│   │   
├── kalman.py       # online causal res
idual correction
│   │   └── policy
.py       # ForecastGuardrail + safety overri
de
│   ├── evaluation/
│   │   �
�── metrics.py      # forecast, classifie
r, decision metrics
│   │   ├── bas
elines.py    # FCFS / forecast / LLM-only (no
 oracle)
│   │   ├── simulator.py  
  # closed-loop queue sim
│   │   ├─�
�� ablations.py    # drop-uncertainty / drop-
dio / drop-reasoning
│   │   ├── au
dit.py        # XGBoost delta-IO leakage audi
t
│   │   └── shap_explain.py # SHA
P for congestion classifier
│   └── m
lops/
│       └── monitor.py      # K
F NIS retrain trigger
├── scripts/
│ 
  ├── train.py            # hpc-train
�
��   ├── backtest.py         # hpc-back
test [--leakage-audit]
│   └── serve.
py            # hpc-serve (skeleton)
├─�
� tests/                  # pytest, no GPU re
quired
└── data/                   # us
er-provided CSVs (gitignored)
```

---

## In
stall

```bash
pip install -e ".[advisor,dev]
"
```

GPU strongly recommended for the LLM a
dvisor; CPU-only runs still work but use the 
heuristic fallback for gray-zone cases.

## D
ata

Drop these into `data/` (or set `data_di
r` in config):
- `system_state_5min.csv` — 
columns: `bin, bw_recon_mbps, io_p95, io_max,
 io_fano, lustre_rpc, active_jobs, sum_file_r
w`
- `job_impact_dataset.csv` — must contai
n `t_start, id_job_norm, split, dnn_label` + 
numeric/cat features + `delta_bw_p90, delta_r
pc_p90`
- `node-data.csv` (optional) — for 
node-locality features

## Usage

```bash
# T
rain
hpc-train
# or: python -m hpc_io_schedul
er.pipeline train

# Backtest (shadow mode) +
 write reports
hpc-backtest --leakage-audit


# Backtest with strict policy
hpc-backtest --
config configs/strict.yaml

# Serve (skeleton
 — wire FastAPI app)
hpc-serve --port 8000

```

## Tests

```bash
pytest -q
```

Smoke t
ests cover:
- Chronological split integrity
-
 Causal KF prior-independence (mutating obs[i
] must not change bias[i])
- Conformal covera
ge ≥ 1 - alpha
- Guardrail safety override

- Simulator determinism (same seed → same m
etrics)
- Pipeline fit+save round-trip on syn
thetic data

---

## Migration from the noteb
ook

| Notebook cell | New location |
|---|--
-|
| CELL 0-1 (config + load) | `config.py`, 
`data/loader.py` |
| CELL 2 (windowing + scal
ers) | `data/windowing.py` |
| CELL 3 (job pr
eprocessing) | `data/splits.py:fit_transform_
jobs` |
| CELL 4 (DLinear) | `models/dlinear.
py` |
| CELL 5 (causal KF) | `guardrail/kalma
n.py` |
| CELL 6 (XGB delta) | `models/xgb_de
lta.py` |
| CELL 7 (guardrail) | `guardrail/p
olicy.py` |
| CELL 8 (Qwen advisor) | `models
/lora_advisor.py` |
| CELL 9 (backtest) | `sc
ripts/backtest.py` |
| CELL 10 (baselines) | 
`evaluation/baselines.py` |
| CELL 11 (simula
tor) | `evaluation/simulator.py` |
| CELL 12 
(MLOps) | `mlops/monitor.py` |
| CELL 12b (co
ngestion classifier) | `models/congestion.py`
 |
| CELL 12c (rescue) | (TBD) `guardrail/pol
icy.py:rescue_hold_with_low_risk` |
| CELL 13
 (eval suite) | `evaluation/*` |
| CELL 14 (a
rtifacts) | `pipeline.py:save_bundle` |

---


## Honest evaluation

- All baselines use **
predicted** delta-IO, never ground-truth.
- G
T congestion computed only for evaluation, ne
ver for decisions.
- Causal KF uses **prior**
 for correction, posterior for next step.
- T
rain-only scaler, threshold, and conformal ca
libration fit.

### Run the XGBoost leakage a
udit

The original notebook reported `BW RMSE
=0.0008` — suspiciously low. This is the fi
rst thing to verify on your data:

```bash
hp
c-backtest --leakage-audit
```

If the audit 
returns `CRITICAL: group leakage in fold`, th
e paper claim is invalid; investigate `hist_*
` features and `id_job_norm` group definition
.

---

## Enhancements baked in (vs notebook
)

| # | Enhancement | Where |
|---|---|---|

| 1 | Conformal prediction replaces Gaussian 
NLL std | `models/conformal.py` |
| 2 | LSTM 
behind flag (degenerates after epoch 30) | `c
onfig.model.congestion_use_lstm` |
| 3 | XGBo
ost leakage audit | `evaluation/audit.py` |
|
 4 | Distilled tree advisor (drop-in for Qwen
) | `models/lora_advisor.py:DistilledAdvisor`
 |
| 5 | Pareto-front threshold policy (confi
g-tunable) | `models/congestion.py:select_bes
t_idx` |
| 6 | Adaptive thresholds from KF bi
as | `guardrail/thresholds.py:adaptive_thresh
olds` |
| 7 | SHAP explainability for classif
ier | `evaluation/shap_explain.py` |
| 8 | YA
ML config with 3 presets | `configs/{default,
strict,permissive}.yaml` |
| 9 | Pytest smoke
 tests | `tests/` |
| 10 | Pydantic-validated
 config | `config.py` |

Skipped: per-job uti
lity weighting (Tier-2 G — wire when priori
ty policy changes), rolling-window backtest (
Tier-3 K — add when evaluating in prod).


