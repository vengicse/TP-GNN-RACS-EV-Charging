# TP-GNN + RACS: Probabilistic EV Charging Forecasting and Transformer-Protective Scheduling

Code and executed results for the paper:

> **Probabilistic Electric Vehicle Charging Demand Forecasting and Smart Scheduling with Graph Neural Networks for Distribution Transformer Protection** (manuscript under review).

- **TP-GNN (Transformer-Protective Graph Neural Network).** A probabilistic spatio-temporal graph network. It forecasts 24-hour-ahead quantiles of charging load and of the energy requested by arriving vehicles, for every charger (EVSE) and for the transformer.
  - Its graph mixes four relations: the garage's physical wiring, usage correlation, an adaptive relation and a dynamic relation.
  - Quantiles are monotone, coherent between charger and transformer level, and conformally calibrated.
- **RACS (Risk-Aware Constrained Scheduler).** A 15-minute rolling linear programme that keeps the transformer below its rating and penalises daily peaks and thermal stress. Forecast-driven *virtual vehicles* reserve capacity for EVs that have not arrived yet.
- **Evaluation.** Real ACN-Data sessions from the Caltech and JPL garages (Nov 2018 – Feb 2020), measured ambient temperature, and an IEC 60076-7 thermal and loss-of-life model.

## Repository layout

| Path | Content |
|---|---|
| `code/download_acn.py` | Downloads ACN-Data sessions with the public acnportal demonstration token |
| `code/prep.py` | Reconstructs hourly EVSE tensors, builds the graph from the acnportal network models, and fetches Open-Meteo ambient temperature |
| `code/models.py` | TP-GNN and the neural baselines (LSTM-Q, TCN-Q, PatchTST-Q, STGCN-Q, GWNet-Q) |
| `code/forecast.py` | Training, conformal calibration and evaluation of all forecasters, including SNaive and LightGBM-Q |
| `code/schedule.py` | RACS, the baseline schedulers (uncontrolled, round-robin, EDF, LLF, MPC variants, Oracle) and the IEC 60076-7 thermal model |
| `code/make_report.py` | Regenerates every table and figure of the paper from `results/` |
| `code/make_architecture.py` | Draws Fig. 1 (framework diagram) |
| `code/run_all.sh`, `run2.sh`–`run5.sh` | Pipeline scripts used on the GPU pod (in execution order) |
| `results/<site>/` | Executed results: per-model metric JSON files, transformer-level forecasts (`aggfc_*.npz`), scheduling results (`schedule_results*.json`), the validation-selected risk level (`qstar.json`) and 15-minute load profiles (`sched/P_*.npy`) |

## Reproducing the results

```bash
pip install -r requirements.txt
python code/download_acn.py                 # ACN-Data sessions -> data/
python code/prep.py                         # tensors, graphs, ambient temperature -> data/
python code/forecast.py --site caltech --seeds 0 1 2
python code/forecast.py --site jpl --seeds 0 1 2
python code/schedule.py --site caltech jpl --period val    # risk-level selection on validation
python code/schedule.py --site caltech jpl --period test
python code/make_report.py                  # tables and figures -> paper/assets/
```

To regenerate the paper's tables and figures from the included results only, run `download_acn.py` and `prep.py` (needed for the dataset statistics) and then `make_report.py`. You don't need to retrain anything.

The reported run used one NVIDIA RTX 3090 (24 GB) with PyTorch 2.4.1 and CUDA 12.4, and took about 7 GPU-hours. Scheduling runs on CPU.

## Data

- **ACN-Data** (Lee et al., 2019, https://doi.org/10.1145/3307772.3328313) is publicly available at https://ev.caltech.edu/dataset. It is not redistributed here; `download_acn.py` fetches it.
- **Ambient temperature** comes from the Open-Meteo historical weather archive.

## License

The code is released under the MIT License (see `LICENSE`). ACN-Data is subject to its own terms of use.
