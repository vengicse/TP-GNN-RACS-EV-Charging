"""Build every paper table (CSV) and figure (PNG) from executed results.  python code/make_report.py
Reads results/<site>/... (fetched from the RunPod run) and data/; writes paper/assets/. Nothing is typed by hand."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "paper" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
SITES = {"caltech": "Caltech", "jpl": "JPL"}
QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
BASE = ["SNaive", "LightGBM-Q", "LSTM-Q", "TCN-Q", "PatchTST-Q", "STGCN-Q", "GWNet-Q"]
MODELS = BASE + ["TP-GNN"]
ABL = ["TP-GNN", "TP-GNN w/o CQR", "TP-GNN w/o phys-graph", "TP-GNN w/o dyn-graph", "TP-GNN w/o hier-head",
       "TP-GNN w/o monotone", "TP-GNN w/o coherence"]
COL = {"SNaive": "#9e9e9e", "LightGBM-Q": "#8d6e63", "LSTM-Q": "#64b5f6", "TCN-Q": "#4db6ac", "PatchTST-Q": "#ba68c8",
       "STGCN-Q": "#ffb74d", "GWNet-Q": "#7986cb", "TP-GNN": "#d32f2f"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 200, "savefig.bbox": "tight"})
SUM = {}


def fn(n):
    return n.replace(" ", "_").replace("/", "")


def metric_runs(site, name):
    return [json.loads(f.read_text()) for f in sorted((RES / site).glob(f"metrics_{fn(name)}_s*.json"))]


def ms(vals, d=2):
    vals = np.array(vals, float)
    if len(vals) == 1:
        return f"{vals[0]:.{d}f}"
    return f"{vals.mean():.{d}f} ± {vals.std(ddof=1):.{d}f}"


def bold_best(df, cols, lower=True, target=None):
    for c in cols:
        v = df[c].astype(str).str.replace("**", "", regex=False).str.split(" ").str[0].astype(float)
        best = (v - target).abs().min() if target is not None else (v.min() if lower else v.max())
        sel = ((v - target).abs() == best) if target is not None else (v == best)
        df.loc[sel, c] = "**" + df.loc[sel, c].astype(str) + "**"
    return df


# ============================================================== dataset
def hyper_table():
    rows = [("Input window L / horizon H", "168 h / 24 h (hourly origins; test origins: every hour of Nov 2019 – Feb 2020)"),
            ("Quantile levels", "0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95"),
            ("Inputs per node", "load, arriving energy, 6 calendar features (hour/day sin-cos, weekend, holiday), ambient temperature"),
            ("Hidden size / depth", "64; 7 dilated blocks (dilation 1–64) for TCN, Graph WaveNet and TP-GNN; LSTM 2 layers; PatchTST 2 layers with 24-h patches; STGCN 2 ST-blocks"),
            ("Optimiser", "AdamW, lr 1e-3, weight decay 1e-4, cosine schedule, batch 64, gradient clip 1.0"),
            ("Epochs / early stopping", "≤ 30 / patience 6 on validation pinball loss"),
            ("Loss weights (TP-GNN)", "λ_a = 1 (transformer level), λ_c = 0.2 (coherence); top-k = 8 correlation neighbours"),
            ("LightGBM-Q", "400 trees, lr 0.05, 31 leaves, one model per quantile and channel, horizon as feature, lags 1–24, 24, 48, 168, 336 h"),
            ("Seeds", "3 (0, 1, 2) for all neural forecasters; ablations seed 0"),
            ("Scheduler", "Δt = 15 min, horizon ≤ 64 slots, W = 10 per kWh, c_z = 1 per kW, c_th = 0.2, κ_th = 0.5, EVSE limit 6.656 kW, HiGHS LP"),
            ("Transformer rating R", "γ × max uncontrolled 15-min load of the training period, γ ∈ {0.5, 0.6, 0.7, 0.8}; main γ = 0.6 (fixed before testing)"),
            ("Thermal model", "IEC 60076-7 ONAN: Δθ_or 55 K, R 5, x 0.8, y 1.6, H 1.1, g_r 23 K, τ_o 180 min, τ_w 4 min; Open-Meteo hourly ambient temperature"),
            ("Hardware", "RunPod community pod, 1 × NVIDIA RTX 3090 (24 GB), 8 vCPU, PyTorch 2.4.1 + CUDA 12.4")]
    pd.DataFrame(rows, columns=["Setting", "Value"]).to_csv(OUT / "T_hyper.csv", index=False)


def dataset_assets():
    rows = []
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
    for k, (site, lab) in enumerate(SITES.items()):
        d = np.load(ROOT / "data" / f"prep_{site}.npz", allow_pickle=True)
        s = pd.read_csv(ROOT / "data" / f"sessions_{site}.csv", parse_dates=["connectionTime", "disconnectTime", "chargeEnd"])
        dwell = (s.disconnectTime - s.connectionTime).dt.total_seconds() / 3600
        chg = (s.chargeEnd - s.connectionTime).dt.total_seconds() / 3600
        X = d["X"]; agg = X[:, :, 0].sum(1)
        tr = s.connectionTime < "2019-09-01"; va = (s.connectionTime >= "2019-09-01") & (s.connectionTime < "2019-11-01")
        rows.append({"Site": lab, "EVSEs (nodes)": len(d["nodes"]), "Sessions": len(s),
                     "Train / val / test sessions": f"{tr.sum()} / {va.sum()} / {(~tr & ~va).sum()}",
                     "Energy (MWh)": f"{s.kWhDelivered.sum() / 1000:.1f}", "Mean energy/session (kWh)": f"{s.kWhDelivered.mean():.2f}",
                     "Median dwell (h)": f"{dwell.median():.2f}", "Median charging time (h)": f"{chg.median():.2f}",
                     "Mean / max hourly load (kW)": f"{agg.mean():.1f} / {agg.max():.1f}",
                     "Physical-graph density": f"{(d['A_phys'] > 0).mean():.2f}",
                     "acnportal transformer capacity (kW)": f"{float(d['cap_kw']):.0f}"})
        SUM.setdefault("data", {})[site] = rows[-1]
        daily = s.set_index("connectionTime").resample("D").size()
        ax[0].plot(daily.index, daily.rolling(7).mean(), label=lab)
        tt = pd.to_datetime(d["time"])
        how = pd.DataFrame({"how": tt.dayofweek * 24 + tt.hour, "y": agg})
        ax[1].plot(how.groupby("how").y.mean().values, label=lab)
        ax[2].hist(s.connectionTime.dt.hour + s.connectionTime.dt.minute / 60, bins=48, alpha=0.6, density=True, label=lab)
    ax[0].axvspan(pd.Timestamp("2019-09-01"), pd.Timestamp("2019-11-01"), color="orange", alpha=0.15, label="validation")
    ax[0].axvspan(pd.Timestamp("2019-11-01"), pd.Timestamp("2020-03-01"), color="green", alpha=0.12, label="test")
    ax[0].set_title("(a) sessions per day (7-day mean)"); ax[0].legend(fontsize=7)
    ax[0].tick_params(axis="x", rotation=35, labelsize=7)
    ax[1].set_title("(b) mean transformer-level load by hour of week (kW)"); ax[1].set_xticks(range(0, 169, 24))
    ax[1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""]); ax[1].legend(fontsize=7)
    ax[2].set_title("(c) arrival-time density (hour of day)"); ax[2].legend(fontsize=7)
    plt.savefig(OUT / "Fig2_dataset.png"); plt.close()
    pd.DataFrame(rows).set_index("Site").T.reset_index().rename(columns={"index": "Statistic"}).to_csv(OUT / "T_dataset.csv", index=False)
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
    for k, (site, lab) in enumerate(SITES.items()):
        d = np.load(ROOT / "data" / f"prep_{site}.npz", allow_pickle=True)
        ax[2 * k].imshow(d["A_phys"], cmap="Greens"); ax[2 * k].set_title(f"{lab}: A_phys (wiring)")
        ax[2 * k + 1].imshow(d["A_corr"], cmap="RdBu_r", vmin=-0.6, vmax=0.6); ax[2 * k + 1].set_title(f"{lab}: A_corr (usage)")
        for a in ax[2 * k:2 * k + 2]:
            a.grid(False); a.set_xlabel("EVSE"); a.set_ylabel("EVSE")
    plt.savefig(OUT / "Fig3_graphs.png"); plt.close()


# ============================================================== forecasting
def forecast_tables():
    for site, lab in SITES.items():
        rows = []
        for m in MODELS:
            R = metric_runs(site, m)
            if not R:
                continue
            g = lambda ch, k: [r[ch][k] for r in R]
            rows.append({"Model": m, "Seeds": len(R), "MAE (kW)": ms(g("agg_load", "MAE")), "RMSE (kW)": ms(g("agg_load", "RMSE")),
                         "CRPS (kW)": ms(g("agg_load", "CRPS")), "PICP90": ms(g("agg_load", "PICP90"), 3),
                         "PINAW90": ms(g("agg_load", "PINAW90"), 3), "Winkler90": ms(g("agg_load", "Winkler90"))})
            e = SUM.setdefault("fc", {}).setdefault(site, {}).setdefault(m, {})
            e.update({k: float(np.mean(g("agg_load", k))) for k in ["MAE", "RMSE", "CRPS", "PICP90", "PINAW90", "Winkler90", "PICP80"]})
            e.update({"arrE_" + k: float(np.mean(g("agg_arrE", k))) for k in ["MAE", "CRPS", "PICP90", "Winkler90"]})
            if "node_load" in R[0]:
                e.update({"node_" + k: float(np.mean(g("node_load", k))) for k in ["MAE", "CRPS", "PICP90"]})
        df = bold_best(pd.DataFrame(rows), ["MAE (kW)", "RMSE (kW)", "CRPS (kW)", "Winkler90"])
        df = bold_best(df, ["PICP90"], target=0.9)
        df.to_csv(OUT / f"T_fc_load_{site}.csv", index=False)
    rows, nrows = [], []
    for m in MODELS:
        r = {"Model": m}; n = {"Model": m}
        for site, lab in SITES.items():
            R = metric_runs(site, m)
            if not R:
                continue
            r[f"{lab} MAE"] = ms([x["agg_arrE"]["MAE"] for x in R]); r[f"{lab} CRPS"] = ms([x["agg_arrE"]["CRPS"] for x in R])
            r[f"{lab} PICP90"] = ms([x["agg_arrE"]["PICP90"] for x in R], 3)
            if "node_load" in R[0]:
                n[f"{lab} MAE"] = ms([x["node_load"]["MAE"] for x in R], 3); n[f"{lab} CRPS"] = ms([x["node_load"]["CRPS"] for x in R], 3)
                n[f"{lab} PICP90"] = ms([x["node_load"]["PICP90"] for x in R], 3)
        rows.append(r)
        if len(n) > 1:
            nrows.append(n)
    a = pd.DataFrame(rows); a = bold_best(a, [c for c in a.columns if "MAE" in c or "CRPS" in c])
    a = bold_best(a, [c for c in a.columns if "PICP" in c], target=0.9); a.to_csv(OUT / "T_fc_arrE.csv", index=False)
    n = pd.DataFrame(nrows); n = bold_best(n, [c for c in n.columns if "MAE" in c or "CRPS" in c])
    n = bold_best(n, [c for c in n.columns if "PICP" in c], target=0.9); n.to_csv(OUT / "T_fc_node.csv", index=False)


def load_fc(site, m):
    f = RES / site / f"aggfc_{fn(m)}_s0.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return np.sort(np.maximum(z["q"], 0), -1), z["y"], z["t"]


def crps_per_origin(q, y):
    d = y[..., None] - q
    return 2 * np.maximum(QS * d, (QS - 1) * d).mean(-1)


def dm_test(l1, l2, h=24):
    """Diebold-Mariano with HLN correction; HAC variance with h-1 lags."""
    d = l1 - l2; n = len(d); dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    v = (gam[0] + 2 * sum(gam[1:])) / n
    dm = dbar / np.sqrt(max(v, 1e-12))
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dm, 2 * stats.t.sf(abs(dm), n - 1)


def forecast_figures():
    fmods = ["SNaive", "LightGBM-Q", "PatchTST-Q", "STGCN-Q", "GWNet-Q", "TP-GNN"]
    fig, ax = plt.subplots(2, 1, figsize=(13, 6.2))
    for k, site in enumerate(SITES):
        q, y, t = load_fc(site, "TP-GNN")
        s0 = 24 * 7 * 2
        idx = np.arange(s0, s0 + 24 * 7, 24)
        Y = y[idx, :, 0].ravel(); Q = q[idx, :, 0, :].reshape(-1, 7)
        x = np.arange(len(Y))
        ax[k].fill_between(x, Q[:, 0], Q[:, 6], color="#d32f2f", alpha=0.15, label="TP-GNN 90% PI")
        ax[k].fill_between(x, Q[:, 2], Q[:, 4], color="#d32f2f", alpha=0.3, label="TP-GNN 50% PI")
        ax[k].plot(x, Q[:, 3], color="#d32f2f", lw=1.4, label="TP-GNN median")
        for m in ["GWNet-Q", "LightGBM-Q"]:
            r = load_fc(site, m)
            if r:
                ax[k].plot(x, r[0][idx, :, 0, 3].ravel(), color=COL[m], lw=1, ls="--", label=f"{m} median")
        ax[k].plot(x, Y, color="k", lw=1.2, label="actual")
        ax[k].set_title(f"{SITES[site]}: day-ahead transformer-level load forecasts (7 consecutive test days, issued at 00:00)")
        ax[k].set_ylabel("kW"); ax[k].set_xlabel("hour")
        ax[k].legend(ncol=6, fontsize=7, loc="upper right")
    plt.tight_layout(); plt.savefig(OUT / "Fig4_forecast_example.png"); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    fig2, ax2 = plt.subplots(1, 2, figsize=(10, 3.6))
    dm_rows = []
    for k, site in enumerate(SITES):
        ax[k].plot([0, 1], [0, 1], "k:", lw=1)
        base = load_fc(site, "TP-GNN")
        lt = crps_per_origin(base[0], base[1])[..., 0].mean(1)
        for m in fmods:
            r = load_fc(site, m)
            if r is None:
                continue
            q, y, _ = r
            cov = [(y[..., 0] <= q[..., 0, i]).mean() for i in range(7)]
            ax[k].plot(QS, cov, "o-", color=COL[m], label=m, lw=2.2 if m == "TP-GNN" else 1)
            hc = crps_per_origin(q, y)[..., 0].mean(0)
            ax2[k].plot(np.arange(1, 25), hc, color=COL[m], label=m, lw=2.2 if m == "TP-GNN" else 1)
            if m != "TP-GNN":
                lb = crps_per_origin(q, y)[..., 0].mean(1)
                dmv, p = dm_test(lt, lb)
                dm_rows.append({"Site": SITES[site], "TP-GNN vs": m, "Mean CRPS TP-GNN (kW)": f"{lt.mean():.3f}",
                                "Mean CRPS baseline (kW)": f"{lb.mean():.3f}", "DM statistic": f"{dmv:.2f}",
                                "p-value": f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"})
        ax[k].set_title(f"{SITES[site]}: quantile reliability (load)"); ax[k].set_xlabel("nominal quantile level")
        ax[k].set_ylabel("empirical frequency y ≤ q"); ax[k].legend(fontsize=7)
        ax2[k].set_title(f"{SITES[site]}: CRPS by lead time (load)"); ax2[k].set_xlabel("horizon (h)"); ax2[k].set_ylabel("CRPS (kW)")
        ax2[k].legend(fontsize=7, ncol=2)
    fig.savefig(OUT / "Fig6_reliability.png"); fig2.savefig(OUT / "Fig7_horizon_crps.png"); plt.close("all")
    pd.DataFrame(dm_rows).to_csv(OUT / "T_dm.csv", index=False)
    SUM["dm"] = dm_rows
    fig, ax = plt.subplots(2, 3, figsize=(13, 6))
    for k, site in enumerate(SITES):
        for j, (key, lab) in enumerate([("MAE", "MAE (kW)"), ("CRPS", "CRPS (kW)"), ("Winkler90", "Winkler score, 90% PI (kW)")]):
            ms_ = [m for m in MODELS if m in SUM["fc"][site]]
            v = [SUM["fc"][site][m][key] for m in ms_]
            ax[k, j].bar(range(len(ms_)), v, color=[COL[m] for m in ms_])
            ax[k, j].set_xticks(range(len(ms_))); ax[k, j].set_xticklabels(ms_, rotation=40, ha="right", fontsize=7)
            ax[k, j].set_title(f"{SITES[site]}: {lab}")
            for i, val in enumerate(v):
                ax[k, j].text(i, val, f"{val:.2f}", ha="center", va="bottom", fontsize=6.5)
    plt.tight_layout(); plt.savefig(OUT / "Fig5_forecast_bars.png"); plt.close()


def ablation():
    rows = []
    for m in ABL:
        r = {"Variant": m}
        for site, lab in SITES.items():
            f = RES / site / f"metrics_{fn(m)}_s0.json"
            if not f.exists():
                continue
            x = json.loads(f.read_text())
            r[f"{lab} CRPS"] = f"{x['agg_load']['CRPS']:.3f}"; r[f"{lab} MAE"] = f"{x['agg_load']['MAE']:.3f}"
            r[f"{lab} PICP90"] = f"{x['agg_load']['PICP90']:.3f}"; r[f"{lab} Winkler90"] = f"{x['agg_load']['Winkler90']:.2f}"
            r[f"{lab} arrE CRPS"] = f"{x['agg_arrE']['CRPS']:.3f}"
            r[f"{lab} node CRPS"] = f"{x['node_load']['CRPS']:.4f}"
            SUM.setdefault("abl", {}).setdefault(site, {})[m] = dict(x["agg_load"], node_CRPS=x["node_load"]["CRPS"],
                                                                     arrE_CRPS=x["agg_arrE"]["CRPS"])
        rows.append(r)
    df = pd.DataFrame(rows)
    df = bold_best(df, [c for c in df.columns if ("CRPS" in c or "MAE" in c or "Winkler" in c)])
    df = bold_best(df, [c for c in df.columns if "PICP" in c], target=0.9)
    df.to_csv(OUT / "T_ablation.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for k, site in enumerate(SITES):
        d = SUM["abl"][site]; ns = [m for m in ABL if m in d]
        ax[k].barh(range(len(ns)), [d[m]["CRPS"] for m in ns], color=["#d32f2f"] + ["#90a4ae"] * (len(ns) - 1))
        ax[k].set_yticks(range(len(ns))); ax[k].set_yticklabels(ns, fontsize=8); ax[k].invert_yaxis()
        ax[k].set_xlabel("transformer-level CRPS (kW), seed 0"); ax[k].set_title(SITES[site])
        for i, m in enumerate(ns):
            ax[k].text(d[m]["CRPS"], i, f" {d[m]['CRPS']:.3f}", va="center", fontsize=7)
    plt.savefig(OUT / "Fig12_ablation.png"); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, site in enumerate(SITES):
        x = json.loads((RES / site / "metrics_TP-GNN_s0.json").read_text())["info"].get("relation_gates_mean")
        if x is None:
            continue
        G = np.array(x)
        ax[k].imshow(G.T, cmap="viridis", aspect="auto", vmin=0, vmax=G.max())
        ax[k].set_yticks(range(4)); ax[k].set_yticklabels(["physical", "correlation", "adaptive", "dynamic"])
        ax[k].set_xticks(range(G.shape[0])); ax[k].set_xticklabels([f"L{i + 1}\nd={d}" for i, d in enumerate([1, 2, 4, 8, 16, 32, 64])], fontsize=7)
        ax[k].grid(False); ax[k].set_title(f"{SITES[site]}: mean relation-gate weights g_r")
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                ax[k].text(i, j, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="w")
        SUM.setdefault("gates", {})[site] = G.mean(0).tolist()
    plt.savefig(OUT / "Fig14_relation_gates.png"); plt.close()


def cost_table():
    rows = []
    for site, lab in SITES.items():
        for m in MODELS[2:]:
            R = metric_runs(site, m)
            if not R:
                continue
            i = [r["info"] for r in R]
            rows.append({"Site": lab, "Model": m, "Parameters": f"{i[0]['params']:,}", "Epochs (mean)": f"{np.mean([x['epochs'] for x in i]):.1f}",
                         "Training time (s)": ms([x["train_sec"] for x in i], 0),
                         "Inference (ms / origin)": ms([x["infer_ms_per_origin"] for x in i], 3)})
            SUM.setdefault("cost", {}).setdefault(site, {})[m] = {"params": i[0]["params"], "train_sec": float(np.mean([x["train_sec"] for x in i]))}
    pd.DataFrame(rows).to_csv(OUT / "T_cost.csv", index=False)


def versions():
    """Disclosure: the three TP-GNN versions that were executed (v1, v2 archived on the pod; v3 = reported)."""
    vers = [("v1: softplus head, median coherence", ROOT / "results_v1"), ("v2: absolute-value head, median coherence", ROOT / "results_v2"),
            ("v3 (reported): softplus head, mean coherence", RES)]
    rows = []
    for lab_v, base in vers:
        r = {"TP-GNN version": lab_v}
        for site, lab in SITES.items():
            R = [json.loads(f.read_text()) for f in sorted((base / site).glob("metrics_TP-GNN_s*.json"))]
            if not R:
                continue
            r[f"{lab} seeds"] = len(R)
            r[f"{lab} val. pinball"] = ms([min(h[1] for h in x["info"]["hist"]) for x in R], 4)
            r[f"{lab} load CRPS"] = ms([x["agg_load"]["CRPS"] for x in R])
            r[f"{lab} arrE CRPS"] = ms([x["agg_arrE"]["CRPS"] for x in R])
            f = base / site / "aggfc_TP-GNN_s0.npz"
            if f.exists():
                q = np.load(f)["q"]
                r[f"{lab} mean arrE median (kWh/h)"] = f"{np.maximum(q[:, :, 1, 3], 0).mean():.2f}"
            fs = base / site / "schedule_results.json"
            if fs.exists():
                J = pd.DataFrame(json.loads(fs.read_text())["results"])
                j = J[(J.gamma == 0.6) & (J.method == "RACS (TP-GNN, q=0.5)")]
                if len(j):
                    r[f"{lab} RACS q=0.5 mean daily peak (kW)"] = f"{j.iloc[0].mean_daily_peak_kW:.2f}"
        rows.append(r)
    V = pd.DataFrame(rows).set_index("TP-GNN version").T
    V.columns = ["v1 (median coherence)", "v2 (abs. head, median coh.)", "v3 reported (mean coherence)"]
    V.index.name = "Quantity"
    V.fillna("–").reset_index().to_csv(OUT / "T_versions.csv", index=False)
    SUM["versions"] = rows


# ============================================================== scheduling
def sched():
    for site, lab in SITES.items():
        J = json.loads((RES / site / "schedule_results.json").read_text())
        res = pd.DataFrame(J["results"]); ctx = J["ctx"]
        SUM.setdefault("sched_ctx", {})[site] = ctx
        qs = json.loads((RES / site / "qstar.json").read_text())
        SUM.setdefault("qstar", {})[site] = qs
        main = res[res.gamma == 0.6]
        racs = f"RACS (TP-GNN, q={qs['q']})"
        order = ["Uncontrolled", "Round-robin", "EDF", "LLF", "MPC-myopic"] + \
                [f"MPC+{m} (q={qs['q']})" for m in BASE] + [racs, "Oracle (perfect info)"]
        T = main.set_index("method").loc[[o for o in order if o in set(main.method)]]
        SUM.setdefault("sched", {})[site] = T.reset_index().to_dict("records")
        SUM.setdefault("schedmap", {})[site] = {r["method"]: r for r in T.reset_index().to_dict("records")}
        tab = pd.DataFrame({"Method": T.index, "Energy served (%)": T.energy_served_pct.map("{:.2f}".format),
                            "Unmet (kWh)": T.unmet_kWh.map("{:.1f}".format),
                            "Peak (kW)": T.peak_kW.map("{:.1f}".format), "Peak / R (%)": T.peak_pct_rating.map("{:.1f}".format),
                            "Mean daily peak (kW)": T.mean_daily_peak_kW.map("{:.2f}".format),
                            "Overload (h)": T.overload_hours.map("{:.2f}".format),
                            "Max hot-spot (°C)": T.hotspot_max_C.map("{:.1f}".format),
                            "LoL (h)": T.LoL_hours.map("{:.3f}".format), "LP time (ms)": T.lp_ms_mean.map("{:.1f}".format)})
        cmp = tab[~tab.Method.str.startswith("Oracle")].copy()
        cmp = bold_best(cmp, ["Mean daily peak (kW)", "Peak (kW)", "LoL (h)", "Max hot-spot (°C)"])
        pd.concat([cmp, tab[tab.Method.str.startswith("Oracle")]]).to_csv(OUT / f"T_sched_{site}.csv", index=False)
        rows = []
        def addrow(label, q, nm):
            r = main[main.method == nm]
            if len(r):
                r = r.iloc[0]
                rows.append({"Forecaster in the loop": label, "q": q, "Mean daily peak (kW)": f"{r.mean_daily_peak_kW:.2f}",
                             "Peak (kW)": f"{r.peak_kW:.1f}", "Energy served (%)": f"{r.energy_served_pct:.2f}",
                             "Max hot-spot (°C)": f"{r.hotspot_max_C:.1f}", "LoL (h)": f"{r.LoL_hours:.3f}"})
        addrow("none (MPC-myopic)", "–", "MPC-myopic")
        for m in BASE:
            for q in sorted({"0.5", qs["q"]}):
                addrow(m, q, f"MPC+{m} (q={q})")
        for q in ["0.5", "0.75", "0.9", "0.95"]:
            addrow("TP-GNN (RACS)", q, f"RACS (TP-GNN, q={q})")
        addrow("TP-GNN w/o CQR", qs["q"], f"RACS (TP-GNN w/o CQR, q={qs['q']})")
        addrow("perfect information (Oracle)", "–", "Oracle (perfect info)")
        pd.DataFrame(rows).to_csv(OUT / f"T_loop_{site}.csv", index=False)
        SUM.setdefault("loop", {})[site] = rows
        gm = ["Uncontrolled", "EDF", "LLF", "MPC-myopic", f"MPC+GWNet-Q (q={qs['q']})", racs, "Oracle (perfect info)"]
        sub = res[res.method.isin(gm)]
        G = sub.pivot_table(index="method", columns="gamma", values="mean_daily_peak_kW").loc[gm]
        L = sub.pivot_table(index="method", columns="gamma", values="LoL_hours").loc[gm]
        E = sub.pivot_table(index="method", columns="gamma", values="energy_served_pct").loc[gm]
        Rk = res.groupby("gamma").R_kW.first()
        rows = []
        for m in gm:
            r = {"Method": m}
            for g in sorted(res.gamma.unique()):
                r[f"γ={g} (R={Rk[g]:.0f} kW)"] = f"{G.loc[m, g]:.1f} / {L.loc[m, g]:.3f} / {E.loc[m, g]:.2f}"
            rows.append(r)
        pd.DataFrame(rows).to_csv(OUT / f"T_gamma_{site}.csv", index=False)
        SUM.setdefault("gamma", {})[site] = {"peak": {str(g): G[g].to_dict() for g in G.columns},
                                              "lol": {str(g): L[g].to_dict() for g in L.columns},
                                              "served": {str(g): E[g].to_dict() for g in E.columns},
                                              "R": {str(g): float(Rk[g]) for g in Rk.index}}
    sched_figures()


def sched_figures():
    import schedule as S
    show = ["Uncontrolled", "EDF", "MPC-myopic", "RACS", "Oracle (perfect info)"]
    cols = {"Uncontrolled": "#616161", "EDF": "#fb8c00", "MPC-myopic": "#1e88e5", "RACS": "#d32f2f", "Oracle (perfect info)": "#43a047"}
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5))
    fig3, ax3 = plt.subplots(2, 1, figsize=(12, 6))
    for k, site in enumerate(SITES):
        qs = SUM["qstar"][site]["q"]; R = 0.6 * SUM["sched_ctx"][site]["unc_train_peak"]
        P = {}
        for m in show:
            nm = f"RACS (TP-GNN, q={qs})" if m == "RACS" else m
            P[m] = np.load(RES / site / "sched" / f"P_{nm.replace(' ', '_').replace('/', '')}_g0.6.npy")
        day = int(np.argmax(P["Uncontrolled"].reshape(-1, 96).max(1)))
        sl = slice(day * 96 + 20, day * 96 + 96)
        x = np.arange(sl.start, sl.stop) % 96 / 4
        for m in show:
            ax[k].plot(x, P[m][sl], color=cols[m], lw=2 if m == "RACS" else 1.2, label=m if m != "RACS" else f"RACS (TP-GNN, q={qs})")
        ax[k].axhline(R, color="k", ls="--", lw=1, label=f"rating R = {R:.0f} kW")
        dstr = (pd.Timestamp("2019-11-01") + pd.Timedelta(days=day)).strftime("%a %d %b %Y")
        ax[k].set_title(f"{SITES[site]}: transformer loading on the busiest uncontrolled test day ({dstr}), γ = 0.6")
        ax[k].set_xlabel("hour of day"); ax[k].set_ylabel("kW"); ax[k].legend(fontsize=7, ncol=3)
        SUM.setdefault("busy_day", {})[site] = dstr
        T = len(P["Uncontrolled"])
        w = pd.read_csv(ROOT / "data" / "weather.csv", parse_dates=["time"]).set_index("time")["temp"]
        w = w[~w.index.duplicated()]
        amb = w.reindex(pd.date_range("2019-11-01", periods=T, freq="15min")).interpolate().bfill().ffill().values
        d0 = max(0, day - 3) * 96; ws = slice(d0, d0 + 7 * 96)
        for m in show:
            hs, _ = S.thermal(P[m], R, amb)
            ax3[k].plot(np.arange(ws.stop - ws.start) / 96, hs[ws], color=cols[m], lw=2 if m == "RACS" else 1.1,
                        label=m if m != "RACS" else f"RACS (TP-GNN, q={qs})")
        ax3[k].plot(np.arange(ws.stop - ws.start) / 96, amb[ws], color="#90a4ae", ls=":", label="ambient")
        ax3[k].set_title(f"{SITES[site]}: winding hot-spot temperature (IEC 60076-7 model), 7 days around {dstr}")
        ax3[k].set_xlabel("day"); ax3[k].set_ylabel("°C"); ax3[k].legend(fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(OUT / "Fig8_day_profiles.png")
    fig3.tight_layout(); fig3.savefig(OUT / "Fig9_hotspot.png"); plt.close("all")
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))
    for k, site in enumerate(SITES):
        T = pd.DataFrame(SUM["sched"][site]).set_index("method")
        names = list(T.index)
        c = ["#d32f2f" if n.startswith("RACS") else ("#43a047" if n.startswith("Oracle") else "#90a4ae") for n in names]
        for j, key in enumerate(["mean_daily_peak_kW", "LoL_hours"]):
            ax[k, j].bar(range(len(names)), T[key], color=c)
            ax[k, j].set_xticks(range(len(names))); ax[k, j].set_xticklabels(names, rotation=60, ha="right", fontsize=6.5)
            ax[k, j].set_title(f"{SITES[site]}: " + ("mean daily peak (kW)" if j == 0 else "transformer loss of life over test period (h, log scale)"))
            if j == 1:
                ax[k, j].set_yscale("log")
    plt.tight_layout(); plt.savefig(OUT / "Fig10_sched_bars.png"); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for k, site in enumerate(SITES):
        G = SUM["gamma"][site]["peak"]
        gs = sorted(G.keys(), key=float)
        for m in G[gs[0]].keys():
            ax[k].plot([float(g) for g in gs], [G[g][m] for g in gs], "o-", lw=2.2 if m.startswith("RACS") else 1.1, label=m,
                       color="#d32f2f" if m.startswith("RACS") else None)
        ax[k].set_xlabel("γ (rating R = γ × training-period uncontrolled peak)"); ax[k].set_ylabel("mean daily peak (kW)")
        ax[k].set_title(f"{SITES[site]}: sensitivity to transformer headroom"); ax[k].legend(fontsize=6.5)
    plt.savefig(OUT / "Fig11_gamma.png"); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for k, site in enumerate(SITES):
        for per, f, mk in [("validation (selection)", "schedule_results_val.json", "s--"), ("test", "schedule_results.json", "o-")]:
            J = pd.DataFrame(json.loads((RES / site / f).read_text())["results"])
            J = J[(J.gamma == 0.6) & J.method.str.match(r"RACS \(TP-GNN, q=")]
            J["q"] = J.method.str.extract(r"q=([\d.]+)")[0].astype(float)
            J = J.sort_values("q")
            ax[k].plot(J.q, J.mean_daily_peak_kW, mk, label=per)
        ax[k].axvline(float(SUM["qstar"][site]["q"]), color="#d32f2f", ls=":", label="selected τ*")
        ax[k].set_xlabel("risk level τ of the arriving-energy forecast"); ax[k].set_ylabel("mean daily peak (kW)")
        ax[k].set_title(SITES[site]); ax[k].legend(fontsize=7)
    plt.savefig(OUT / "Fig13_qsweep.png"); plt.close()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "code"))
    hyper_table()
    dataset_assets()
    forecast_tables()
    forecast_figures()
    ablation()
    cost_table()
    versions()
    sched()
    (OUT / "summary.json").write_text(json.dumps(SUM, indent=1, default=str), encoding="utf8")
    print("assets written to", OUT)
