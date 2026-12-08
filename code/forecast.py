"""Train and evaluate all probabilistic forecasters on one site.

python code/forecast.py --site caltech --models all --seeds 0 1 2 [--epochs 30] [--smoke]

Outputs (results/<site>/):
  metrics_<model>_s<seed>.json   node- and transformer-level metrics on the test period
  aggfc_<model>_s<seed>.npz      transformer-level test forecasts [origins, H, C, Q] (kW / kWh) for scheduling
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from models import REGISTRY, pinball

ROOT = Path(__file__).resolve().parent.parent
QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], np.float32)
PAIRS = [(0, 6, 0.90), (1, 5, 0.80), (2, 4, 0.50)]          # symmetric central intervals
L, H = 168, 24
LAM_AGG, LAM_COH = 1.0, 0.2


def load(site):
    d = np.load(ROOT / "data" / f"prep_{site}.npz", allow_pickle=True)
    time_ = d["time"].astype("datetime64[h]")
    tr = int((time_ < np.datetime64(str(d["train_end"]))).sum())
    va = int((time_ < np.datetime64(str(d["val_end"]))).sum())
    X = d["X"].astype(np.float32)                              # [T, N, 2]
    Xa = X.sum(1)                                              # [T, 2]  transformer-level series
    sc_n = np.percentile(X[:tr].reshape(-1, 2)[X[:tr].reshape(-1, 2).max(1) > 0], 99, axis=0).astype(np.float32)
    sc_a = np.percentile(Xa[:tr], 99, axis=0).astype(np.float32)
    exo = np.concatenate([d["cal"], ((d["temp"] - 20) / 10)[:, None]], 1).astype(np.float32)
    return dict(X=X, Xa=Xa, sc_n=sc_n, sc_a=sc_a, exo=exo, cal=d["cal"].astype(np.float32), tr=tr, va=va,
                A_phys=d["A_phys"], A_corr=d["A_corr"], T=len(X), time=time_)


def origins(D, split):
    lo, hi = {"train": (L, D["tr"] - H), "val": (D["tr"], D["va"] - H), "test": (D["va"], D["T"] - H)}[split]
    return np.arange(lo, hi + 1)


class Batcher:
    def __init__(self, D, dev):
        self.Xn = torch.tensor(D["X"] / D["sc_n"], device=dev)
        self.Xa = torch.tensor(D["Xa"] / D["sc_a"], device=dev)
        self.exo = torch.tensor(D["exo"], device=dev)
        self.cal = torch.tensor(D["cal"], device=dev)
        self.ar = torch.arange(L, device=dev)
        self.hr = torch.arange(H, device=dev)

    def __call__(self, t):
        t = torch.as_tensor(t, device=self.Xn.device)
        ii = t[:, None] - L + self.ar                              # [B, L]
        oo = t[:, None] + self.hr                                  # [B, H]
        N = self.Xn.shape[1]
        ex = self.exo[ii]                                          # [B, L, Fe]
        xn = torch.cat([self.Xn[ii], ex[:, :, None].expand(-1, -1, N, -1)], -1)
        xa = torch.cat([self.Xa[ii], ex], -1)
        return xn, xa, self.cal[oo], self.Xn[oo].permute(0, 2, 1, 3), self.Xa[oo]


def predict(model, bat, ts, bs=128):
    model.eval()
    qn, qa = [], []
    with torch.no_grad():
        for i in range(0, len(ts), bs):
            xn, xa, fc, _, _ = bat(ts[i:i + bs])
            a, b = model(xn, xa, fc)
            qn.append(a.float().cpu()); qa.append(b.float().cpu())
    return torch.cat(qn).numpy(), torch.cat(qa).numpy()


def targets(D, ts):
    oo = ts[:, None] + np.arange(H)
    return D["X"][oo].transpose(0, 2, 1, 3), D["Xa"][oo]         # [O, N, H, C], [O, H, C]


def fix(q):
    return np.sort(np.maximum(q, 0), -1)


def cqr(qv, yv, qt):
    """Conformalised quantile regression (Romano et al.) per horizon and channel, pooled over origins (and nodes)."""
    qt = qt.copy()
    ax = tuple(range(qv.ndim - 3))                                 # pool all leading axes, keep (H, C)
    for lo, hi, cov in PAIRS:
        s = np.maximum(qv[..., lo] - yv, yv - qv[..., hi])
        n = np.prod([s.shape[a] for a in ax])
        k = min(1.0, np.ceil((n + 1) * cov) / n)
        adj = np.quantile(s, k, axis=ax)
        qt[..., lo] -= adj
        qt[..., hi] += adj
    return fix(qt)


def metrics(q, y):
    """q [..., Q] in original units, y [...]. Returns dict per channel-agnostic flattening done by caller."""
    med = q[..., 3]
    e = y - med
    d = y[..., None] - q
    ql = np.maximum(QS * d, (QS - 1) * d).mean(-1)
    out = {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
           "CRPS": float(2 * ql.mean())}
    rng = float(y.max() - y.min()) or 1.0
    for lo, hi, cov in PAIRS[:2]:
        l, u = q[..., lo], q[..., hi]
        a = 1 - cov
        tag = int(cov * 100)
        out[f"PICP{tag}"] = float(((y >= l) & (y <= u)).mean())
        out[f"PINAW{tag}"] = float((u - l).mean() / rng)
        w = (u - l) + (2 / a) * (l - y) * (y < l) + (2 / a) * (y - u) * (y > u)
        out[f"Winkler{tag}"] = float(w.mean())
    return out


def evaluate(qn, qa, yn, ya):
    res = {}
    for c, name in enumerate(["load", "arrE"]):
        res[f"agg_{name}"] = metrics(qa[:, :, c], ya[:, :, c])
        if qn is not None:
            res[f"node_{name}"] = metrics(qn[:, :, :, c], yn[:, :, :, c])
    return res


def train_neural(name, D, seed, dev, epochs, smoke=False):
    torch.manual_seed(seed); np.random.seed(seed)
    N, Fe = D["X"].shape[1], D["exo"].shape[1]
    kw = dict(N=N, F=2 + Fe, Fa=2 + Fe, Fc=D["cal"].shape[1], L=L, H=H, C=2, Q=len(QS),
              A_phys=torch.tensor(D["A_phys"]), A_corr=torch.tensor(D["A_corr"]))
    model = REGISTRY[name](**kw).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    bat = Batcher(D, dev)
    qs = torch.tensor(QS, device=dev)
    _b = np.concatenate([[0.0], (QS[1:] + QS[:-1]) / 2, [1.0]])
    QW = torch.tensor(np.diff(_b), dtype=torch.float32, device=dev)   # quantile-midpoint weights: mean = sum_j QW_j q_j
    sc_a = torch.tensor(D["sc_a"], device=dev); sc_n = torch.tensor(D["sc_n"], device=dev)
    tr, va = origins(D, "train"), origins(D, "val")
    if smoke:
        tr, va = tr[:256], va[:128]
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    coh = name.startswith("TP-GNN") and "coherence" not in name
    best, bad, state, hist = 1e9, 0, None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        tl = []
        for i in range(0, len(perm), 64):
            xn, xa, fc, yn, ya = bat(perm[i:i + 64])
            qn, qa = model(xn, xa, fc)
            loss = pinball(qn, yn, qs) + LAM_AGG * pinball(qa, ya, qs)
            if coh:   # transformer-level mean should equal the sum of node means (in kW); means are additive,
                      # medians are not (most EVSE-hours are zero, so the sum of node medians is ~0)
                mn, ma = (qn * QW).sum(-1), (qa * QW).sum(-1)
                s = (mn * sc_n).sum(1) / sc_a
                loss = loss + LAM_COH * (s - ma).abs().mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl.append(loss.item())
        sched.step()
        qn, qa = predict(model, bat, va)
        yn, ya = bat(va)[3].cpu().numpy(), bat(va)[4].cpu().numpy()
        vl = float(np.mean([np.maximum(QS * (ya[..., None] - qa), (QS - 1) * (ya[..., None] - qa)).mean(),
                            np.maximum(QS * (yn[..., None] - qn), (QS - 1) * (yn[..., None] - qn)).mean()]))
        hist.append((float(np.mean(tl)), vl))
        if vl < best - 1e-5:
            best, bad = vl, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(state)
    info = dict(params=nparam, epochs=len(hist), train_sec=time.time() - t0, hist=hist)
    out = {}
    for split in ["val", "test"]:
        ts = origins(D, split)
        qn, qa = predict(model, bat, ts)
        out[split] = (qn * D["sc_n"][None, None, None, :, None], qa * D["sc_a"][None, None, :, None])
    t1 = time.time(); predict(model, bat, origins(D, "test")[:512]); info["infer_ms_per_origin"] = (time.time() - t1) / 512 * 1e3
    if name == "TP-GNN":
        xn, xa, fc, _, _ = bat(origins(D, "test")[:512])
        with torch.no_grad():
            model.eval(); model(xn, xa, fc)
        info["relation_gates_mean"] = model.last_gates.mean(0).cpu().numpy().tolist()
    return out, info


def snaive(D):
    """Weekly seasonal naive; quantiles = point + empirical residual quantiles (per horizon) from training data."""
    out = {}
    tr = origins(D, "train")[::3]
    def point(ts, X):
        oo = ts[:, None] + np.arange(H)
        return X[oo - 168]
    rn = targets(D, tr)[0] - point(tr, D["X"]).transpose(0, 2, 1, 3)
    ra = D["Xa"][tr[:, None] + np.arange(H)] - point(tr, D["Xa"])
    qrn = np.quantile(rn, QS, axis=(0, 1)).transpose(1, 2, 0)      # [H, C, Q]
    qra = np.quantile(ra, QS, axis=0).transpose(1, 2, 0)
    for split in ["val", "test"]:
        ts = origins(D, split)
        pn = point(ts, D["X"]).transpose(0, 2, 1, 3)[..., None] + qrn
        pa = point(ts, D["Xa"])[..., None] + qra
        out[split] = (fix(pn), fix(pa))
    return out


def lightgbm_q(D, smoke=False):
    """Direct multi-horizon LightGBM quantile regression on the transformer-level series (one model per channel and
    quantile, horizon as a feature)."""
    import lightgbm as lgb
    def feats(ts):
        rows = []
        for h in range(H):
            t = ts + h
            f = [D["Xa"][ts[:, None] - np.arange(1, 25)].reshape(len(ts), -1),       # last 24 h, both channels
                 D["Xa"][t - 24], D["Xa"][t - 48], D["Xa"][t - 168], D["Xa"][t - 336],
                 D["cal"][t], D["exo"][ts - 1, -1:], np.full((len(ts), 1), h)]
            rows.append(np.concatenate(f, 1))
        return np.stack(rows, 1)                                   # [O, H, F]
    tr = origins(D, "train")
    if smoke:
        tr = tr[:300]
    Ftr = feats(tr).reshape(-1, feats(tr[:1]).shape[-1])
    Ytr = D["Xa"][tr[:, None] + np.arange(H)].reshape(-1, 2)
    out = {}
    Fs = {s: feats(origins(D, s)) for s in ["val", "test"]}
    preds = {s: np.zeros(Fs[s].shape[:2] + (2, len(QS)), np.float32) for s in Fs}
    for c in range(2):
        for k, q in enumerate(QS):
            m = lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_estimators=60 if smoke else 400,
                                  learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, verbose=-1)
            m.fit(Ftr, Ytr[:, c])
            for s in Fs:
                preds[s][:, :, c, k] = m.predict(Fs[s].reshape(-1, Fs[s].shape[-1])).reshape(Fs[s].shape[:2])
    for s in Fs:
        out[s] = (None, fix(preds[s]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="caltech")
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = load(a.site)
    outdir = ROOT / "results" / a.site
    outdir.mkdir(parents=True, exist_ok=True)
    names = (["SNaive", "LightGBM-Q"] + list(REGISTRY)) if a.models == ["all"] else a.models
    yv_n, yv_a = targets(D, origins(D, "val"))
    yt_n, yt_a = targets(D, origins(D, "test"))
    for name in names:
        for seed in (a.seeds if name in REGISTRY else [0]):
            t0 = time.time()
            if name == "SNaive":
                out, info = snaive(D), {}
            elif name == "LightGBM-Q":
                out, info = lightgbm_q(D, a.smoke), {}
            else:
                out, info = train_neural(name, D, seed, dev, 2 if a.smoke else a.epochs, a.smoke)
            info["wall_sec"] = time.time() - t0
            variants = {name: out["test"]}
            vals = {name: out["val"][1]}
            if name == "TP-GNN":   # conformal calibration is part of the proposed method; raw kept as an ablation
                variants["TP-GNN w/o CQR"] = (fix(out["test"][0]), fix(out["test"][1]))
                vals["TP-GNN w/o CQR"] = fix(out["val"][1])
                variants["TP-GNN"] = (cqr(out["val"][0], yv_n, out["test"][0]), cqr(out["val"][1], yv_a, out["test"][1]))
                vals["TP-GNN"] = cqr(out["val"][1], yv_a, out["val"][1])
            for vname, qv in vals.items():       # validation-period forecasts, used only to select the risk level q
                fn = vname.replace(" ", "_").replace("/", "")
                np.savez_compressed(outdir / f"aggfcval_{fn}_s{seed}.npz", q=qv.astype(np.float32), t=origins(D, "val"))
            for vname, (qn, qa) in variants.items():
                res = evaluate(qn, qa, yt_n, yt_a)
                res["info"] = info
                fn = vname.replace(" ", "_").replace("/", "")
                (outdir / f"metrics_{fn}_s{seed}.json").write_text(json.dumps(res, indent=1))
                np.savez_compressed(outdir / f"aggfc_{fn}_s{seed}.npz", q=qa.astype(np.float32),
                                    t=origins(D, "test"), y=yt_a.astype(np.float32))
                print(f"[{a.site}] {vname:24s} s{seed} aggLoad MAE={res['agg_load']['MAE']:.2f} "
                      f"CRPS={res['agg_load']['CRPS']:.2f} PICP90={res['agg_load']['PICP90']:.3f} | "
                      f"aggArrE CRPS={res['agg_arrE']['CRPS']:.2f} ({info.get('wall_sec', 0):.0f}s)", flush=True)


if __name__ == "__main__":
    main()
