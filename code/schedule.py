"""Transformer-protective smart charging on the real ACN test-period sessions (2019-11-01 .. 2020-02-29).

python code/schedule.py --site caltech --jobs 8 [--days 3]

Policies
  UNC          uncontrolled (every EV at its EVSE maximum from plug-in until its energy is delivered)
  RR           equal-share (round-robin) water-filling, capped at the transformer limit R
  EDF / LLF    earliest-deadline-first / least-laxity-first greedy, capped at R
  MPC-myopic   rolling peak-minimising LP over the EVs already plugged in (acnportal-style adaptive scheduling)
  MPC+<model>  same LP plus forecast-driven *virtual EVs* that reserve capacity for not-yet-arrived demand
               (quantile q of the model's transformer-level arriving-energy forecast)
  RACS (TP-GNN, q=0.9)  the proposed risk-aware constrained scheduler
  Oracle       same LP with perfect knowledge of the next 24 h of real arrivals (bound, not a competitor)
Transformer: rating R = gamma * (max uncontrolled 15-min load of the training period); thermal state from the
IEC 60076-7 / IEEE C57.91 exponential hot-spot model driven by real hourly ambient temperature.
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
DT = 0.25                      # h (15 min)
VMAX = 6.656                   # kW, 32 A x 208 V
TEST0, TEST1, TRAIN1 = "2019-11-01", "2020-03-01", "2019-09-01"
HMAX = 64                      # LP horizon, slots (16 h)
W_UNMET, C_PEAK, EPS = 10.0, 1.0, 1e-6
KNEE, C_THERM = 0.5, 0.2          # convex (piecewise-linear) thermal penalty on loading above KNEE*R
GAMMAS = [0.5, 0.6, 0.7, 0.8]
MAIN_GAMMA = 0.6
# IEC 60076-7 (2018) ONAN distribution transformer thermal parameters
TH = dict(d_or=55.0, R=5.0, x=0.8, y=1.6, H=1.1, gr=23.0, tau_o=180.0, tau_w=4.0)


def load_sessions(site, t0, t1):
    s = pd.read_csv(ROOT / "data" / f"sessions_{site}.csv",
                    parse_dates=["connectionTime", "disconnectTime", "chargeEnd"])
    s = s[(s.connectionTime >= t0) & (s.connectionTime < t1)].copy()
    base = pd.Timestamp(t0)
    a = np.ceil((s.connectionTime - base) / pd.Timedelta("15min")).astype(int).values
    d = np.floor((s.disconnectTime - base) / pd.Timedelta("15min")).astype(int).values
    ok = d > a
    e = np.minimum(s.kWhDelivered.values, VMAX * DT * (d - a))
    return dict(a=a[ok], d=d[ok], e=e[ok], dropped=int((~ok).sum()), n=len(s))


def uncontrolled_profile(S, T):
    P = np.zeros(T)
    for a, d, e in zip(S["a"], S["d"], S["e"]):
        k = a
        while e > 1e-9 and k < min(d, T):
            q = min(VMAX * DT, e); P[k] += q / DT; e -= q; k += 1
    return P


def thermal(P, Rk, amb):
    """Hot-spot temperature [degC] and IEEE C57.91 aging acceleration per 15-min slot."""
    K = P / Rk
    do_u = TH["d_or"] * ((K ** 2 * TH["R"] + 1) / (TH["R"] + 1)) ** TH["x"]
    dh_u = TH["H"] * TH["gr"] * K ** TH["y"]
    ao, aw = np.exp(-15 / TH["tau_o"]), np.exp(-15 / TH["tau_w"])
    do, dh = do_u[0], dh_u[0]
    hs = np.zeros_like(P)
    for k in range(len(P)):
        do = do_u[k] + (do - do_u[k]) * ao
        dh = dh_u[k] + (dh - dh_u[k]) * aw
        hs[k] = amb[k] + do + dh
    faa = np.exp(15000 / 383 - 15000 / (hs + 273))
    return hs, faa


# ----------------------------------------------------------------------------- policies
def greedy(order_key, act, e, d, t, R):
    r = np.zeros(len(act))
    cap = R
    for j in np.argsort(order_key):
        i = act[j]
        r[j] = min(VMAX, e[i] / DT, cap)
        cap -= r[j]
        if cap <= 1e-9:
            break
    return r


def equal_share(act, e, R):
    need = np.minimum(VMAX, e[act] / DT)
    r = np.zeros(len(act)); cap = R; free = np.ones(len(act), bool)
    while cap > 1e-9 and free.any():
        share = cap / free.sum()
        add = np.minimum(share, need - r) * free
        r += add; cap -= add.sum()
        free &= (need - r) > 1e-9
    return r


def solve_lp(act, e, d, t, R, peak_so_far, virt):
    """Rolling peak-minimising LP. virt = list of (start_offset, end_offset, energy, rmax)."""
    K = int(min(HMAX, max([d[i] - t for i in act] + [v[1] for v in virt] + [1])))
    cols, lo_hi, cost = [], [], []
    eq_rows, eq_b = [], []
    nv = 0
    # real EVs
    for i in act:
        n = min(d[i] - t, K)
        idx = np.arange(nv, nv + n)
        cols.append((idx, np.arange(n)))
        cost += list(EPS * np.arange(n))
        lo_hi += [(0, VMAX)] * n
        eq_rows.append(idx); eq_b.append(e[i])
        nv += n
    # virtual EVs
    for (s0, s1, E, rm) in virt:
        s0, s1 = max(0, s0), min(K, s1)
        if s1 <= s0 or E <= 1e-6:
            continue
        n = s1 - s0
        idx = np.arange(nv, nv + n)
        cols.append((idx, np.arange(s0, s1)))
        cost += list(EPS * np.arange(s0, s1))
        lo_hi += [(0, rm)] * n
        eq_rows.append(idx); eq_b.append(E)
        nv += n
    nr = nv
    m = len(eq_rows)
    u0 = nv; nv += m                      # unmet energy slack per (real or virtual) EV
    day = ((t % 96) + np.arange(K)) // 96  # calendar day of every horizon slot (0 = today)
    nd = int(day.max()) + 1
    z0 = nv; nv += nd                     # one peak variable per calendar day in the horizon
    s0_ = nv; nv += K                     # loading above the thermal knee KNEE*R, per slot
    cost = np.r_[cost, np.full(m, W_UNMET), np.full(nd, C_PEAK), np.full(K, C_THERM * DT)]
    bounds = lo_hi + [(0, None)] * m + [(peak_so_far, None)] + [(0, None)] * (nd - 1) + [(0, None)] * K
    # equality: sum_k r*DT + u = e
    ri = np.concatenate([np.full(len(ix), k) for k, ix in enumerate(eq_rows)] + [np.arange(m)])
    ci = np.concatenate(eq_rows + [u0 + np.arange(m)])
    vv = np.r_[np.full(nr, DT), np.ones(m)]
    Aeq = sp.csr_matrix((vv, (ri, ci)), shape=(m, nv))
    # inequality per slot k:  P_k <= R ;  P_k - z_day(k) <= 0 ;  P_k - s_k <= KNEE*R
    vi = np.concatenate([ix for ix, _ in cols]); sl = np.concatenate([s for _, s in cols])
    A1 = sp.csr_matrix((np.ones(len(vi)), (sl, vi)), shape=(K, nv))
    kk = np.arange(K)
    A2 = A1 - sp.csr_matrix((np.ones(K), (kk, z0 + day)), shape=(K, nv))
    A3 = A1 - sp.csr_matrix((np.ones(K), (kk, s0_ + kk)), shape=(K, nv))
    Aub = sp.vstack([A1, A2, A3]).tocsr()
    bub = np.r_[np.full(K, R), np.zeros(K), np.full(K, KNEE * R)]
    res = linprog(cost, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=np.array(eq_b), bounds=bounds, method="highs")
    x = res.x
    r = np.zeros(len(act))
    for j in range(len(act)):
        ix, s = cols[j]
        r[j] = x[ix[0]] if s[0] == 0 else 0.0
    return r


def simulate(S, T, R, policy, fc=None, q_idx=5, dwell_slots=16, mean_kwh=8.0, day_slots=96):
    a, d = S["a"], S["d"]
    e = S["e"].copy()
    P = np.zeros(T)
    order = np.argsort(a)
    ptr = 0
    active = []
    peak_day = 0.0
    solve_t = []
    for t in range(T):
        if t % day_slots == 0:
            peak_day = 0.0
        while ptr < len(order) and a[order[ptr]] <= t:
            active.append(order[ptr]); ptr += 1
        active = [i for i in active if d[i] > t and e[i] > 1e-6]
        if not active:
            continue
        act = np.array(active)
        if policy == "UNC":
            r = np.minimum(VMAX, e[act] / DT)
        elif policy == "RR":
            r = equal_share(act, e, R)
        elif policy == "EDF":
            r = greedy(d[act], act, e, d, t, R)
        elif policy == "LLF":
            r = greedy((d[act] - t) * DT - e[act] / VMAX, act, e, d, t, R)
        else:
            virt = []
            if policy == "ORACLE":
                fut = np.where((a > t) & (a < t + HMAX))[0]
                virt = [(a[i] - t, d[i] - t, S["e"][i], VMAX) for i in fut]
            elif policy == "MPC-F":
                h = min(t // 4, len(fc) - 1)                   # forecast issued at the top of this hour
                q = fc[h, :, 1, q_idx]                            # arriving energy, kWh per future hour
                frac = 1 - (t % 4) / 4
                for k in range(0, 24):
                    E = q[k] * (frac if k == 0 else 1.0)
                    s0 = (h + k) * 4 - t if k > 0 else 1
                    virt.append((s0, s0 + dwell_slots, E, max(VMAX, VMAX * np.ceil(E / mean_kwh))))
            t1 = time.perf_counter()
            r = solve_lp(act, e, d, t, R, peak_day, virt)
            solve_t.append(time.perf_counter() - t1)
            r = np.minimum(np.maximum(r, 0), np.minimum(VMAX, e[act] / DT))
        e[act] -= r * DT
        P[t] = r.sum()
        peak_day = max(peak_day, P[t])
    return P, S["e"] - e, solve_t


def summarise(P, delivered, S, R, amb, solve_t):
    hs, faa = thermal(P, R, amb)
    req = S["e"].sum()
    daily = P.reshape(-1, 96)
    act_days = daily.max(1) > 0
    return dict(
        energy_req_kWh=float(req), energy_del_kWh=float(delivered.sum()),
        energy_served_pct=float(100 * delivered.sum() / req),
        unmet_kWh=float(req - delivered.sum()),
        sessions_fully_served_pct=float(100 * np.mean(delivered >= 0.99 * S["e"])),
        peak_kW=float(P.max()), peak_pct_rating=float(100 * P.max() / R),
        mean_daily_peak_kW=float(daily.max(1)[act_days].mean()),
        overload_hours=float((P > R + 1e-6).sum() * DT),
        overload_energy_kWh=float(np.maximum(P - R, 0).sum() * DT),
        load_factor=float(daily.mean(1)[act_days].mean() / daily.max(1)[act_days].mean()),
        hotspot_max_C=float(hs.max()), hotspot_mean_daily_max_C=float(hs.reshape(-1, 96).max(1).mean()),
        hours_hotspot_gt110=float((hs > 110).sum() * DT), hours_hotspot_gt120=float((hs > 120).sum() * DT),
        F_EQA=float(faa.mean()), LoL_hours=float(faa.sum() * DT),
        lp_ms_mean=float(1e3 * np.mean(solve_t)) if solve_t else 0.0,
        lp_ms_p95=float(1e3 * np.percentile(solve_t, 95)) if solve_t else 0.0)


def run_job(job):
    site, gamma, name, policy, model, q_idx, days = job
    sfx = "" if PERIOD == "test" else "val"
    ctx = CTX[site]
    T = ctx["T"] if days is None else days * 96
    R = gamma * ctx["unc_train_peak"]
    fc = None
    if model is not None:
        fc = np.load(ROOT / "results" / site / f"aggfc{sfx}_{model}_s0.npz")["q"]
        fc = np.sort(np.maximum(fc, 0), -1)
    S = ctx["S"]
    if days is not None:
        m = S["a"] < T
        S = {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in S.items()}
    t0 = time.time()
    P, deliv, st = simulate(S, T, R, policy, fc, q_idx, ctx["dwell_slots"], ctx["mean_kwh"])
    out = summarise(P, deliv, S, R, ctx["amb"][:T], st)
    out.update(site=site, gamma=gamma, R_kW=R, method=name, wall_sec=time.time() - t0)
    np.save(ROOT / "results" / site / "sched" / f"P{sfx}_{name.replace(' ', '_').replace('/', '')}_g{gamma}.npy", P.astype(np.float32))
    print(f"[{site} g={gamma}] {name:28s} served={out['energy_served_pct']:.2f}% peak={out['peak_kW']:.1f}/{R:.1f} "
          f"ovl_h={out['overload_hours']:.1f} HSmax={out['hotspot_max_C']:.1f} LoL={out['LoL_hours']:.1f} "
          f"lp={out['lp_ms_mean']:.1f}ms", flush=True)
    return out


CTX = {}
PERIOD = "test"
QNAMES = {3: "0.5", 4: "0.75", 5: "0.9", 6: "0.95"}


def build_ctx(site):
    T0, T1 = (TEST0, TEST1) if PERIOD == "test" else (TRAIN1, TEST0)
    tr = load_sessions(site, "2018-11-01", TRAIN1)
    Ttr = int((pd.Timestamp(TRAIN1) - pd.Timestamp("2018-11-01")) / pd.Timedelta("15min"))
    unc_tr = uncontrolled_profile(tr, Ttr)
    S = load_sessions(site, T0, T1)
    T = int((pd.Timestamp(T1) - pd.Timestamp(T0)) / pd.Timedelta("15min"))
    w = pd.read_csv(ROOT / "data" / "weather.csv", parse_dates=["time"]).set_index("time")["temp"]
    w = w[~w.index.duplicated()]
    amb = w.reindex(pd.date_range(T0, periods=T, freq="15min")).interpolate().bfill().ffill().values
    return dict(S=S, T=T, amb=amb, unc_train_peak=float(unc_tr.max()),
                dwell_slots=int(round(np.median(tr["d"] - tr["a"]))), mean_kwh=float(tr["e"].mean()),
                n_test_sessions=len(S["e"]), dropped=S["dropped"])


def init(sites, period="test"):
    global PERIOD
    PERIOD = period
    for s in sites:
        CTX[s] = build_ctx(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", nargs="+", default=["caltech", "jpl"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--period", default="test", choices=["test", "val"])
    a = ap.parse_args()
    init(a.site, a.period)
    FCS = ["SNaive", "LightGBM-Q", "LSTM-Q", "TCN-Q", "PatchTST-Q", "STGCN-Q", "GWNet-Q"]
    jobs = []
    qstar = {}
    for site in a.site:
        (ROOT / "results" / site / "sched").mkdir(parents=True, exist_ok=True)
        c = CTX[site]
        print(site, a.period, {k: v for k, v in c.items() if k not in ("S", "amb")}, flush=True)
        if a.period == "val":   # select the risk level q of RACS on the validation period (test data untouched)
            for qi in QNAMES:
                jobs.append((site, MAIN_GAMMA, f"RACS (TP-GNN, q={QNAMES[qi]})", "MPC-F", "TP-GNN", qi, a.days))
            continue
        sel = json.loads((ROOT / "results" / site / "qstar.json").read_text())
        qstar[site] = sel["q_idx"]
        qs_ = QNAMES[qstar[site]]
        for g in GAMMAS:
            core = [("Uncontrolled", "UNC", None, 5), ("Round-robin", "RR", None, 5), ("EDF", "EDF", None, 5),
                    ("LLF", "LLF", None, 5), ("MPC-myopic", "MPC", None, 5),
                    (f"RACS (TP-GNN, q={qs_})", "MPC-F", "TP-GNN", qstar[site]),
                    ("Oracle (perfect info)", "ORACLE", None, 5)]
            if g == MAIN_GAMMA:
                core += [(f"MPC+{m} (q={qs_})", "MPC-F", m, qstar[site]) for m in FCS]
                core += [(f"MPC+{m} (q=0.5)", "MPC-F", m, 3) for m in FCS if qstar[site] != 3]
                core += [(f"RACS (TP-GNN, q={QNAMES[qi]})", "MPC-F", "TP-GNN", qi) for qi in QNAMES if qi != qstar[site]]
                core += [(f"RACS (TP-GNN w/o CQR, q={qs_})", "MPC-F", "TP-GNN_wo_CQR", qstar[site])]
            else:
                core += [(f"MPC+GWNet-Q (q={qs_})", "MPC-F", "GWNet-Q", qstar[site])]
            for name, pol, model, qi in core:
                if a.only and name not in a.only:
                    continue
                jobs.append((site, g, name, pol, model, qi, a.days))
    jobs.sort(key=lambda j: j[3] in ("UNC", "RR", "EDF", "LLF"))      # long LP jobs first
    with Pool(a.jobs, initializer=init, initargs=(a.site, a.period)) as pool:
        res = pool.map(run_job, jobs, chunksize=1)
    for site in a.site:
        rs = [r for r in res if r["site"] == site]
        tag = ("" if a.period == "test" else "_val") + ("" if a.days is None else f"_{a.days}d")
        (ROOT / "results" / site / f"schedule_results{tag}.json").write_text(json.dumps(
            dict(results=rs, ctx={k: v for k, v in CTX[site].items() if k not in ("S", "amb")}), indent=1))
        if a.period == "val":   # q* = lowest mean daily peak among q with energy served within 0.05 pp of the best
            best = max(r["energy_served_pct"] for r in rs)
            ok = [r for r in rs if r["energy_served_pct"] >= best - 0.05]
            pick = min(ok, key=lambda r: (r["mean_daily_peak_kW"], r["peak_kW"]))
            qi = [k for k, v in QNAMES.items() if f"q={v})" in pick["method"]][0]
            (ROOT / "results" / site / "qstar.json").write_text(json.dumps(dict(q_idx=qi, q=QNAMES[qi], by=pick["method"])))
            print(site, "selected q* =", QNAMES[qi], flush=True)


if __name__ == "__main__":
    main()
