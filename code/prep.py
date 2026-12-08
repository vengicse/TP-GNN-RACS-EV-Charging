"""Pre-process ACN-Data sessions into graph time-series tensors for forecasting and a session table for scheduling.

python code/prep.py            -> data/prep_<site>.npz, data/sessions_<site>.csv, data/weather.csv

Per site:
  nodes   = EVSE spaces registered in the acnportal network model of that site (real wiring)
  X[t,n,0]= hourly average charging power (kW) of node n, reconstructed from sessions:
            energy kWhDelivered spread uniformly over [connectionTime, doneChargingTime]
  X[t,n,1]= energy (kWh) requested by sessions that *arrive* at node n during hour t
  A_phys  = EVSE adjacency from the acnportal constraint matrix (EVSEs sharing a panel/phase/transformer constraint)
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TZ = "America/Los_Angeles"
START, END = "2018-11-01", "2020-03-01"        # pre-COVID window covered by both sites (end exclusive)
SPLIT = {"train_end": "2019-09-01", "val_end": "2019-11-01"}   # test = 2019-11-01 .. 2020-02-29
VMAX_KW = 6.656                                # 32 A x 208 V Level-2 EVSE maximum


def load_sessions(site):
    raw = json.loads((DATA / f"acn_{site}.json").read_text())
    df = pd.DataFrame(raw)
    for c in ["connectionTime", "disconnectTime", "doneChargingTime"]:
        df[c] = pd.to_datetime(df[c], format="%a, %d %b %Y %H:%M:%S GMT", utc=True, errors="coerce").dt.tz_convert(TZ)
    df["doneChargingTime"] = df["doneChargingTime"].fillna(df["disconnectTime"])
    df["doneChargingTime"] = df[["doneChargingTime", "disconnectTime"]].min(axis=1)
    df = df[(df.kWhDelivered > 0.1) & df.connectionTime.notna() & df.disconnectTime.notna()]
    df = df[df.disconnectTime > df.connectionTime]
    st = df.connectionTime.dt.tz_localize(None)
    df = df[(st >= START) & (st < END)].copy()
    dur = (df.doneChargingTime - df.connectionTime).dt.total_seconds() / 3600
    # charging window must be long enough for the delivered energy at the EVSE limit
    need = df.kWhDelivered / VMAX_KW
    df["chargeEnd"] = df.connectionTime + pd.to_timedelta(np.maximum(dur, need), unit="h")
    return df.sort_values("connectionTime").reset_index(drop=True)


def network_for(site):
    from acnportal.acnsim.network import sites
    net = {"caltech": sites.caltech_acn, "jpl": sites.jpl_acn}[site](basic_evse=True)
    ids = list(net.station_ids)
    M = np.abs(np.asarray(net.constraint_matrix))           # constraints x EVSEs
    cap = {"caltech": 150.0, "jpl": 195.0}[site]            # acnportal transformer capacity(s), kW
    return ids, M, cap


def physical_adjacency(M):
    """EVSEs that share a constraint (panel, pod, phase, transformer) are electrically coupled.
    Weight = sum over constraints of 1/|constraint size| (small panels couple more tightly)."""
    B = (M > 0).astype(float)
    w = 1.0 / np.maximum(B.sum(1, keepdims=True), 1)
    A = (B * w).T @ B
    np.fill_diagonal(A, 0)
    return A / A.max()


def hourly_tensors(df, nodes, idx):
    T, N = len(idx), len(nodes)
    X = np.zeros((T, N, 2), np.float32)
    col = {n: i for i, n in enumerate(nodes)}
    t0 = idx[0]
    for r in df.itertuples():
        if r.spaceID not in col:
            continue
        j = col[r.spaceID]
        a = (r.connectionTime.tz_localize(None) - t0).total_seconds() / 3600
        b = (r.chargeEnd.tz_localize(None) - t0).total_seconds() / 3600
        p = r.kWhDelivered / (b - a)
        ia = int(np.floor(a))
        if 0 <= ia < T:
            X[ia, j, 1] += r.kWhDelivered
        for h in range(max(ia, 0), min(int(np.ceil(b)), T)):
            ov = min(b, h + 1) - max(a, h)
            if ov > 0:
                X[h, j, 0] += p * ov
    return X


def weather(idx):
    f = DATA / "weather.csv"
    if not f.exists():
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=34.137&longitude=-118.125"
               f"&start_date={START}&end_date=2020-02-29&hourly=temperature_2m&timezone=America%2FLos_Angeles")
        d = json.load(urllib.request.urlopen(url, timeout=60))
        pd.DataFrame({"time": d["hourly"]["time"], "temp": d["hourly"]["temperature_2m"]}).to_csv(f, index=False)
    w = pd.read_csv(f, parse_dates=["time"]).set_index("time")["temp"]
    w = w[~w.index.duplicated()].reindex(idx).interpolate().bfill().ffill()
    return w.values.astype(np.float32)


def calendar(idx):
    import holidays
    hol = holidays.US(years=[2018, 2019, 2020])
    h, d = idx.hour.values, idx.dayofweek.values
    isHol = np.array([x.date() in hol for x in idx], float)
    # Caltech winter break (campus closure) is visible in the data; mark 24 Dec - 1 Jan as holiday-like
    md = idx.month * 100 + idx.day
    isHol = np.maximum(isHol, ((md >= 1224) | (md <= 101)).astype(float))
    return np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), np.sin(2 * np.pi * d / 7),
                     np.cos(2 * np.pi * d / 7), (d >= 5).astype(float), isHol], 1).astype(np.float32)


def main():
    idx = pd.date_range(START, END, freq="h", inclusive="left")
    temp = weather(idx)
    cal = calendar(idx)
    for site in ["caltech", "jpl"]:
        df = load_sessions(site)
        ids, M, cap = network_for(site)
        nodes = [s for s in ids if (df.spaceID == s).sum() >= 50]   # EVSEs with enough history
        keep = [ids.index(s) for s in nodes]
        A = physical_adjacency(M[:, keep])
        X = hourly_tensors(df, nodes, idx)
        tr = idx < SPLIT["train_end"]
        prof = X[tr, :, 0]
        C = np.corrcoef(prof.T + 1e-6 * np.random.default_rng(0).standard_normal(prof.T.shape))
        np.fill_diagonal(C, 0)
        np.savez_compressed(DATA / f"prep_{site}.npz", X=X, A_phys=A.astype(np.float32), A_corr=C.astype(np.float32),
                            cal=cal, temp=temp, nodes=np.array(nodes), time=idx.astype(str).values,
                            cap_kw=cap, train_end=SPLIT["train_end"], val_end=SPLIT["val_end"])
        s = df[df.spaceID.isin(nodes)][["spaceID", "connectionTime", "disconnectTime", "chargeEnd", "kWhDelivered"]].copy()
        for c in ["connectionTime", "disconnectTime", "chargeEnd"]:      # local wall-clock time, tz-naive
            s[c] = s[c].dt.tz_localize(None).dt.strftime("%Y-%m-%d %H:%M:%S")
        s.to_csv(DATA / f"sessions_{site}.csv", index=False)
        agg = X[:, :, 0].sum(1)
        print(f"{site}: sessions={len(s)} nodes={len(nodes)} hours={len(idx)} energy={s.kWhDelivered.sum():.0f} kWh "
              f"peak_hourly_agg={agg.max():.1f} kW mean={agg.mean():.1f} kW cap={cap} kW "
              f"A_phys_density={(A > 0).mean():.2f}")


if __name__ == "__main__":
    main()
