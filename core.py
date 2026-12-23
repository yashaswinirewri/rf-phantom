"""RF-PHANTOM core: simulated data, features, model, cause rules, channel risk."""
import numpy as np, pandas as pd
from xgboost import XGBClassifier, XGBRegressor

HZ, HORIZONS, CRIT = 10, (1, 3, 5), 40   # CRIT: video quality (0-100) below this is critical
SCENARIOS = ["healthy", "interference", "multipath", "orientation", "video_fault", "telemetry"]
RAW = ["noise", "occupancy", "interf", "bursts", "quality", "freeze", "sync", "roll", "pitch", "yaw", "speed", "tlq"]

def simulate(kind, seed, secs=90):
    """One flight session. Replace with SDR, OpenCV and pymavlink readers for real data."""
    r = np.random.default_rng(seed); n = secs * HZ; t = np.arange(n) / HZ
    sev = np.zeros(n)                                   # hidden fault severity, 0..1
    for start in (15, 40, 65):
        s = start + r.uniform(-4, 4); rise = r.uniform(4, 9)
        sev = np.maximum(sev, np.clip((t - s) / rise, 0, 1) * (t < s + rise + 5))
    if kind == "healthy": sev[:] = 0
    nz = lambda scale: r.normal(0, scale, n)
    d = dict(noise=-95 + nz(1), occupancy=.12 + nz(.03), interf=-85 + nz(2), bursts=1 + nz(.5),
             roll=8*np.sin(t/3) + nz(2), pitch=5*np.sin(t/5) + nz(1.5),
             yaw=(t*4 + nz(3)) % 360, speed=6 + nz(.8), tlq=95 + nz(2))
    q = 85 + nz(3)
    if kind == "interference":
        d["occupancy"] += .7*sev; d["interf"] += 35*sev; d["bursts"] += 14*sev; d["noise"] += 8*sev; q -= 70*sev
    elif kind == "multipath":
        q -= sev*(40 + 35*np.sin(t*9) + nz(8)); d["interf"] += sev*nz(5)
    elif kind == "orientation":
        d["roll"] += 35*sev; q -= 65*sev**2
    elif kind == "video_fault":
        q -= 70*sev
    elif kind == "telemetry":
        d["tlq"] -= 60*sev
    q = np.clip(q, 0, 100)
    d.update(quality=q, freeze=np.clip((35 - q)/35 + nz(.02), 0, 1), sync=np.clip(q/80 + nz(.03), 0, 1))
    return pd.DataFrame(d).assign(t=t, kind=kind, session=seed)

def features(df):
    f = df[RAW].copy()
    for c in RAW:
        w = df[c].rolling(2*HZ, min_periods=1)
        f[c+"_mean"], f[c+"_std"] = w.mean(), w.std().fillna(0)
        f[c+"_trend"] = df[c].rolling(HZ, min_periods=1).mean().diff(2*HZ).fillna(0)
    return f

def time_to_critical(df):
    out, nxt = np.full(len(df), np.inf), np.inf
    crit = (df.quality < CRIT).to_numpy()
    for i in range(len(df) - 1, -1, -1):
        if crit[i]: nxt = i
        out[i] = (nxt - i) / HZ
    return out

def train(sessions):
    X = pd.concat([features(s) for s in sessions])
    ttc = np.concatenate([time_to_critical(s) for s in sessions])
    ok = X.quality >= CRIT                              # learn only from pre-failure samples
    clf = {h: XGBClassifier(n_estimators=120, max_depth=4, learning_rate=.08)
              .fit(X[ok], ttc[ok] <= h) for h in HORIZONS}
    near = ok & (ttc <= 8)
    reg = XGBRegressor(n_estimators=120, max_depth=4, learning_rate=.08).fit(X[near], ttc[near])
    return clf, reg

def predict(models, df):
    clf, reg = models; X = features(df); out = df.copy()
    for h in HORIZONS: out[f"p{h}"] = clf[h].predict_proba(X)[:, 1]
    out["ttd"] = np.clip(reg.predict(X), 0, 8)
    return out

def cause(window):
    """Rule-assisted probable cause from the last 3 s. Returns (label, confidence)."""
    m = window.tail(3*HZ)
    video_bad = np.clip((80 - m.quality.mean())/30, 0, 1)
    rf = np.clip((m.occupancy.mean() - .15)/.3, 0, 1)
    tilt = np.clip((m.roll.abs().mean() - 10)/20, 0, 1)
    swing = np.clip((m.quality.diff().abs().mean() - 6)/10, 0, 1)
    scores = {"RF interference": rf*video_bad,
              "Orientation-dependent loss": tilt*video_bad*(1-rf),
              "Multipath or fading": swing*(1-rf)*(1-tilt),
              "Video-chain fault": video_bad*(1-rf)*(1-tilt)*(1-swing),
              "Telemetry-link degradation": np.clip((85 - m.tlq.mean())/30, 0, 1)}
    best = max(scores, key=scores.get)
    return (best, float(scores[best])) if scores[best] > .15 else ("No fault indicated", 0.0)

def channel_risk(occ, interf, bursts, adjacent, video):
    """Design section 6.1, inputs normalised 0..1; weights are uncalibrated placeholders."""
    return round(100*float(np.dot([.3, .25, .15, .1, .2], [occ, interf, bursts, adjacent, video])))

def evaluate(models, sessions, thr=.5):
    tp = fp = fn = false_eps = 0; leads = []; onsets = 0; errs = []
    for s in sessions:
        o = predict(models, s); ttc = time_to_critical(s)
        ok = (o.quality >= CRIT).to_numpy(); y = ttc <= 3; a = (o.p3 > thr).to_numpy() & ok
        tp += (a & y & ok).sum(); fp += (a & ~y).sum(); fn += (~a & y & ok).sum()
        errs += list(np.abs(o.ttd[ok & y] - ttc[ok & y]))
        starts = np.flatnonzero(a[1:] & ~a[:-1]) + 1
        false_eps += sum(ttc[i] > 5 for i in starts)
        last = -10**9
        for i in np.flatnonzero(~ok):
            if i - last > 5*HZ:                         # a new critical event
                onsets += 1
                w = np.flatnonzero(a[max(0, i-8*HZ):i])
                if len(w): leads.append((min(i, 8*HZ) - w[0])/HZ)
            last = i
    mins = sum(len(s) for s in sessions)/HZ/60
    return {"Precision (3 s)": tp/max(tp+fp, 1), "Recall (3 s)": tp/max(tp+fn, 1),
            "Events warned": f"{len(leads)}/{onsets}", "Mean lead time (s)": float(np.mean(leads or [0])),
            "False alarms/min": false_eps/mins, "Time-to-degradation MAE (s)": float(np.mean(errs or [0]))}

def datasets():
    make = lambda seeds: [simulate(k, 100*i + s) for i, k in enumerate(SCENARIOS) for s in seeds]
    return make(range(8)), make(range(8, 11))           # split by whole session
