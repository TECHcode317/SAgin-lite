import os, sys, time, glob, math, json, copy, shutil, subprocess, warnings, random
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.spatial import cKDTree
from scipy import stats
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

PROFILE = os.environ.get("SAGIN_PROFILE", "full"); SCRIPT_VERSION = "v7"
SC_EASY, SC_HARD = "idealised", "realistic-motion"
CFG = dict(n_sat=1200, n_uav=600, n_gs=600, T=16, dt_s=60.0, win=6, k_nn=6, p_missing=0.12,
           pos_noise_km=0.03, alt_noise_frac=0.01, t_train_last=10, n_seeds=5, n_grid_seeds=3, n_sens_seeds=3,
           n_lp_seeds=5, n_lp_grid_seeds=3,
           epochs=120, patience=20, epochs_gnn=400, patience_gnn=60, batch=512, lr=3e-3,
           hidden=64, dropout=0.2, elev_deg=25.0, scenario=SC_HARD, lp_epochs=800, lp_patience=120)
if PROFILE == "quick":
    CFG.update(n_sat=500, n_uav=200, n_gs=200, n_seeds=2, n_grid_seeds=1, n_sens_seeds=1, n_lp_seeds=1, n_lp_grid_seeds=1,
               epochs=30, patience=10, epochs_gnn=80, patience_gnn=20, lp_epochs=80, lp_patience=20)

OUT = "/kaggle/working/sagin_outputs" if os.path.isdir("/kaggle/working") else "./sagin_outputs"
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLS = ["Satellite", "UAV/HAPS", "Ground station"]
COL = {0: "#D55E00", 1: "#0072B2", 2: "#009E73"}
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "legend.fontsize": 8, "axes.grid": True, "grid.alpha": .25,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})
print(f"device={DEV} profile={PROFILE} scenario={CFG['scenario']} outputs={OUT} version={SCRIPT_VERSION}")
T0_ALL = time.time()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def savefig(name):
    plt.tight_layout()
    p = os.path.join(OUT, name)
    plt.savefig(p, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close("all")
    print("saved", p)


def ci95(a):
    a = np.asarray(a, float)
    return float(stats.t.ppf(.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0


def wilson(k, n, z=1.96):
    if n <= 0:
        return np.nan, np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def paired_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(stats.ttest_rel(a, b).pvalue) if len(a) > 1 else np.nan


A_WGS, F_WGS = 6378.137, 1 / 298.257223563
E2 = F_WGS * (2 - F_WGS)
R_E, MU, J2 = 6371.0088, 398600.4418, 1.08263e-3


def geodetic_to_ecef(lat, lon, alt):
    lat, lon = np.radians(lat), np.radians(lon)
    N = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.stack([(N + alt) * np.cos(lat) * np.cos(lon), (N + alt) * np.cos(lat) * np.sin(lon),
                     (N * (1 - E2) + alt) * np.sin(lat)], -1)


def ecef_to_geodetic(x, y, z):
    lon = np.arctan2(y, x); p = np.hypot(x, y); lat = np.arctan2(z, p * (1 - E2))
    for _ in range(6):
        N = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        alt = np.where(np.abs(lat) < np.radians(80), p / np.cos(lat) - N, z / np.sin(lat) - N * (1 - E2))
        lat = np.arctan2(z, p * (1 - E2 * N / (N + alt)))
    N = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    alt = np.where(np.abs(lat) < np.radians(80), p / np.cos(lat) - N, z / np.sin(lat) - N * (1 - E2))
    return np.degrees(lat), np.degrees(lon), alt


def gmst_rad(jd):
    d = np.asarray(jd) - 2451545.0; T = d / 36525.0
    return np.radians((280.46061837 + 360.98564736629 * d + 0.000387933 * T ** 2 - T ** 3 / 38710000.0) % 360.0)


def find_inputs():
    root = os.environ.get("SAGIN_DATA", "/kaggle/input")
    csv = tle = None; csvs = []
    if os.path.isdir(root):
        for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
            b = os.path.basename(p).lower()
            if b == "starlink_csv.csv": csv = p
            elif b == "starlink_tle.txt": tle = p
            elif b.endswith(".csv") and os.path.isfile(p): csvs.append(p)
    if csv is None:
        for p in sorted(csvs, key=os.path.getsize, reverse=True)[:20]:
            try:
                h = open(p, errors="ignore").readline()
                if "Satellite_Name" in h and "Latitude" in h and "Altitude_km" in h:
                    csv = p; break
            except Exception:
                pass
    return csv, tle


def synthetic_starlink_csv(n=4000, seed=0):
    r = np.random.default_rng(seed)
    sh = r.choice(4, n, p=[.62, .22, .10, .06])
    inc = np.array([53.05, 70.0, 97.6, 43.0])[sh]; alt = np.array([550, 570, 560, 540.])[sh] + r.normal(0, 3, n)
    u = r.uniform(0, 2 * np.pi, n); lat = np.degrees(np.arcsin(np.sin(np.radians(inc)) * np.sin(u)))
    a = R_E + alt; nmm = np.sqrt(MU / a ** 3) * 86400 / (2 * np.pi)
    return pd.DataFrame(dict(Satellite_Name=[f"SYN-{i}" for i in range(n)], Epoch="2025-04-11 14:00:00+00:00",
                             Latitude=lat, Longitude=r.uniform(-180, 180, n), Altitude_km=alt, Inclination_deg=inc,
                             Eccentricity=1e-4, Mean_Motion_orbits_per_day=nmm))


def sgp4_ephemeris(tle_path, T, dt_s):
    from sgp4.api import Satrec, SatrecArray
    lines = [l.rstrip("\n") for l in open(tle_path, errors="ignore") if l.strip()]
    sats, names, name = [], [], None
    for i, l in enumerate(lines):
        if l.startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            try:
                sats.append(Satrec.twoline2rv(l, lines[i + 1])); names.append(name or f"SAT-{len(sats)}")
            except Exception:
                pass
        elif not l.startswith(("1 ", "2 ")):
            name = l.strip()
    jd_ref = max(s.jdsatepoch + s.jdsatepochF for s in sats)
    jds = jd_ref + np.arange(T) * dt_s / 86400.0
    e, r, _ = SatrecArray(sats).sgp4(np.floor(jds), jds - np.floor(jds))
    th = gmst_rad(jds)[None, :]
    x = np.cos(th) * r[..., 0] + np.sin(th) * r[..., 1]; y = -np.sin(th) * r[..., 0] + np.cos(th) * r[..., 1]
    lat, lon, alt = ecef_to_geodetic(x, y, r[..., 2])
    ok = (e == 0).all(1) & np.isfinite(alt).all(1) & (alt > 150).all(1) & (alt < 2000).all(1)
    return dict(lat=lat[ok], lon=lon[ok], alt=alt[ok], names=np.array(names)[ok], source="SGP4 (TLE)")


def kepler_ephemeris(df, T, dt_s, seed=0):
    r = np.random.default_rng(seed)
    ep = pd.to_datetime(df.Epoch, utc=True, errors="coerce", format="mixed").dt.tz_convert(None)
    df = df.assign(_ep=ep).dropna(subset=["_ep"])
    jd_e = pd.DatetimeIndex(df._ep).to_julian_date().values; jd_ref = jd_e.max()
    lat, lon = np.radians(df.Latitude.values), np.radians(df.Longitude.values); inc = np.radians(df.Inclination_deg.values)
    n = df.Mean_Motion_orbits_per_day.values * 2 * np.pi / 86400.0; a = (MU / n ** 2) ** (1 / 3)
    u0 = np.arcsin(np.clip(np.sin(lat) / np.maximum(np.sin(inc), 1e-3), -1, 1))
    u0 = np.where(r.random(len(df)) < .5, np.pi - u0, u0)
    raan_e = lon - np.arctan2(np.cos(inc) * np.sin(u0), np.cos(u0)) + gmst_rad(jd_e)
    draan = -1.5 * J2 * n * (A_WGS / a) ** 2 * np.cos(inc)
    LA, LO, AL = [], [], []
    for k in range(T):
        jd = jd_ref + k * dt_s / 86400.0; dts = (jd - jd_e) * 86400.0
        u = u0 + n * dts; om = raan_e + draan * dts
        x = a * (np.cos(om) * np.cos(u) - np.sin(om) * np.cos(inc) * np.sin(u))
        y = a * (np.sin(om) * np.cos(u) + np.cos(om) * np.cos(inc) * np.sin(u)); z = a * np.sin(inc) * np.sin(u)
        th = gmst_rad(jd); xe, ye = np.cos(th) * x + np.sin(th) * y, -np.sin(th) * x + np.cos(th) * y
        la, lo, al = ecef_to_geodetic(xe, ye, z); LA.append(la); LO.append(lo); AL.append(al)
    lat_, lon_, alt_ = np.stack(LA, 1), np.stack(LO, 1), np.stack(AL, 1)
    ok = (alt_ > 150).all(1) & (alt_ < 2000).all(1)
    return dict(lat=lat_[ok], lon=lon_[ok], alt=alt_[ok], names=df.Satellite_Name.values[ok], source="Kepler+J2 (CSV)")


def load_satellites(T, dt_s):
    csv, tle = find_inputs(); print("CSV:", csv, "| TLE:", tle)
    eph = None
    if tle is not None:
        try:
            try:
                import sgp4
            except ImportError:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sgp4"], timeout=120, check=False)
            eph = sgp4_ephemeris(tle, T, dt_s)
        except Exception as ex:
            print("SGP4 path failed (", ex, ") -> falling back to CSV Kepler")
    if eph is None:
        if csv is not None:
            df = pd.read_csv(csv).dropna(subset=["Latitude", "Longitude", "Altitude_km", "Inclination_deg", "Mean_Motion_orbits_per_day"])
            df["_e"] = pd.to_datetime(df.Epoch, utc=True, errors="coerce", format="mixed")
            df = df.sort_values("_e").drop_duplicates("Satellite_Name", keep="last")
            df = df[(df.Altitude_km.between(150, 2000)) & (df.Mean_Motion_orbits_per_day > 10) & (df.Eccentricity < 0.02)]
            eph = kepler_ephemeris(df.drop(columns="_e"), T, dt_s)
        else:
            print("!!! NO DATASET FOUND: using SYNTHETIC Starlink-like fallback (smoke test only) !!!")
            eph = kepler_ephemeris(synthetic_starlink_csv(), T, dt_s); eph["source"] = "SYNTHETIC fallback"
    print(f"ephemeris source = {eph['source']} | usable real satellites = {len(eph['names'])} | "
          f"alt range {eph['alt'].min():.0f}-{eph['alt'].max():.0f} km")
    return eph


EPH = load_satellites(CFG["T"], CFG["dt_s"])


FEAT = ["lat", "sin_lon", "cos_lon", "log_alt", "log_speed", "vert_rate", "accel", "cos_turn", "v_over_vcirc",
        "topo_3d", "topo_gt", "log_mean_speed", "speed_cv", "straightness", "mean_cos_turn", "std_cos_turn", "vz_std"]
GRP = dict(geo=[0, 1, 2], alt=[3], kin=[4, 5], temporal=[6, 7], tlong=[11, 12, 13, 14, 15, 16], topo=[9, 10], physics=[8])
FSETS = {"geo (lat/lon)": ["geo"], "alt + topology (no kinematics)": ["alt", "topo"], "+alt": ["geo", "alt"],
         "+kinematics": ["geo", "alt", "kin"], "+short temporal (3 snap)": ["geo", "alt", "kin", "temporal"],
         "+track window (6 snap)": ["geo", "alt", "kin", "temporal", "tlong"],
         "+topology": ["geo", "alt", "kin", "temporal", "tlong", "topo"],
         "+physics (full)": ["geo", "alt", "kin", "temporal", "tlong", "topo", "physics"]}
NF = len(FEAT)


def region_sampler(rng, centers):
    def f(n):
        comp = rng.integers(0, len(centers), n); bg = rng.random(n) < .2
        lat = np.where(bg, rng.uniform(-70, 75, n), centers[comp, 0] + rng.normal(0, 4, n))
        lon = np.where(bg, rng.uniform(-180, 180, n), centers[comp, 1] + rng.normal(0, 6, n))
        return np.clip(lat, -80, 80), (lon + 180) % 360 - 180
    return f


def simulate_ground_air(rng, n_uav, n_gs, T, dt, hard=False):
    centers = rng.uniform([-55, -180], [65, 180], size=(30, 2)); samp = region_sampler(rng, centers)
    n = n_uav + n_gs; lat, lon = samp(n)
    alt = np.zeros(n); v = np.zeros(n); om = np.zeros(n); vz = np.zeros(n); sub = np.empty(n, object); wind = np.zeros((n, 2))
    ui = np.arange(n_uav); gi = np.arange(n_uav, n)
    ut = rng.choice(3, n_uav, p=[.35, .45, .20])
    for i, t in zip(ui, ut):
        if t == 0:
            alt[i] = rng.uniform(.05, .5)
            v[i] = rng.uniform(0.0, .002) if (hard and rng.random() < .25) else rng.uniform(.0005, .02)
            rad = rng.uniform(.3, 3.0) if hard else 1.0
            om[i] = rng.choice([-1, 1]) * v[i] / rad; sub[i] = "UAV-loiter"
        elif t == 1:
            alt[i] = rng.uniform(.3, 5); v[i] = rng.uniform(.02, .25); om[i] = rng.normal(0, .004 if hard else .001); vz[i] = rng.normal(0, .0005); sub[i] = "UAV-fixed-wing"
        else:
            alt[i] = rng.uniform(17, 22); v[i] = rng.uniform(.003, .03); om[i] = rng.normal(0, .0005); sub[i] = "HAPS"
    if hard:
        wsp = rng.uniform(0, .008, n_uav); wang = rng.uniform(0, 2 * np.pi, n_uav)
        wind[ui, 0] = wsp * np.cos(wang); wind[ui, 1] = wsp * np.sin(wang)
    gt = rng.choice(3, n_gs, p=[.60, .15, .25])
    for i, t in zip(gi, gt):
        if t == 0: alt[i] = rng.uniform(0, .05); sub[i] = "GS-flat"
        elif t == 1: alt[i] = rng.uniform(1, 5); sub[i] = "GS-mountain"
        else: alt[i] = rng.uniform(0, .3); v[i] = rng.uniform(.004, .025); om[i] = rng.normal(0, .01 if hard else .0008); sub[i] = "GS-mobile"
    h = rng.uniform(0, 2 * np.pi, n); mov = np.ones(n); mob = np.where(sub == "GS-mobile")[0]
    LA, LO, AL = np.zeros((n, T)), np.zeros((n, T)), np.zeros((n, T)); LA[:, 0], LO[:, 0], AL[:, 0] = lat, lon, alt
    for t in range(1, T):
        if hard and len(mob):
            cur = mov[mob]; mov[mob] = np.where(cur > 0, rng.random(len(cur)) > .10, rng.random(len(cur)) < .30).astype(float)
        ve = v * mov
        dE, dN = (ve * np.cos(h) + wind[:, 0]) * dt, (ve * np.sin(h) + wind[:, 1]) * dt
        LA[:, t] = LA[:, t - 1] + np.degrees(dN / R_E)
        LO[:, t] = LO[:, t - 1] + np.degrees(dE / (R_E * np.cos(np.radians(LA[:, t - 1]))))
        AL[:, t] = np.clip(AL[:, t - 1] + vz * dt + (v > 0) * rng.normal(0, .0005, n), 0, None)
        h = h + om * dt + (v > 0) * rng.normal(0, .05 if hard else .02, n)
    return np.clip(LA, -89, 89), (LO + 180) % 360 - 180, AL, sub


def measure(lat, lon, alt, rng, sig_km, frac):
    la = lat + rng.normal(0, sig_km / 111.0, lat.shape)
    lo = lon + rng.normal(0, sig_km / (111.0 * np.cos(np.radians(lat))), lon.shape)
    al = np.clip(alt * (1 + rng.normal(0, frac, alt.shape)) + rng.normal(0, sig_km, alt.shape), 0, None)
    return la, lo, al


def knn_edges(P, Pg, k):
    n = len(P)
    d3, i3 = cKDTree(P).query(P, k=k + 1); dg, ig = cKDTree(Pg).query(Pg, k=k + 1)
    s = np.arange(n); a_s, a_d = np.repeat(s, k), i3[:, 1:].ravel(); b_s, b_d = np.repeat(s, k), ig[:, 1:].ravel()
    src = np.concatenate([a_s, b_s, a_d, b_d]); dst = np.concatenate([a_d, b_d, a_s, b_s])
    fl = np.concatenate([np.full(n * k, 1), np.full(n * k, 2), np.full(n * k, 1), np.full(n * k, 2)]).astype(np.int8)
    key = src.astype(np.int64) * n + dst; o = np.argsort(key, kind="stable"); key, fl = key[o], fl[o]
    u, st = np.unique(key, return_index=True)
    return u // n, u % n, np.bitwise_or.reduceat(fl, st), np.log1p(d3[:, 1:]).mean(1), np.log1p(dg[:, 1:]).mean(1)


def build_dataset(seed, noise_km=None, scenario=None):
    c = CFG; rng = np.random.default_rng(seed); T, dt, W = c["T"], c["dt_s"], c["win"]
    sig = c["pos_noise_km"] if noise_km is None else noise_km; scenario = scenario or c["scenario"]
    ns = min(c["n_sat"], len(EPH["names"])); sel = rng.choice(len(EPH["names"]), ns, replace=False)
    la_g, lo_g, al_g, sub_g = simulate_ground_air(rng, c["n_uav"], c["n_gs"], T, dt, hard=(scenario != SC_EASY))
    lat = np.vstack([EPH["lat"][sel], la_g]); lon = np.vstack([EPH["lon"][sel], lo_g]); alt = np.vstack([EPH["alt"][sel], al_g])
    cls_e = np.r_[np.zeros(ns, int), np.ones(c["n_uav"], int), np.full(c["n_gs"], 2)]
    sub_e = np.r_[np.full(ns, "Satellite", object), sub_g]; NE = len(cls_e)
    la_m, lo_m, al_m = measure(lat, lon, alt, rng, sig, c["alt_noise_frac"])
    P = geodetic_to_ecef(la_m.T, lo_m.T, al_m.T)
    Pg = geodetic_to_ecef(la_m.T, lo_m.T, 0.0)
    tt = np.arange(W - 1, T); nt = len(tt)
    Dall = P[1:] - P[:-1]
    Sall = np.linalg.norm(Dall, axis=-1) / dt * 1000
    Vall = (al_m.T[1:] - al_m.T[:-1]) * 1000 / dt
    idx = tt[:, None] - 1 - np.arange(W - 1)[None, :]
    Dw, Sw, Vw = Dall[idx], Sall[idx], Vall[idx]
    nrm = np.linalg.norm(Dw, axis=-1)
    cs = (Dw[:, :-1] * Dw[:, 1:]).sum(-1) / (nrm[:, :-1] * nrm[:, 1:] + 1e-9)
    s0, s1 = Sw[:, 0], Sw[:, 1]; a_now = al_m.T[tt]
    straight = np.linalg.norm(P[tt] - P[tt - (W - 1)], axis=-1) / (nrm.sum(1) + 1e-9)
    vc = np.sqrt(MU / (R_E + a_now)); lo_now = np.radians(lo_m.T[tt])
    Xc = np.zeros((nt, NE, NF), np.float32)
    Xc[..., 0] = la_m.T[tt] / 90; Xc[..., 1] = np.sin(lo_now); Xc[..., 2] = np.cos(lo_now)
    Xc[..., 3] = np.log1p(a_now); Xc[..., 4] = np.log1p(s0); Xc[..., 5] = np.arcsinh(Vw[:, 0])
    Xc[..., 6] = np.arcsinh(np.abs(s0 - s1)); Xc[..., 7] = cs[:, 0]; Xc[..., 8] = np.clip(s0 / 1000 / vc, 0, 2)
    Xc[..., 11] = np.log1p(Sw.mean(1)); Xc[..., 12] = Sw.std(1) / (Sw.mean(1) + 1.0); Xc[..., 13] = straight
    Xc[..., 14] = cs.mean(1); Xc[..., 15] = cs.std(1); Xc[..., 16] = np.arcsinh(Vw.std(1))
    SRC, DST, FL = [], [], []; t_knn = []
    for i, t in enumerate(tt):
        t_a = time.perf_counter(); s_, d_, f_, tp3, tpg = knn_edges(P[t], Pg[t], c["k_nn"]); t_knn.append(time.perf_counter() - t_a)
        SRC.append(s_ + i * NE); DST.append(d_ + i * NE); FL.append(f_); Xc[i, :, 9] = tp3; Xc[i, :, 10] = tpg
    src, dst, fl = np.concatenate(SRC), np.concatenate(DST), np.concatenate(FL)
    N = nt * NE; Xc = Xc.reshape(N, NF)
    snap = np.repeat(tt, NE); ent = np.tile(np.arange(NE), nt); y = cls_e[ent]
    Pn, Pgn = P[tt].reshape(N, 3), Pg[tt].reshape(N, 3)
    eb = np.stack([np.log1p(np.linalg.norm(Pn[src] - Pn[dst], axis=1)), np.log1p(np.linalg.norm(Pgn[src] - Pgn[dst], axis=1)),
                   (fl & 1).astype(np.float32), ((fl >> 1) & 1).astype(np.float32)], 1).astype(np.float32)
    split_e = np.zeros(NE, int)
    for k_ in range(3):
        ii = np.where(cls_e == k_)[0]; rng.shuffle(ii); a, b, cc = int(.55 * len(ii)), int(.65 * len(ii)), int(.75 * len(ii))
        split_e[ii[a:b]] = 1; split_e[ii[b:cc]] = 3; split_e[ii[cc:]] = 2
    sp = split_e[ent]; past = snap <= c["t_train_last"]
    tr, va, sl_, te = (sp == 0) & past, (sp == 1) & past, (sp == 3) & past, (sp == 2) & ~past
    n_pref = int(past.sum())
    M = (rng.random((N, NF)) < c["p_missing"]).astype(np.float32)
    mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    ba = np.linspace(0, np.log1p(25), 13); bs = np.linspace(0, np.log1p(300), 13)
    ia = np.clip(np.digitize(Xc[:, 3], ba) - 1, 0, 11); isp = np.clip(np.digitize(Xc[:, 4], bs) - 1, 0, 11)
    cu = np.zeros((12, 12)); cg = np.zeros((12, 12))
    np.add.at(cu, (ia[tr & (y == 1)], isp[tr & (y == 1)]), 1); np.add.at(cg, (ia[tr & (y == 2)], isp[tr & (y == 2)]), 1)
    ov_cell = (np.minimum(cu, cg) >= 5) & (np.minimum(cu, cg) / np.maximum(cu + cg, 1) >= .10)
    ov = ov_cell[ia, isp] & (y > 0)
    return dict(seed=seed, rng=rng, NE=NE, N=N, nt=nt, sat_ids=sel, Xc=Xc, M=M, mu=mu, sd=sd, y=y, ent=ent, snap=snap, cls_e=cls_e, sub_e=sub_e,
                tr=tr, va=va, sel=sl_, te=te, ov=ov, n_pref=n_pref, src=src, dst=dst, fl=fl, eb=eb, split_e=split_e,
                lat=la_m.T[tt].reshape(N), lon=lo_m.T[tt].reshape(N), alt=a_now.reshape(N), spd=s0.reshape(N),
                t_knn=float(np.mean(t_knn)), ov_cell=ov_cell, sig=sig, scenario=scenario,
                LAT_T=lat, LON_T=lon, ALT_T=alt, LAT_M=la_m, LON_M=lo_m, ALT_M=al_m)


def assemble(D, cols=None, M=None, stats_=None):
    cols = list(range(NF)) if cols is None else cols; M = D["M"] if M is None else M
    mu, sd = (D["mu"], D["sd"]) if stats_ is None else stats_
    Z = ((D["Xc"][:, cols] - mu[cols]) / sd[cols]) * (1 - M[:, cols])
    return np.concatenate([Z, M[:, cols]], 1).astype(np.float32)


def cols_of(groups):
    return sorted(sum([GRP[g] for g in groups], []))


class Ops:

    def __init__(s, src, dst, eb, n):
        s.n = n; s.src = torch.as_tensor(src, dtype=torch.long, device=DEV); s.dst = torch.as_tensor(dst, dtype=torch.long, device=DEV)
        s.eb = torch.as_tensor(eb, dtype=torch.float32, device=DEV); s.deg = torch.bincount(s.src, minlength=n).float()
        lp = torch.arange(n, device=DEV); i = torch.cat([s.src, lp]); j = torch.cat([s.dst, lp]); d = s.deg + 1
        s.A = torch.sparse_coo_tensor(torch.stack([i, j]), (d[i] * d[j]).rsqrt(), (n, n)).coalesce()
        s.Am = torch.sparse_coo_tensor(torch.stack([s.src, s.dst]), 1.0 / s.deg.clamp(min=1)[s.src], (n, n)).coalesce()

    def edge_attr(s, x):
        return torch.cat([s.eb[:, :2], (x[s.dst, 3] - x[s.src, 3]).unsqueeze(1), (x[s.dst, 4] - x[s.src, 4]).unsqueeze(1), s.eb[:, 2:]], 1)


def make_ops(D, mode="both", n_nodes=None, offset=0, rng=None):
    src, dst, fl, eb = D["src"], D["dst"], D["fl"], D["eb"]
    m = np.ones(len(src), bool)
    if mode == "3d": m = (fl & 1) > 0
    elif mode == "gt": m = (fl & 2) > 0
    elif mode == "none": m = np.zeros(len(src), bool)
    n_nodes = D["N"] if n_nodes is None else n_nodes
    m &= (src >= offset) & (src < offset + n_nodes)
    s_, d_, e_ = src[m] - offset, dst[m] - offset, eb[m]
    if mode == "random":
        r = rng or np.random.default_rng(0)
        snap_start = (s_ // D["NE"]) * D["NE"]; d_ = snap_start + r.integers(0, D["NE"], len(s_))
        s_, d_, e_ = np.r_[s_, d_], np.r_[d_, s_], np.r_[e_, e_]
    return Ops(s_, d_, e_, n_nodes)


def get_ops(D, mode="both"):
    key = "ops_" + mode
    if key not in D:
        D[key] = (make_ops(D, mode, D["n_pref"]), make_ops(D, mode, D["N"]))
    return D[key]


class MLP(nn.Module):
    def __init__(s, d, h=64, out=3, p=.2):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.ELU(), nn.Dropout(p), nn.Linear(h, h), nn.LayerNorm(h), nn.ELU(), nn.Dropout(p), nn.Linear(h, out))
    def prep(s, x, ops): return x
    def sel(s, z, i): return z[i]
    def forward(s, z): return s.net(z)


class GCNRes(nn.Module):
    def __init__(s, d, h=64, out=3, p=.2, L=3):
        super().__init__()
        s.lin = nn.ModuleList([nn.Linear(d if i == 0 else h, h) for i in range(L)]); s.bn = nn.ModuleList([nn.BatchNorm1d(h) for _ in range(L)])
        s.res = nn.ModuleList([nn.Linear(d, h, bias=False) if i == 0 else nn.Identity() for i in range(L)]); s.dr = nn.Dropout(p); s.cls = nn.Linear(h, out)
    def prep(s, x, ops): return (x, ops)
    def forward(s, z):
        x, ops = z; h = x
        for l, b, r in zip(s.lin, s.bn, s.res):
            h = s.dr(F.elu(b(torch.sparse.mm(ops.A, l(h)))) + r(h))
        return s.cls(h)


class SAGE(nn.Module):
    def __init__(s, d, h=64, out=3, p=.2, L=3):
        super().__init__()
        s.ls = nn.ModuleList([nn.Linear(d if i == 0 else h, h) for i in range(L)]); s.ln = nn.ModuleList([nn.Linear(d if i == 0 else h, h, bias=False) for i in range(L)])
        s.bn = nn.ModuleList([nn.BatchNorm1d(h) for _ in range(L)]); s.dr = nn.Dropout(p); s.cls = nn.Linear(h, out)
    def prep(s, x, ops): return (x, ops)
    def forward(s, z):
        x, ops = z; h = x
        for a, b, bn in zip(s.ls, s.ln, s.bn):
            h = s.dr(F.elu(bn(a(h) + b(torch.sparse.mm(ops.Am, h)))))
        return s.cls(h)


class EdgeMPNN(nn.Module):
    def __init__(s, d, h=48, he=24, out=3, p=.2, L=2):
        super().__init__()
        s.ne = nn.Linear(d, h); s.ee = nn.Linear(6, he)
        s.eu = nn.ModuleList([nn.Sequential(nn.Linear(2 * h + he, he), nn.ELU()) for _ in range(L)])
        s.nu = nn.ModuleList([nn.Sequential(nn.Linear(h + he, h), nn.LayerNorm(h), nn.ELU()) for _ in range(L)])
        s.cls = nn.Sequential(nn.Dropout(p), nn.Linear(h, out))
    def prep(s, x, ops): return (x, ops, ops.edge_attr(x))
    def forward(s, z):
        x, ops, ea = z; h = F.elu(s.ne(x)); e = F.elu(s.ee(ea)); dg = ops.deg.clamp(min=1).unsqueeze(1)
        for eu, nu in zip(s.eu, s.nu):
            e = e + eu(torch.cat([h[ops.src], h[ops.dst], e], 1))
            agg = torch.zeros(h.size(0), e.size(1), device=h.device).index_add_(0, ops.src, e) / dg
            h = h + nu(torch.cat([h, agg], 1))
        return s.cls(h)


class SignLite(nn.Module):
    def __init__(s, d, h=64, out=3, p=.2, hops=2):
        super().__init__()
        s.hops = hops
        s.enc = nn.ModuleList([nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.ELU()) for _ in range(hops + 1)])
        s.mlp = nn.Sequential(nn.Dropout(p), nn.Linear((hops + 1) * h, h), nn.LayerNorm(h), nn.ELU(), nn.Dropout(p)); s.cls = nn.Linear(h, out)
    def prep(s, x, ops):
        zs, cur = [x], x
        for _ in range(s.hops):
            cur = torch.sparse.mm(ops.A, cur); zs.append(cur)
        return zs
    def sel(s, z, i): return [q[i] for q in z]
    def forward(s, z, emb=False):
        h = s.mlp(torch.cat([e(zz) for e, zz in zip(s.enc, z)], 1)); return h if emb else s.cls(h)


def nparams(m): return sum(p.numel() for p in m.parameters())


def macro_f1_t(pred, y, C=3):
    f = []
    for c in range(C):
        tp = ((pred == c) & (y == c)).sum().float(); fp = ((pred == c) & (y != c)).sum().float(); fn = ((pred != c) & (y == c)).sum().float()
        f.append(2 * tp / (2 * tp + fp + fn).clamp(min=1))
    return torch.stack(f).mean().item()


def fit(model, z, y, tr, va, cw, kd=None, epochs=None, seed=0):
    c = CFG; dec = hasattr(model, "sel"); set_seed(seed)
    epochs = epochs or (c["epochs"] if dec else c["epochs_gnn"]); pat = c["patience"] if dec else c["patience_gnn"]
    npf = y.shape[0]; trm = torch.zeros(npf, device=DEV); trm[tr] = 1.0
    pool = torch.arange(npf, device=DEV) if kd is not None else tr
    spe = math.ceil(len(pool) / c["batch"]) if dec else 1
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=epochs * spe)
    best_f, best_l, best_sd, bad = -1, 1e9, None, 0; hist = dict(loss=[], val_loss=[], val_f1=[])
    sync(); t0 = time.perf_counter()
    for ep in range(epochs):
        model.train(); ls = []
        if dec:
            for b_ in pool[torch.randperm(len(pool), device=DEV)].split(c["batch"]):
                opt.zero_grad(); out = model(model.sel(z, b_)); w = cw[y[b_]] * trm[b_]
                loss = (F.cross_entropy(out, y[b_], reduction="none") * w).sum() / w.sum().clamp(min=1e-6)
                if kd is not None:
                    loss = .5 * loss + .5 * F.kl_div(F.log_softmax(out, 1), kd[b_], reduction="batchmean")
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); ls.append(loss.item())
        else:
            opt.zero_grad(); out = model(z); loss = F.cross_entropy(out[tr], y[tr], weight=cw)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); ls.append(loss.item())
        model.eval()
        with torch.no_grad():
            o = model(z); vl = F.cross_entropy(o[va], y[va]).item(); vf = macro_f1_t(o[va].argmax(1), y[va])
        hist["loss"].append(float(np.mean(ls))); hist["val_loss"].append(vl); hist["val_f1"].append(vf)
        if vf > best_f + 1e-6 or (abs(vf - best_f) <= 1e-6 and vl < best_l):
            best_f, best_l, best_sd, bad = vf, vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= pat: break
    sync(); model.load_state_dict(best_sd); model.eval()
    return dict(hist=hist, train_s=time.perf_counter() - t0, epochs=len(hist["loss"]), val_f1=best_f)


@torch.no_grad()
def logits_of(model, x, ops):
    model.eval(); return model(model.prep(x, ops))


def metrics(pred, y, te, ov):
    p, t = pred[te], y[te]; cm = confusion_matrix(t, p, labels=[0, 1, 2]); rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
    o = ov[te]; ov_acc = float((p[o] == t[o]).mean()) if o.sum() > 0 else np.nan
    return dict(acc=float((p == t).mean()), f1=float(f1_score(t, p, average="macro", labels=[0, 1, 2], zero_division=0)),
                rec0=rec[0], rec1=rec[1], rec2=rec[2], ov_acc=ov_acc, ov_n=int(o.sum()), ov_k=int((p[o] == t[o]).sum()),
                non_ov_acc=float((p[~o] == t[~o]).mean()), cm=cm)


def f1_on(D, mask, pred):
    return float(f1_score(D["y"][mask], pred[mask], average="macro", labels=[0, 1, 2], zero_division=0))


class SK:
    def __init__(s, clf, cols): s.clf, s.cols = clf, cols
    def predict(s, x): return s.clf.predict(x[:, s.cols])


class GSK(SK):
    def __init__(s, clf, ops): super().__init__(clf, None); s.ops = ops
    def feats(s, x_np, ops=None):
        x = torch.tensor(x_np, device=DEV); A = (ops or s.ops).A; a1 = torch.sparse.mm(A, x); a2 = torch.sparse.mm(A, a1)
        return torch.cat([x, a1, a2], 1).cpu().numpy()
    def predict(s, x, ops=None): return s.clf.predict(s.feats(x, ops))


def class_weights(y, tr):
    cnt = torch.bincount(y[tr], minlength=3).float(); return (len(y[tr]) / (3 * cnt.clamp(min=1))).to(DEV)


def predict_any(mdl, xnp, ops):
    return mdl.predict(xnp) if isinstance(mdl, SK) else logits_of(mdl, torch.tensor(xnp, device=DEV), ops).argmax(1).cpu().numpy()


K_CAND, CAP, ELEV_MIN, ELEV_CAND_MIN = 16, 2, 25.0, 20.0
POLICY = "greedy"
L_MAXEL, L_DWELL, L_PAIR, L_CONT, L_GNN, L_GNNC, L_REF = (
    "Max-elevation rule", "Elevation+dwell rule (no capacity)", "Pair-GBDT (pair features only)",
    "Pair-GBDT + contention aggregates", "Bipartite edge-update GNN", "Bipartite GNN + contention feats",
    "Known-policy solver (measured data)")
LPN = [L_MAXEL, L_DWELL, L_PAIR, L_CONT, L_GNN, L_GNNC, L_REF]
LEARNED = [L_PAIR, L_CONT, L_GNN, L_GNNC]
LP_COL = ["#999999", "#56B4E9", "#E69F00", "#D55E00", "#009E73", "#CC79A7", "#000000"]


def elev_dist(U, S):
    un = np.linalg.norm(U, axis=1); dot = U @ S.T; sn2 = (S * S).sum(1)
    d = np.sqrt(np.maximum(un[:, None] ** 2 + sn2[None, :] - 2 * dot, 1e-6))
    return np.degrees(np.arcsin(np.clip((dot / un[:, None] - un[:, None]) / d, -1, 1))), d


def dwell_of(el, el_prev, dt):
    rate = (el - el_prev) / dt
    return np.where(rate < -1e-6, (el - ELEV_MIN) / np.maximum(-rate, 1e-6), 300.0).clip(0, 300)


def util_of(el, el_prev, dt):
    return el / 90 + 0.6 * dwell_of(el, el_prev, dt) / 300


def util_alt(el, el_prev, dt):
    return 0.3 * el / 90 + dwell_of(el, el_prev, dt) / 300


def _serve_greedy(Et, Ep, dt, cap):
    nu, ns = Et.shape
    U, S = np.nonzero(Et >= ELEV_MIN)
    val = util_of(Et[U, S], Ep[U, S], dt)
    o = np.lexsort((S, U, -val))
    load = np.zeros(ns, int); choice = -np.ones(nu, int)
    for u, s in zip(U[o].tolist(), S[o].tolist()):
        if choice[u] < 0 and load[s] < cap:
            choice[u] = s; load[s] += 1
    util = np.where(Et >= ELEV_MIN, util_of(Et, Ep, dt), -np.inf)
    return choice, util.argmax(1)


def _serve_deferred(Et, Ep, dt, cap):
    nu, ns = Et.shape
    U, S = np.nonzero(Et >= ELEV_MIN)
    val = util_alt(Et[U, S], Ep[U, S], dt)
    o = np.lexsort((S, -val, U)); U, S, val = U[o], S[o], val[o]
    ar = np.arange(nu); end = np.searchsorted(U, ar, "right"); ptr = np.searchsorted(U, ar, "left")
    assign = -np.ones(nu, int); aval = np.zeros(nu)
    while True:
        prop = np.where((assign < 0) & (ptr < end))[0]
        if len(prop) == 0:
            break
        held = np.where(assign >= 0)[0]
        cu = np.concatenate([held, prop]); cs = np.concatenate([assign[held], S[ptr[prop]]]); cv = np.concatenate([aval[held], val[ptr[prop]]])
        o2 = np.lexsort((cu, -cv, cs)); cu, cs, cv = cu[o2], cs[o2], cv[o2]
        rank = np.arange(len(cs)) - np.searchsorted(cs, cs, "left"); keep = rank < cap
        assign[cu[keep]] = cs[keep]; aval[cu[keep]] = cv[keep]
        rej = cu[~keep]; assign[rej] = -1; ptr[rej] += 1
    util = np.where(Et >= ELEV_MIN, util_alt(Et, Ep, dt), -np.inf)
    return assign, util.argmax(1)


def serve_policy(Et, Ep, dt, rng=None, cap=None, policy=None):
    cap = CAP if cap is None else cap; policy = POLICY if policy is None else policy
    if policy == "greedy":
        return _serve_greedy(Et, Ep, dt, cap)
    if policy == "deferred":
        return _serve_deferred(Et, Ep, dt, cap)
    raise AssertionError(f"unknown serving policy {policy!r}")


def assert_da_stable(Et, Ep, dt, choice, cap):
    nu, ns = Et.shape
    U, S = np.nonzero(Et >= ELEV_MIN); val = util_alt(Et[U, S], Ep[U, S], dt)
    ui = np.where(choice >= 0)[0]
    cur = np.full(nu, -np.inf); cur[ui] = util_alt(Et[ui, choice[ui]], Ep[ui, choice[ui]], dt)
    ld = np.bincount(choice[ui], minlength=ns); minv = np.full(ns, np.inf); np.minimum.at(minv, choice[ui], cur[ui])
    pr = val > cur[U] + 1e-12
    assert (ld[S[pr]] >= cap).all() and (minv[S[pr]] >= val[pr] - 1e-9).all(), "deferred-acceptance matching is not stable (blocking pair found)"


def assert_valid_matching(Et, choice, cap):
    ns = Et.shape[1]; ui = np.where(choice >= 0)[0]
    ld = np.bincount(choice[ui], minlength=ns)
    assert ld.max(initial=0) <= cap, "satellite capacity violated"
    assert (Et[ui, choice[ui]] >= ELEV_MIN).all(), "user assigned below elevation mask"
    assert not ((Et[choice < 0] >= ELEV_MIN) & (ld[None, :] < cap)).any(), "matching is not maximal (an unassigned user still sees a free satellite)"


def _selftest_policies():
    Et = np.array([[60., 40.], [50., 45.], [30., -10.]])
    for pol in ("greedy", "deferred"):
        ch, _ = serve_policy(Et, Et.copy(), 60.0, cap=1, policy=pol)
        assert ch.tolist() == [0, 1, -1], f"{pol} self-test (cap=1) failed: {ch.tolist()}"
        ch, _ = serve_policy(Et, Et.copy(), 60.0, cap=1, policy=pol); assert ch.tolist() == [0, 1, -1], f"{pol} not deterministic"
        ch, _ = serve_policy(Et, Et.copy(), 60.0, cap=2, policy=pol)
        assert ch.tolist() == [0, 0, -1], f"{pol} self-test (cap=2) failed: {ch.tolist()}"
        ch, _ = serve_policy(Et, Et.copy(), 60.0, cap=3, policy=pol)
        assert ch.tolist() == [0, 0, 0], f"{pol} self-test (cap=3) failed: {ch.tolist()}"

    def rand_case(r):
        E = r.uniform(-10, 80, (60, 25)); Ep = E + r.uniform(-20, 20, E.shape)
        return E, Ep

    r = np.random.default_rng(0)
    for _ in range(20):
        E, Ep = rand_case(r)
        for cap in (1, 2, 3):
            for pol in ("greedy", "deferred"):
                ch, _ = serve_policy(E, Ep, 60.0, cap=cap, policy=pol); assert_valid_matching(E, ch, cap)
                if pol == "deferred":
                    assert_da_stable(E, Ep, 60.0, ch, cap)
    nd = 0
    for _ in range(20):
        E, Ep = rand_case(r)
        a, _ = serve_policy(E, Ep, 60.0, cap=1, policy="greedy"); b, _ = serve_policy(E, Ep, 60.0, cap=1, policy="deferred"); nd += int((a != b).sum())
    assert nd > 0, "greedy and deferred policies are identical on random data"
    print(f"policy self-test OK (greedy vs deferred differ on {nd} user assignments in the random test)")


_selftest_policies()


def build_lp(D, seed):
    c = CFG; T, dt, W = c["T"], c["dt_s"], c["win"]; rng = np.random.default_rng(5000 + seed)
    uidx = np.where(D["cls_e"] > 0)[0]; Un = len(uidx); Sn = len(EPH["lat"])
    sla, slo, sal = measure(EPH["lat"], EPH["lon"], EPH["alt"], rng, D["sig"], c["alt_noise_frac"])
    FB, CT, VALID, CAND, LAB, UM, DEM, SN = [], [], [], [], [], [], [], []; prev = None; blocked = []; REF = []
    for t in range(W - 2, T):
        Ut = geodetic_to_ecef(D["LAT_T"][uidx, t], D["LON_T"][uidx, t], D["ALT_T"][uidx, t]); St = geodetic_to_ecef(EPH["lat"][:, t], EPH["lon"][:, t], EPH["alt"][:, t])
        Um = geodetic_to_ecef(D["LAT_M"][uidx, t], D["LON_M"][uidx, t], D["ALT_M"][uidx, t]); Sm = geodetic_to_ecef(sla[:, t], slo[:, t], sal[:, t])
        Et, _ = elev_dist(Ut, St); Em, Dm = elev_dist(Um, Sm)
        if prev is not None:
            Ept, Epm = prev; choice, pref = serve_policy(Et, Ept, dt)
            ref_choice, _ = serve_policy(Em, Epm, dt)
            _c2, _ = serve_policy(Et, Ept, dt); assert (_c2 == choice).all(), "serving policy is not deterministic"
            assert_valid_matching(Et, choice, CAP)
            if POLICY == "deferred":
                assert_da_stable(Et, Ept, dt, choice, CAP)
            idx = np.argpartition(-Em, K_CAND, axis=1)[:, :K_CAND]; o = np.argsort(-np.take_along_axis(Em, idx, 1), axis=1); cand = np.take_along_axis(idx, o, 1)
            et = np.take_along_axis(Em, cand, 1); ep = np.take_along_axis(Epm, cand, 1); dm = np.take_along_axis(Dm, cand, 1)
            valid = et >= ELEV_CAND_MIN
            um = np.where(valid, np.where(et >= ELEV_MIN, util_of(et, ep, dt), -1.0), -2.0)
            lab = np.full(Un, -1); match = (cand == choice[:, None]) & valid; found = match.any(1) & (choice >= 0); lab[found] = match[found].argmax(1)
            rmatch = (cand == ref_choice[:, None]) & valid; rlab = np.full(Un, -1); rf = rmatch.any(1) & (ref_choice >= 0)
            rlab[rf] = rmatch[rf].argmax(1); REF.append(rlab)
            blocked.append(float((choice[choice >= 0] != pref[choice >= 0]).mean()))
            fs, fu = cand[valid], um[valid]; order = np.lexsort((-fu, fs)); ss = fs[order]
            rk = np.empty(len(ss)); rk[order] = np.arange(len(ss)) - np.searchsorted(ss, ss, "left")
            dem_all = np.bincount(fs, minlength=Sn); dem = np.zeros((Un, K_CAND)); dem[valid] = dem_all[fs]
            rank = np.zeros((Un, K_CAND)); rank[valid] = rk
            pc = np.bincount(cand[np.arange(Un), um.argmax(1)][valid.any(1)], minlength=Sn); prefcnt = np.where(valid, pc[cand], 0)
            fu_o = fu[order]; sat_max = np.full(Sn, -np.inf); np.maximum.at(sat_max, fs, fu)
            first = np.r_[True, ss[1:] != ss[:-1]]; i0 = np.where(first)[0]; nx = i0 + 1; okk = nx < len(ss)
            okk[okk] &= ss[nx[okk]] == ss[i0[okk]]
            sat_2nd = np.full(Sn, -np.inf); sat_2nd[ss[i0[okk]]] = fu_o[nx[okk]]
            comp_best = np.where(fu >= sat_max[fs] - 1e-12, sat_2nd[fs], sat_max[fs])
            margin = np.clip(np.where(np.isfinite(comp_best), fu - comp_best, 1.0), -2.0, 2.0)
            marg = np.zeros((Un, K_CAND)); marg[valid] = margin
            own_best = np.where(valid, um, -np.inf).max(1, keepdims=True)
            gap_own = np.where(valid, np.clip(um - own_best, -2.0, 0.0), 0.0)
            mutual = (valid & (um >= own_best - 1e-12) & (um >= sat_max[cand] - 1e-12)).astype(float)
            ct = np.stack([np.log1p(dem), rank / 5.0, rank / np.maximum(dem, 1), np.log1p(prefcnt), marg, gap_own, mutual], -1)
            urank = np.argsort(np.argsort(-um, axis=1), axis=1) / K_CAND
            ualt = np.log1p(D["ALT_M"][uidx, t])[:, None] * np.ones((1, K_CAND))
            fb = np.stack([et / 90, (et - ep) / (dt / 60.0) / 10.0, dm / 1000.0, np.tile(np.arange(K_CAND) / K_CAND, (Un, 1)), ualt, um, urank], -1)
            FB.append(fb * valid[..., None]); CT.append(ct * valid[..., None]); VALID.append(valid); CAND.append(cand); LAB.append(lab); UM.append(um); DEM.append(dem); SN.append(t)
        prev = (Et, Em)
    A = lambda L: np.stack(L).astype(np.float32 if L[0].dtype.kind == "f" else L[0].dtype)
    LP = dict(FB=A(FB), CT=A(CT), VALID=np.stack(VALID), CAND=np.stack(CAND), LAB=np.stack(LAB), REF=np.stack(REF), UM=A(UM), DEM=A(DEM), snaps=np.array(SN),
              code=D["split_e"][uidx], Un=Un, Sn=Sn, uidx=uidx, policy_blocked=float(np.mean(blocked)))
    nS = len(SN); past = LP["snaps"] <= c["t_train_last"]; code_row = np.tile(LP["code"], nS); past_row = np.repeat(past, Un); lab_f = LP["LAB"].reshape(-1); has = lab_f >= 0
    LP.update(tr_m=has & (code_row == 0) & past_row, es_m=has & (code_row == 1) & past_row, te_m=has & (code_row == 2) & ~past_row,
              label_cov=float(has.sum() / max(1, (LP["VALID"].reshape(-1, K_CAND).any(1)).sum())))
    return LP


def topk_scores(sc, valid, lab):
    sc = np.where(valid, sc, -np.inf); order = np.argsort(-sc, axis=1)
    return float((order[:, 0] == lab).mean()), float((order[:, :3] == lab[:, None]).any(1).mean()), (order[:, 0] == lab)


def lp_gbdt(LP, use_cont, seed):
    K = K_CAND; X = np.concatenate([LP["FB"], LP["CT"]], -1) if use_cont else LP["FB"]; X = X.reshape(-1, K, X.shape[-1]); lab_f = LP["LAB"].reshape(-1)
    tr = np.where(LP["tr_m"])[0]; Xtr = X[tr].reshape(-1, X.shape[-1]); v = LP["VALID"].reshape(-1, K)[tr].reshape(-1); y = (np.arange(K)[None, :] == lab_f[tr][:, None]).reshape(-1)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, early_stopping=True, random_state=seed).fit(Xtr[v], y[v])
    te = np.where(LP["te_m"])[0]; sc = clf.predict_proba(X[te].reshape(-1, X.shape[-1]))[:, 1].reshape(len(te), K)
    return clf, X, sc


class LinkGNN(nn.Module):
    def __init__(s, f, h=64, L=3):
        super().__init__()
        s.h = h; s.ee = nn.Linear(f, h)
        s.su = nn.ModuleList([nn.Sequential(nn.Linear(2 * h + 1, h), nn.ELU()) for _ in range(L)])
        s.uu = nn.ModuleList([nn.Sequential(nn.Linear(2 * h + 1, h), nn.ELU()) for _ in range(L)])
        s.eu = nn.ModuleList([nn.Sequential(nn.Linear(3 * h, h), nn.ELU()) for _ in range(L)]); s.out = nn.Linear(h, 1)
    def forward(s, G):
        f, si, ui, m, n_s, n_u = G["f"], G["s"], G["u"], G["m"], G["n_s"], G["n_u"]; dv = f.device
        e = F.elu(s.ee(f)); mm = m.unsqueeze(1)
        cs = torch.zeros(n_s, device=dv).index_add_(0, si, m); cu = torch.zeros(n_u, device=dv).index_add_(0, ui, m)
        ls, lu = torch.log1p(cs).unsqueeze(1), torch.log1p(cu).unsqueeze(1)
        hs = torch.zeros(n_s, s.h, device=dv); hu = torch.zeros(n_u, s.h, device=dv)
        for su, uu, eu in zip(s.su, s.uu, s.eu):
            ms = torch.zeros(n_s, s.h, device=dv).index_add_(0, si, e * mm) / cs.clamp(min=1).unsqueeze(1)
            mu_ = torch.zeros(n_u, s.h, device=dv).index_add_(0, ui, e * mm) / cu.clamp(min=1).unsqueeze(1)
            hs = su(torch.cat([hs, ms, ls], 1)); hu = uu(torch.cat([hu, mu_, lu], 1))
            e = e + eu(torch.cat([e, hs[si], hu[ui]], 1))
        return s.out(e).squeeze(1).view(n_u, K_CAND)


def lp_graph(LP, FBs, snap_idx):
    nsel = len(snap_idx); Un, Sn, K = LP["Un"], LP["Sn"], K_CAND
    valid = LP["VALID"][snap_idx]; cand = LP["CAND"][snap_idx]
    key = (np.arange(nsel)[:, None, None] * Sn + cand).reshape(-1); vf = valid.reshape(-1)
    uniq, inv = np.unique(key[vf], return_inverse=True); sidx = np.zeros(len(key), np.int64); sidx[vf] = inv
    return dict(f=torch.tensor(FBs[snap_idx].reshape(-1, FBs.shape[-1]), device=DEV, dtype=torch.float32), s=torch.as_tensor(sidx, device=DEV),
                u=torch.as_tensor(np.repeat(np.arange(nsel * Un), K), device=DEV), m=torch.tensor(vf.astype(np.float32), device=DEV),
                n_s=int(len(uniq)), n_u=nsel * Un, valid=torch.tensor(valid.reshape(-1, K), device=DEV))


def lp_gnn(LP, use_cont, seed):
    c = CFG; K = K_CAND; Un = LP["Un"]; nS = len(LP["snaps"]); te = np.where(LP["te_m"])[0]; lab_f = LP["LAB"].reshape(-1)
    vte = LP["VALID"].reshape(-1, K)[te]; lte = lab_f[te]
    X = np.concatenate([LP["FB"], LP["CT"]], -1) if use_cont else LP["FB"]
    set_seed(seed); trv = LP["VALID"].reshape(-1, K)[LP["tr_m"]]; flat = X.reshape(-1, K, X.shape[-1])[LP["tr_m"]][trv]
    mu_, sd_ = flat.mean(0), flat.std(0) + 1e-6; Xs = (((X - mu_) / sd_) * LP["VALID"][..., None]).astype(np.float32)
    past = LP["snaps"] <= c["t_train_last"]; tr_s, te_s = np.where(past)[0], np.where(~past)[0]
    Gtr, Gte = lp_graph(LP, Xs, tr_s), lp_graph(LP, Xs, te_s)
    lab_tr = torch.tensor(LP["LAB"][tr_s].reshape(-1), device=DEV); trm = torch.tensor(LP["tr_m"][:len(tr_s) * Un], device=DEV); esm = torch.tensor(LP["es_m"][:len(tr_s) * Un], device=DEV)
    model = LinkGNN(Xs.shape[-1]).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["lp_epochs"])
    best, best_sd, bad, ep_run = -1, None, 0, 0
    for ep in range(c["lp_epochs"]):
        model.train(); opt.zero_grad(); lg = model(Gtr).masked_fill(~Gtr["valid"], -1e9); loss = F.cross_entropy(lg[trm], lab_tr[trm]); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); model.eval(); ep_run = ep + 1
        with torch.no_grad():
            le = model(Gtr).masked_fill(~Gtr["valid"], -1e9); acc = (le[esm].argmax(1) == lab_tr[esm]).float().mean().item()
        if acc > best + 1e-6: best, best_sd, bad = acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= c["lp_patience"]: break
    model.load_state_dict(best_sd); model.eval()
    with torch.no_grad():
        lg = model(Gte).masked_fill(~Gte["valid"], -1e9).cpu().numpy()
    rows_te = np.where(LP["te_m"][len(tr_s) * Un:])[0]; assert len(rows_te) == len(te), "GNN test-row alignment broken"
    a1, a3, ok = topk_scores(lg[rows_te], vte, lte)
    G1 = lp_graph(LP, Xs, np.array([nS - 1])); tm = []
    with torch.no_grad():
        for _ in range(10):
            sync(); t0 = time.perf_counter(); model(G1); sync(); tm.append((time.perf_counter() - t0) * 1e3)
    return a1, a3, ok, float(np.median(tm)), ep_run


def lp_run(LP, seed):
    c = CFG; K = K_CAND; res = {}; diag = {}; te = np.where(LP["te_m"])[0]; lab_f = LP["LAB"].reshape(-1); nS = len(LP["snaps"]); Un = LP["Un"]
    vte = LP["VALID"].reshape(-1, K)[te]; lte = lab_f[te]; dem_pref = LP["DEM"].reshape(-1, K)[te][np.arange(len(te)), LP["UM"].reshape(-1, K)[te].argmax(1)]
    for nm, sc in [(L_MAXEL, np.tile(-np.arange(K, dtype=float), (len(te), 1))), (L_DWELL, LP["UM"].reshape(-1, K)[te])]:
        a1, a3, ok = topk_scores(sc, vte, lte); res[nm] = dict(top1=a1, top3=a3, lat_ms=0.0); diag[nm] = ok
    for nm, use_cont in [(L_PAIR, False), (L_CONT, True)]:
        clf, X, sc = lp_gbdt(LP, use_cont, seed); a1, a3, ok = topk_scores(sc, vte, lte)
        last = np.arange((nS - 1) * Un, nS * Un); Xl = X[last].reshape(-1, X.shape[-1]); tm = []
        for _ in range(5):
            t0 = time.perf_counter(); clf.predict_proba(Xl); tm.append((time.perf_counter() - t0) * 1e3)
        res[nm] = dict(top1=a1, top3=a3, lat_ms=float(np.median(tm))); diag[nm] = ok
    for nm, use_cont in [(L_GNN, False), (L_GNNC, True)]:
        a1, a3, ok, lat, ep_run = lp_gnn(LP, use_cont, seed); res[nm] = dict(top1=a1, top3=a3, lat_ms=lat, epochs=ep_run); diag[nm] = ok
    ref_ = LP["REF"].reshape(-1)[te]; okr = (ref_ == lte)
    res[L_REF] = dict(top1=float(okr.mean()), top3=float(okr.mean()), lat_ms=0.0); diag[L_REF] = okr
    return res, dict(ok=diag, dem_pref=dem_pref)


print("\n[1/10] Selecting SIGN-Lite hops/hidden on held-out selection seeds (selection-entity F1 only) ...")
GRID = [(h, hd) for h in (1, 2, 3) for hd in (64, 128)]
grid_rows = []
for gs in range(CFG["n_grid_seeds"]):
    Dg = build_dataset(100 + gs); xg = torch.tensor(assemble(Dg), device=DEV); yg = torch.tensor(Dg["y"], device=DEV)
    ot, oa = get_ops(Dg); npg = Dg["n_pref"]
    tr_i, va_i = torch.tensor(np.where(Dg["tr"][:npg])[0], device=DEV), torch.tensor(np.where(Dg["va"][:npg])[0], device=DEV)
    cw = class_weights(yg[:npg], tr_i)
    for hops, hd in GRID:
        m = SignLite(xg.shape[1], hd, hops=hops).to(DEV)
        info = fit(m, m.prep(xg[:npg], ot), yg[:npg], tr_i, va_i, cw, epochs=min(CFG["epochs"], 60), seed=gs)
        pr = logits_of(m, xg[:npg], ot).argmax(1).cpu().numpy(); sm_ = Dg["sel"][:npg]
        grid_rows.append(dict(hops=hops, hidden=hd, seed=gs, es_f1=info["val_f1"], sel_f1=f1_on(dict(y=Dg["y"][:npg]), sm_, pr), params=nparams(m)))
    del Dg, xg, yg
grid = pd.DataFrame(grid_rows).groupby(["hops", "hidden"]).agg(sel_f1=("sel_f1", "mean"), es_f1=("es_f1", "mean"), params=("params", "first")).reset_index()
best_cfg = grid.sort_values(["sel_f1", "params"], ascending=[False, True]).iloc[0]
BEST_HOPS, BEST_H = int(best_cfg.hops), int(best_cfg.hidden)
print(f"selected: hops={BEST_HOPS}, hidden={BEST_H} (selection-entity macro-F1={best_cfg.sel_f1:.4f})")
grid.to_csv(os.path.join(OUT, "table_hparam_grid_selection.csv"), index=False)

print(f"\n[2/10] Main experiment (scenario = {CFG['scenario']}) ...")
SIGN = "SIGN-Lite (graph-propagated)"
NAMES = ["Altitude-only tree", "Speed-only tree", "GBDT (tabular)", "MLP (no graph)", "GCN-3L+Res (original)", "GraphSAGE",
         "EdgeMPNN (ENGNN-style)", SIGN, "GBDT+graph features", "GLNN student (EdgeMPNN->MLP)", "GLNN student (GBDT+graph->MLP)"]
RES = {n: [] for n in NAMES}; TRAINED = {}; PREDS = {}; HIST = {}; DATA = {}; TIMES = {n: [] for n in NAMES}
for seed in range(CFG["n_seeds"]):
    D = build_dataset(seed); DATA[seed] = D; N, npf = D["N"], D["n_pref"]
    xnp = assemble(D); x = torch.tensor(xnp, device=DEV); y = torch.tensor(D["y"], device=DEV)
    ot, oa = get_ops(D); tr_i = torch.tensor(np.where(D["tr"][:npf])[0], device=DEV); va_i = torch.tensor(np.where(D["va"][:npf])[0], device=DEV)
    cw = class_weights(y[:npf], tr_i); d_in = x.shape[1]; trn = np.where(D["tr"])[0]
    for nm, cols in [("Altitude-only tree", [3, 3 + NF]), ("Speed-only tree", [4, 4 + NF])]:
        t0 = time.perf_counter(); clf = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=seed).fit(xnp[trn][:, cols], D["y"][trn])
        TIMES[nm].append(time.perf_counter() - t0); mdl = SK(clf, cols); TRAINED[(nm, seed)] = mdl; PREDS[(nm, seed)] = mdl.predict(xnp)
    t0 = time.perf_counter(); gb = HistGradientBoostingClassifier(max_iter=150, learning_rate=.1, class_weight="balanced", early_stopping=True, random_state=seed).fit(xnp[trn], D["y"][trn])
    TIMES["GBDT (tabular)"].append(time.perf_counter() - t0); TRAINED[("GBDT (tabular)", seed)] = SK(gb, list(range(d_in))); PREDS[("GBDT (tabular)", seed)] = gb.predict(xnp)
    Ftr = GSK(None, ot).feats(xnp[:npf], ot); t0 = time.perf_counter()
    gbg = HistGradientBoostingClassifier(max_iter=200, learning_rate=.08, class_weight="balanced", early_stopping=True, random_state=seed).fit(Ftr[trn], D["y"][trn])
    nm = "GBDT+graph features"; TIMES[nm].append(time.perf_counter() - t0); gsk = GSK(gbg, oa); TRAINED[(nm, seed)] = gsk; PREDS[(nm, seed)] = gsk.predict(xnp)
    facs = {"MLP (no graph)": lambda: MLP(d_in, CFG["hidden"]), "GCN-3L+Res (original)": lambda: GCNRes(d_in, CFG["hidden"]),
            "GraphSAGE": lambda: SAGE(d_in, CFG["hidden"]), "EdgeMPNN (ENGNN-style)": lambda: EdgeMPNN(d_in),
            SIGN: lambda: SignLite(d_in, BEST_H, hops=BEST_HOPS)}
    for nm, fac in facs.items():
        m = fac().to(DEV); info = fit(m, m.prep(x[:npf], ot), y[:npf], tr_i, va_i, cw, seed=seed)
        TRAINED[(nm, seed)] = m; HIST[(nm, seed)] = info["hist"]; TIMES[nm].append(info["train_s"])
        PREDS[(nm, seed)] = logits_of(m, x, oa).argmax(1).cpu().numpy()
    teacher = TRAINED[("EdgeMPNN (ENGNN-style)", seed)]; soft = F.softmax(logits_of(teacher, x[:npf], ot), 1)
    stu = MLP(d_in, 128).to(DEV); nm = "GLNN student (EdgeMPNN->MLP)"
    info = fit(stu, stu.prep(x[:npf], ot), y[:npf], tr_i, va_i, cw, kd=soft, seed=seed)
    TRAINED[(nm, seed)] = stu; HIST[(nm, seed)] = info["hist"]; TIMES[nm].append(info["train_s"]); PREDS[(nm, seed)] = logits_of(stu, x, oa).argmax(1).cpu().numpy()
    soft2 = torch.tensor(gbg.predict_proba(Ftr), dtype=torch.float32, device=DEV); stu2 = MLP(d_in, 128).to(DEV); nm = "GLNN student (GBDT+graph->MLP)"
    info = fit(stu2, stu2.prep(x[:npf], ot), y[:npf], tr_i, va_i, cw, kd=soft2, seed=seed)
    TRAINED[(nm, seed)] = stu2; HIST[(nm, seed)] = info["hist"]; TIMES[nm].append(info["train_s"]); PREDS[(nm, seed)] = logits_of(stu2, x, oa).argmax(1).cpu().numpy()
    for n_ in NAMES:
        RES[n_].append(metrics(PREDS[(n_, seed)], D["y"], D["te"], D["ov"]))
    print(f" seed {seed}: " + " | ".join(f"{n_[:14]}={RES[n_][-1]['f1']:.3f}" for n_ in NAMES))

D0 = DATA[0]
SEEDS = list(range(CFG["n_seeds"]))
SELF1 = {n: float(np.mean([f1_on(DATA[s], DATA[s]["sel"], PREDS[(n, s)]) for s in SEEDS])) for n in NAMES}
print("selection-entity macro-F1:", {k: round(v, 4) for k, v in SELF1.items()})


def agg(name, key):
    v = np.array([r[key] for r in RES[name]], float); return float(np.nanmean(v)), float(np.nanstd(v, ddof=1) if len(v) > 1 else 0), ci95(v[~np.isnan(v)])


def ov_pooled(name):
    return wilson(sum(r["ov_k"] for r in RES[name]), sum(r["ov_n"] for r in RES[name]))


print("\n[3/10] Real-time benchmark ...")


def snapshot_ops(D, i):
    a, b = i * D["NE"], (i + 1) * D["NE"]; m = (D["src"] >= a) & (D["src"] < b)
    return Ops(D["src"][m] - a, D["dst"][m] - a, D["eb"][m], D["NE"]), a, b


@torch.no_grad()
def bench(model, x, ops, reps=40):
    model.eval()
    for _ in range(5): model(model.prep(x, ops))
    ts = []
    for _ in range(reps):
        sync(); t = time.perf_counter(); model(model.prep(x, ops)); sync(); ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))


xall0 = torch.tensor(assemble(D0), device=DEV); so, a0, b0 = snapshot_ops(D0, D0["nt"] - 1); xs = xall0[a0:b0]
LAT = {}
for nm in ["MLP (no graph)", "GCN-3L+Res (original)", "GraphSAGE", "EdgeMPNN (ENGNN-style)", SIGN, "GLNN student (EdgeMPNN->MLP)", "GLNN student (GBDT+graph->MLP)"]:
    LAT[nm] = dict(zip(["median_ms", "p95_ms"], bench(TRAINED[(nm, 0)], xs, so))); LAT[nm]["params"] = nparams(TRAINED[(nm, 0)])
    LAT[nm]["us_per_node"] = LAT[nm]["median_ms"] * 1e3 / D0["NE"]
xs_np = xs.cpu().numpy()
for nm, fn in [("GBDT (tabular)", lambda: TRAINED[("GBDT (tabular)", 0)].predict(xs_np)),
               ("GBDT+graph features", lambda: TRAINED[("GBDT+graph features", 0)].predict(xs_np, so))]:
    tms = []
    for _ in range(20):
        t = time.perf_counter(); fn(); tms.append((time.perf_counter() - t) * 1e3)
    LAT[nm] = dict(median_ms=float(np.median(tms)), p95_ms=float(np.percentile(tms, 95)), params=np.nan, us_per_node=float(np.median(tms)) * 1e3 / D0["NE"])
GRAPH_MS = D0["t_knn"] * 1e3
print(f" per-snapshot graph construction (2 kd-trees, {D0['NE']} nodes): {GRAPH_MS:.1f} ms")
cand = [n for n in NAMES if "tree" not in n]
HEADLINE = max(cand, key=lambda n: SELF1[n])
rt = [n for n in cand if LAT.get(n, {}).get("median_ms", 1e9) <= 5.0]
RT_HEAD = max(rt, key=lambda n: SELF1[n]) if rt else HEADLINE
TEST_BEST = max(cand, key=lambda n: agg(n, "f1")[0])
print(f" HEADLINE (selection-entity F1) = {HEADLINE} | REAL-TIME pick = {RT_HEAD} | best on test (transparency) = {TEST_BEST}")

print("\n[4/10] Ablations ...")
ABL_SEEDS = list(range(min(3, CFG["n_seeds"])))


def run_signlite(D, cols, mode, hops, hidden, seed):
    xx = torch.tensor(assemble(D, cols), device=DEV); yy = torch.tensor(D["y"], device=DEV); npf = D["n_pref"]
    if mode == "random":
        ot, oa = make_ops(D, "random", npf, rng=np.random.default_rng(seed)), make_ops(D, "random", D["N"], rng=np.random.default_rng(seed + 1))
    else:
        ot, oa = get_ops(D, mode)
    tr_i = torch.tensor(np.where(D["tr"][:npf])[0], device=DEV); va_i = torch.tensor(np.where(D["va"][:npf])[0], device=DEV)
    m = SignLite(xx.shape[1], hidden, hops=hops).to(DEV)
    fit(m, m.prep(xx[:npf], ot), yy[:npf], tr_i, va_i, class_weights(yy[:npf], tr_i), epochs=min(CFG["epochs"], 60), seed=seed)
    return metrics(logits_of(m, xx, oa).argmax(1).cpu().numpy(), D["y"], D["te"], D["ov"])


ABL_F = []
for fname, groups in FSETS.items():
    for gname, hops in [("with graph", max(BEST_HOPS, 1)), ("no graph", 0)]:
        r = [run_signlite(DATA[s], cols_of(groups), "both", hops, BEST_H, s) for s in ABL_SEEDS]
        ABL_F.append(dict(features=fname, graph=gname, f1=np.mean([q["f1"] for q in r]), f1_sd=np.std([q["f1"] for q in r]),
                          acc=np.mean([q["acc"] for q in r]), ov_acc=np.nanmean([q["ov_acc"] for q in r])))
ABL_F = pd.DataFrame(ABL_F); ABL_F.to_csv(os.path.join(OUT, "table_ablation_features.csv"), index=False)
ABL_G = []
for mode, lab in [("none", "no edges"), ("3d", "3-D KNN only"), ("gt", "ground-track KNN only"), ("both", "3-D + ground-track"), ("random", "random edges (control)")]:
    hops = 0 if mode == "none" else max(BEST_HOPS, 1)
    r = [run_signlite(DATA[s], list(range(NF)), mode, hops, BEST_H, s) for s in ABL_SEEDS]
    ABL_G.append(dict(graph=lab, f1=np.mean([q["f1"] for q in r]), f1_sd=np.std([q["f1"] for q in r]), acc=np.mean([q["acc"] for q in r]), ov_acc=np.nanmean([q["ov_acc"] for q in r])))
ABL_G = pd.DataFrame(ABL_G); ABL_G.to_csv(os.path.join(OUT, "table_ablation_graph.csv"), index=False)

print("\n[5/10] Robustness, importance, scalability ...")
ROB_P = [0.0, 0.12, 0.25, 0.40]; ROB = {}
ROB_MODELS = ["MLP (no graph)", "GCN-3L+Res (original)", "EdgeMPNN (ENGNN-style)", SIGN, "GBDT (tabular)", "GBDT+graph features", "GLNN student (GBDT+graph->MLP)"]
for nm in ROB_MODELS:
    ROB[nm] = []
    for p in ROB_P:
        f1s = []
        for s in SEEDS:
            D = DATA[s]; Mn = (np.random.default_rng(1000 + s).random(D["Xc"].shape) < p).astype(np.float32); xn = assemble(D, None, Mn)
            pr = predict_any(TRAINED[(nm, s)], xn, get_ops(D)[1]); f1s.append(f1_on(D, D["te"], pr))
        ROB[nm].append((np.mean(f1s), np.std(f1s, ddof=1) if len(f1s) > 1 else 0))
IMP = {}
mP = TRAINED[(SIGN, 0)]; xP = assemble(D0); base = metrics(PREDS[(SIGN, 0)], D0["y"], D0["te"], D0["ov"])["f1"]; oaP = get_ops(D0)[1]; tail = np.arange(D0["n_pref"], D0["N"])
for g, cl in GRP.items():
    drops = []
    for rep in range(3):
        xp = xP.copy(); perm = np.random.default_rng(rep).permutation(tail)
        for cidx in cl:
            xp[tail, cidx] = xP[perm, cidx]; xp[tail, cidx + NF] = xP[perm, cidx + NF]
        pr = logits_of(mP, torch.tensor(xp, device=DEV), oaP).argmax(1).cpu().numpy(); drops.append(base - f1_on(D0, D0["te"], pr))
    IMP[g] = (np.mean(drops), np.std(drops))
SCAL = []
for Nn in [1000, 2000, 5000, 10000, 20000, 50000]:
    r = np.random.default_rng(0); lat_ = r.uniform(-60, 60, Nn); lon_ = r.uniform(-180, 180, Nn); alt_ = np.exp(r.uniform(-3, 6.4, Nn))
    t = time.perf_counter(); P_ = geodetic_to_ecef(lat_, lon_, alt_); Pg_ = geodetic_to_ecef(lat_, lon_, 0.0); s_, d_, f_, _, _ = knn_edges(P_, Pg_, CFG["k_nn"]); tg = (time.perf_counter() - t) * 1e3
    eb_ = np.zeros((len(s_), 4), np.float32); op = Ops(s_, d_, eb_, Nn); xr = torch.randn(Nn, 2 * NF, device=DEV); row = dict(N=Nn, edges=len(s_), graph_ms=tg)
    for nm, fac in [(SIGN, lambda: SignLite(2 * NF, BEST_H, hops=BEST_HOPS)), ("GCN-3L+Res (original)", lambda: GCNRes(2 * NF)), ("GraphSAGE", lambda: SAGE(2 * NF)),
                    ("EdgeMPNN (ENGNN-style)", lambda: EdgeMPNN(2 * NF)), ("MLP (no graph)", lambda: MLP(2 * NF))]:
        row[nm] = bench(fac().to(DEV), xr, op, reps=10)[0]
    SCAL.append(row)
SCAL = pd.DataFrame(SCAL); SCAL.to_csv(os.path.join(OUT, "table_scalability.csv"), index=False)

print("\n[6/10] Sensitivity: scenario x noise, scenario shift ...")
SENS_SEEDS = list(range(CFG["n_sens_seeds"])); SIGMAS = [0.03, 0.1, 0.3]; SENS_M = ["GBDT (tabular)", "MLP (no graph)", SIGN]


def quick_models(D, seed):
    xnp = assemble(D); x = torch.tensor(xnp, device=DEV); y = torch.tensor(D["y"], device=DEV); ot, oa = get_ops(D); npf = D["n_pref"]
    tr_i = torch.tensor(np.where(D["tr"][:npf])[0], device=DEV); va_i = torch.tensor(np.where(D["va"][:npf])[0], device=DEV); cw = class_weights(y[:npf], tr_i); trn = np.where(D["tr"])[0]
    M_ = {}; gb = HistGradientBoostingClassifier(max_iter=150, learning_rate=.1, class_weight="balanced", early_stopping=True, random_state=seed).fit(xnp[trn], D["y"][trn])
    M_["GBDT (tabular)"] = SK(gb, list(range(xnp.shape[1])))
    for nm, m in [("MLP (no graph)", MLP(xnp.shape[1], CFG["hidden"])), (SIGN, SignLite(xnp.shape[1], BEST_H, hops=BEST_HOPS))]:
        m = m.to(DEV); fit(m, m.prep(x[:npf], ot), y[:npf], tr_i, va_i, cw, epochs=min(CFG["epochs"], 60), seed=seed); M_[nm] = m
    return M_, {nm: predict_any(m, xnp, oa) for nm, m in M_.items()}


SENS = []; ideal_models = {}; ideal_stats = {}; real_ds = {}
for sc in (SC_EASY, SC_HARD):
    for sg in SIGMAS:
        for s in SENS_SEEDS:
            Ds = build_dataset(s, noise_km=sg, scenario=sc); Ms, Ps = quick_models(Ds, s)
            for nm, pr in Ps.items():
                q = metrics(pr, Ds["y"], Ds["te"], Ds["ov"]); SENS.append(dict(scenario=sc, sigma_m=sg * 1000, model=nm, seed=s, f1=q["f1"], ov_acc=q["ov_acc"]))
            if sg == SIGMAS[0] and sc == SC_EASY: ideal_models[s] = Ms; ideal_stats[s] = (Ds["mu"], Ds["sd"])
            if sg == SIGMAS[0] and sc == SC_HARD: real_ds[s] = Ds
            else: del Ds
            if DEV.type == "cuda": torch.cuda.empty_cache()
SENS = pd.DataFrame(SENS); SENS.to_csv(os.path.join(OUT, "table_sensitivity_scenario_noise.csv"), index=False)
SHIFT = []
for s in SENS_SEEDS:
    Dr = real_ds[s]; xr_ = assemble(Dr, stats_=ideal_stats[s]); oa_ = get_ops(Dr)[1]
    for nm, m in ideal_models[s].items():
        q = metrics(predict_any(m, xr_, oa_), Dr["y"], Dr["te"], Dr["ov"]); SHIFT.append(dict(model=nm, seed=s, train="idealised -> realistic-motion", f1=q["f1"], ov_acc=q["ov_acc"]))
SHIFT = pd.DataFrame(SHIFT)
for s in SENS_SEEDS:
    for nm in SENS_M:
        r_ = SENS[(SENS.scenario == SC_HARD) & (SENS.sigma_m == SIGMAS[0] * 1000) & (SENS.model == nm) & (SENS.seed == s)].iloc[0]
        SHIFT = pd.concat([SHIFT, pd.DataFrame([dict(model=nm, seed=s, train="realistic-motion -> realistic-motion", f1=r_.f1, ov_acc=r_.ov_acc)])], ignore_index=True)
SHIFT.to_csv(os.path.join(OUT, "table_scenario_shift.csv"), index=False)
del ideal_models, real_ds

print("\n[7/10] Task B: serving-satellite selection ...")
LP_SEEDS = list(range(min(CFG["n_lp_seeds"], CFG["n_seeds"])))
LP_GRID_SEEDS = list(range(min(CFG["n_lp_grid_seeds"], len(LP_SEEDS))))


def run_taskB(policy, cap, seeds, first_lp=None):
    global POLICY, CAP
    POLICY, CAP = policy, cap
    res_all = {n: [] for n in LPN}; diag_all = {n: [] for n in LPN}; dem = []; info = []; rows = []
    for s in seeds:
        t0 = time.time(); LP = first_lp if (first_lp is not None and s == seeds[0]) else build_lp(DATA[s], s); res, dg = lp_run(LP, s)
        for n in LPN:
            res_all[n].append(res[n]); diag_all[n].append(dg["ok"][n]); rows.append(dict(policy=policy, cap=cap, seed=s, model=n, top1=res[n]["top1"], top3=res[n]["top3"], lat_ms=res[n]["lat_ms"]))
        dem.append(dg["dem_pref"]); info.append(dict(policy=policy, seed=s, cap=cap, label_coverage=LP["label_cov"], policy_blocked=LP["policy_blocked"], test_users=int(LP["te_m"].sum()),
                                                     gnn_epochs=res[L_GNN]["epochs"], gnn_cont_epochs=res[L_GNNC]["epochs"]))
        print(f" [{policy} CAP={cap}] seed {s} ({time.time()-t0:.0f}s): " + " | ".join(f"{n[:16]}={res[n]['top1']:.3f}" for n in LPN) + f" | blocked {LP['policy_blocked']*100:.0f}%")
        del LP
    t1m = {n: float(np.mean([r["top1"] for r in res_all[n]])) for n in LPN}
    assert t1m[L_REF] > max(t1m[L_MAXEL], t1m[L_DWELL]) - 0.02, \
        f"[{policy} CAP={cap}] known-policy solver ({t1m[L_REF]:.3f}) does not beat the plain rules ({t1m[L_MAXEL]:.3f}/{t1m[L_DWELL]:.3f}) -> policy / measurement pipeline inconsistent"
    for n in LEARNED:
        if t1m[n] > t1m[L_REF] + 0.01:
            print(f"!! WARNING [{policy} CAP={cap}]: {n} ({t1m[n]:.3f}) exceeds the known-policy solver ({t1m[L_REF]:.3f}): the solver is NOT a strict bound under measurement noise")
    return dict(res=res_all, diag=diag_all, dem=dem, info=pd.DataFrame(info), rows=rows, t1=t1m)


POLICY = "greedy"; LP_FIRST = None
for cap_try in (3, 2, 1):
    CAP = cap_try; LP_FIRST = build_lp(DATA[LP_SEEDS[0]], LP_SEEDS[0])
    print(f" capacity calibration (greedy): CAP={cap_try} -> policy blocks preferred satellite for {LP_FIRST['policy_blocked']*100:.0f}% of users")
    if LP_FIRST["policy_blocked"] >= 0.25 or cap_try == 1:
        break
MAIN_CAP = CAP
print(f" MAIN configuration: greedy, CAP={MAIN_CAP} users/satellite, {len(LP_SEEDS)} seeds")
MAINB = run_taskB("greedy", MAIN_CAP, LP_SEEDS, first_lp=LP_FIRST)
LPRES, LPDIAG, LPDEM, LPINFO, _lp_t1 = MAINB["res"], MAINB["diag"], MAINB["dem"], MAINB["info"], MAINB["t1"]
LPT = []
for n in LPN:
    t1 = np.array([r["top1"] for r in LPRES[n]]); t3 = np.array([r["top3"] for r in LPRES[n]])
    LPT.append({"Model": n, "Top-1 acc %": f"{t1.mean()*100:.2f} ± {(t1.std(ddof=1) if len(t1) > 1 else 0)*100:.2f}", "Top-3 acc %": f"{t3.mean()*100:.2f} ± {(t3.std(ddof=1) if len(t3) > 1 else 0)*100:.2f}",
                "Latency ms/snapshot": round(float(np.mean([r['lat_ms'] for r in LPRES[n]])), 2)})
LPT = pd.DataFrame(LPT); LPT.to_csv(os.path.join(OUT, "table_taskB_serving_satellite.csv"), index=False)
print(LPT.to_string(index=False)); print(LPINFO.to_string(index=False))
_t1s = {n: np.array([r["top1"] for r in LPRES[n]]) for n in LPN}
TB_PAIRED = {}
for a_, b_ in [(L_CONT, L_PAIR), (L_GNN, L_PAIR), (L_GNNC, L_PAIR), (L_GNNC, L_GNN), (L_GNNC, L_CONT)]:
    TB_PAIRED[(a_, b_)] = (float((_t1s[a_] - _t1s[b_]).mean()), paired_p(_t1s[a_], _t1s[b_]))
    print(f" paired top-1 delta {a_[:34]} - {b_[:34]}: {TB_PAIRED[(a_, b_)][0]*100:+.2f} pts (p={TB_PAIRED[(a_, b_)][1]:.3f})")
print(f" known-policy solver top-1 = {_lp_t1[L_REF]*100:.1f}% | gap of best learned model = {(_lp_t1[L_REF] - max(_lp_t1[n] for n in LEARNED))*100:+.1f} pts")

TB_CFGS = [("greedy", MAIN_CAP)]
for pc in [("greedy", 2), ("greedy", 3), ("deferred", 1), ("deferred", 2)]:
    if pc not in TB_CFGS:
        TB_CFGS.append(pc)
TB_ROWS = list(MAINB["rows"]); TB_INFO = [MAINB["info"]]
for pol, cap in TB_CFGS[1:]:
    print(f"\n Task B sweep: policy={pol}, CAP={cap}, seeds={LP_GRID_SEEDS}")
    G = run_taskB(pol, cap, LP_GRID_SEEDS); TB_ROWS += G["rows"]; TB_INFO.append(G["info"])
POLICY, CAP = "greedy", MAIN_CAP
TB = pd.DataFrame(TB_ROWS); TB.to_csv(os.path.join(OUT, "table_taskB_all_configs_seeds.csv"), index=False)
pd.concat(TB_INFO, ignore_index=True).to_csv(os.path.join(OUT, "table_taskB_config_info.csv"), index=False)
TB_SUM = TB.groupby(["policy", "cap", "model"]).agg(top1=("top1", "mean"), top1_sd=("top1", "std"), top3=("top3", "mean"), n_seeds=("seed", "nunique")).reset_index().fillna({"top1_sd": 0})
TB_SUM.to_csv(os.path.join(OUT, "table_taskB_sweep_summary.csv"), index=False)
assert TB.groupby(["policy", "cap", "model"]).size().min() >= 1 and set(TB.model) == set(LPN), "Task B sweep is missing models"
TB_GAIN = []
for pol, cap in TB_CFGS:
    g_ = TB_SUM[(TB_SUM.policy == pol) & (TB_SUM.cap == cap)].set_index("model").top1
    TB_GAIN.append(dict(policy=pol, cap=cap, pair=g_[L_PAIR] * 100, contention_gbdt_gain=(g_[L_CONT] - g_[L_PAIR]) * 100, gnn_gain=(g_[L_GNN] - g_[L_PAIR]) * 100,
                        gnn_cont_gain=(g_[L_GNNC] - g_[L_PAIR]) * 100, solver=g_[L_REF] * 100, rules_best=max(g_[L_MAXEL], g_[L_DWELL]) * 100))
TB_GAIN = pd.DataFrame(TB_GAIN); TB_GAIN.to_csv(os.path.join(OUT, "table_taskB_gain_by_config.csv"), index=False)
print("\nTask B gain over pair-only GBDT (top-1 pts) by configuration:\n", TB_GAIN.round(2).to_string(index=False))

print("\n[7b] Mixed-scenario training + data-size control ...")
MIX_SEEDS = list(range(CFG["n_sens_seeds"])); MIX_M = ["GBDT (tabular)", "MLP (no graph)", SIGN]
MIX_C = ["real only", "mixed (ideal+real)", "size control (real+real)"]


def sat_row_ids(D):
    ns = int((D["cls_e"] == 0).sum()); e = D["ent"]
    return np.where(e < ns, D["sat_ids"][np.minimum(e, ns - 1)], -1), ns


def extra_rows(D, Dref):
    sid, _ = sat_row_ids(D); ns_ref = int((Dref["cls_e"] == 0).sum())
    forbid = Dref["sat_ids"][Dref["split_e"][:ns_ref] != 0]
    assert len(forbid) > 0, "reference dataset has no non-train satellites"
    ok = D["tr"] & ~np.isin(sid, forbid)
    assert not np.isin(sid[ok], forbid).any(), "satellite leakage into the mixed pool"
    assert not ok[D["n_pref"]:].any(), "future rows in the training pool"
    return np.where(ok[:D["n_pref"]])[0]


def run_cond(model_name, comps, Dr, nst, seed):
    npr = Dr["n_pref"]; d_in = 2 * NF
    if model_name == "GBDT (tabular)":
        X = np.concatenate([assemble(D, stats_=nst)[r] for D, r in comps]); Y = np.concatenate([D["y"][r] for D, r in comps])
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=.1, class_weight="balanced", early_stopping=True, random_state=seed).fit(X, Y)
        return SK(clf, list(range(d_in))), len(Y)
    m = (MLP(d_in, CFG["hidden"]) if model_name == "MLP (no graph)" else SignLite(d_in, BEST_H, hops=BEST_HOPS)).to(DEV)
    zs, ys, tr_idx, off = [], [], [], 0
    for k, (D, r) in enumerate(comps):
        x = torch.tensor(assemble(D, stats_=nst)[:D["n_pref"]], device=DEV); z = m.prep(x, get_ops(D)[0])
        yk = torch.tensor(D["y"][:D["n_pref"]], device=DEV)
        if k > 0:
            rt = torch.as_tensor(r, device=DEV); z = [q[rt] for q in z] if isinstance(z, list) else z[rt]; yk = yk[rt]
            tr_idx.append(off + np.arange(len(r)))
        else:
            tr_idx.append(r)
        zs.append(z); ys.append(yk); off += len(yk)
    z = [torch.cat(q) for q in zip(*zs)] if isinstance(zs[0], list) else torch.cat(zs)
    y = torch.cat(ys); tr_i = torch.as_tensor(np.concatenate(tr_idx), device=DEV); va_i = torch.as_tensor(np.where(Dr["va"][:npr])[0], device=DEV)
    assert len(tr_i) == sum(len(r) for _, r in comps), "training-index bookkeeping mismatch"
    fit(m, z, y, tr_i, va_i, class_weights(y, tr_i), epochs=min(CFG["epochs"], 60), seed=seed)
    return m, len(tr_i)


def eval_real(m, Dr, nst):
    return metrics(predict_any(m, assemble(Dr, stats_=nst), get_ops(Dr)[1]), Dr["y"], Dr["te"], Dr["ov"])


MIX = []
for s in MIX_SEEDS:
    Dr = build_dataset(s, scenario=SC_HARD); De = build_dataset(s + 300, scenario=SC_EASY); Dr2 = build_dataset(s + 600, scenario=SC_HARD)
    assert Dr["scenario"] == SC_HARD and De["scenario"] == SC_EASY and Dr2["scenario"] == SC_HARD
    nst = (Dr["mu"], Dr["sd"]); rr = np.where(Dr["tr"][:Dr["n_pref"]])[0]
    assert not (set(Dr["ent"][rr].tolist()) & set(Dr["ent"][np.where(Dr["te"])[0]].tolist())), "train/test entities overlap in Dr"
    re_, rr2 = extra_rows(De, Dr), extra_rows(Dr2, Dr); n_ex = min(len(re_), len(rr2)); assert n_ex > 0
    g = np.random.default_rng(s); re_ = np.sort(g.choice(re_, n_ex, replace=False)); rr2 = np.sort(g.choice(rr2, n_ex, replace=False))
    conds = {MIX_C[0]: [(Dr, rr)], MIX_C[1]: [(Dr, rr), (De, re_)], MIX_C[2]: [(Dr, rr), (Dr2, rr2)]}
    for cn, comps in conds.items():
        for mn in MIX_M:
            mdl, ntr = run_cond(mn, comps, Dr, nst, s); q = eval_real(mdl, Dr, nst)
            MIX.append(dict(condition=cn, model=mn, seed=s, f1=q["f1"], acc=q["acc"], ov_acc=q["ov_acc"], n_train=ntr))
        print(f" mix seed {s} | {cn}: " + " | ".join(f"{r['model'][:8]}={r['f1']:.3f}" for r in MIX if r["seed"] == s and r["condition"] == cn))
    del Dr, De, Dr2
    if DEV.type == "cuda": torch.cuda.empty_cache()
MIX = pd.DataFrame(MIX)
_nt = MIX.groupby(["model", "seed", "condition"]).n_train.first().unstack()
assert (_nt[MIX_C[1]] == _nt[MIX_C[2]]).all(), "data-size control is NOT size-matched"
assert (_nt[MIX_C[1]] > _nt[MIX_C[0]]).all(), "mixed pool is not larger than real-only"
MIX.to_csv(os.path.join(OUT, "table_mixed_training.csv"), index=False)
MIX_SUM = MIX.groupby(["condition", "model"]).agg(f1=("f1", "mean"), f1_sd=("f1", "std"), ov_acc=("ov_acc", "mean"), n_train=("n_train", "mean")).reset_index()
MIXD = MIX.pivot_table(index=["model", "seed"], columns="condition", values="f1")
MIXD["mixed - control"] = MIXD[MIX_C[1]] - MIXD[MIX_C[2]]; MIXD["mixed - real only"] = MIXD[MIX_C[1]] - MIXD[MIX_C[0]]
_d = MIXD.groupby("model")[["mixed - control", "mixed - real only"]].mean()
print(MIX_SUM.round(4).to_string(index=False)); print(_d.round(4).to_string())
for mn in MIX_M:
    x_ = MIXD.loc[mn]; pv_ = paired_p(x_[MIX_C[1]], x_[MIX_C[2]])
    print(f" paired t (mixed vs size control), {mn[:20]}: p={pv_:.3f}")

print("\n[7c] Temporal models (GRU on raw track; padded-history confound controlled) ...")
SEQ_C = 8
TCFG = [("10p", 10, False), ("10f", 10, True), ("6", 6, True)]
assert max(L for _, L, _ in TCFG) <= CFG["T"], "track longer than the simulated horizon"
TMN = [f"GRU {k} [{t}]" for t, _, _ in TCFG for k in ("raw", "raw+eng")]


class TrackNet(nn.Module):
    def __init__(s, d_seq, d_eng=None, h=64, out=3, p=.2):
        super().__init__()
        s.gru = nn.GRU(d_seq, h, batch_first=True); s.use_eng = d_eng is not None
        if s.use_eng: s.enc = nn.Sequential(nn.Linear(d_eng, h), nn.LayerNorm(h), nn.ELU())
        s.head = nn.Sequential(nn.Dropout(p), nn.Linear(h * (2 if s.use_eng else 1), h), nn.LayerNorm(h), nn.ELU(), nn.Dropout(p), nn.Linear(h, out))
    def sel(s, z, i): return (z[0][i], z[1][i])
    def forward(s, z):
        seq, x = z; _, hn = s.gru(seq); h = hn[-1]
        if s.use_eng: h = torch.cat([h, s.enc(x)], 1)
        return s.head(h)


@torch.no_grad()
def track_logits(m, z, bs=8192):
    m.eval(); n = z[0].shape[0]
    return torch.cat([m((z[0][i:i + bs], z[1][i:i + bs])) for i in range(0, n, bs)])


def track_features(D, seed):
    NE, T_ = D["NE"], CFG["T"]; la, lo, al = D["LAT_M"], D["LON_M"], D["ALT_M"]
    assert la.shape == (NE, T_)
    obs = (np.random.default_rng(7000 + seed).random((NE, T_)) >= CFG["p_missing"])
    F_ = np.zeros((NE, T_, SEQ_C), np.float32)
    F_[..., 0] = la / 90; F_[..., 1] = np.sin(np.radians(lo)); F_[..., 2] = np.cos(np.radians(lo)); F_[..., 3] = np.log1p(al)
    dN = np.zeros((NE, T_)); dE = np.zeros((NE, T_)); dU = np.zeros((NE, T_)); both = np.zeros((NE, T_), bool)
    dN[:, 1:] = (la[:, 1:] - la[:, :-1]) * 111.19e3
    dE[:, 1:] = ((lo[:, 1:] - lo[:, :-1] + 180) % 360 - 180) * 111.19e3 * np.cos(np.radians(la[:, 1:]))
    dU[:, 1:] = (al[:, 1:] - al[:, :-1]) * 1e3
    both[:, 1:] = obs[:, 1:] & obs[:, :-1]
    F_[..., 4] = np.arcsinh(dN) * both; F_[..., 5] = np.arcsinh(dE) * both; F_[..., 6] = np.arcsinh(dU) * both
    F_[..., :4] *= obs[..., None]; F_[..., 7] = obs
    return F_


def build_seq(D, F_, L):
    pad = np.concatenate([np.zeros((D["NE"], L - 1, SEQ_C), np.float32), F_], 1)
    return pad[D["ent"][:, None], D["snap"][:, None] + np.arange(L)[None, :]]


def standardise_seq(S, tr):
    o = S[tr][..., 7] > 0; v = S[tr][..., :7][o]; mu, sd = v.mean(0), v.std(0) + 1e-6
    Z = S.copy(); Z[..., :7] = (S[..., :7] - mu) / sd * S[..., 7:8]; return Z


TEMP = []
for s in SEEDS:
    D = DATA[s]; N_, npf_ = D["N"], D["n_pref"]
    F_ = track_features(D, s); xe = assemble(D)
    xt_ = torch.tensor(xe, device=DEV); y_ = torch.tensor(D["y"], device=DEV); zero_ = torch.zeros(N_, 1, device=DEV)
    for tag, L, full_only in TCFG:
        S_raw = build_seq(D, F_, L); assert S_raw.shape == (N_, L, SEQ_C)
        ol = S_raw[:, -1, 7] > 0
        assert np.allclose(S_raw[ol, -1, 0], D["lat"][ol] / 90, atol=1e-5), "row alignment (lat) broken"
        assert np.allclose(S_raw[ol, -1, 3], np.log1p(D["alt"][ol]), atol=1e-4), "row alignment (alt) broken"
        assert np.allclose(S_raw[ol, -1, 1], np.sin(np.radians(D["lon"][ol])), atol=1e-5), "row alignment (lon) broken"
        F2 = F_.copy(); F2[:, CFG["t_train_last"] + 1:, :] += 1.0
        S2 = build_seq(D, F2, L); early = D["snap"] <= CFG["t_train_last"]
        assert np.array_equal(S2[early], S_raw[early]), f"[{tag}] training sequences leak FUTURE snapshots"
        assert not np.array_equal(S2[~early], S_raw[~early]), f"[{tag}] causality probe is vacuous"
        full = D["snap"] >= L - 1
        if L <= CFG["win"]:
            assert full.all(), f"[{tag}] expected every row to have a full history"
        m_tr = D["tr"][:npf_].copy(); m_va = D["va"][:npf_].copy()
        if full_only:
            m_tr &= full[:npf_]; m_va &= full[:npf_]
        tr_i = torch.tensor(np.where(m_tr)[0], device=DEV); va_i = torch.tensor(np.where(m_va)[0], device=DEV)
        assert len(tr_i) > 200 and len(va_i) > 50, f"[{tag}] too few training / early-stop rows ({len(tr_i)}/{len(va_i)})"
        if full_only and L > CFG["win"]:
            assert float(S_raw[:npf_][m_tr.nonzero()[0]][..., 7].min()) >= 0 and bool(full[:npf_][m_tr].all()), f"[{tag}] padded rows leaked into the full-history training set"
        S = standardise_seq(S_raw, D["tr"]); st_ = torch.tensor(S, device=DEV); cw = class_weights(y_[:npf_], tr_i)
        for k, use_eng in (("raw", False), ("raw+eng", True)):
            nm = f"GRU {k} [{tag}]"
            m_ = TrackNet(SEQ_C, xe.shape[1] if use_eng else None).to(DEV); xin = xt_ if use_eng else zero_
            assert m_.use_eng == use_eng and (use_eng or float(xin.abs().sum()) == 0.0), "raw-track model must not see engineered features"
            fit(m_, (st_[:npf_], xin[:npf_]), y_[:npf_], tr_i, va_i, cw, seed=s)
            pr = track_logits(m_, (st_, xin)).argmax(1).cpu().numpy(); q = metrics(pr, D["y"], D["te"], D["ov"])
            last = slice(N_ - D["NE"], N_); tm = []
            with torch.no_grad():
                for _ in range(20):
                    sync(); t_ = time.perf_counter(); m_((st_[last], xin[last])); sync(); tm.append((time.perf_counter() - t_) * 1e3)
            TEMP.append(dict(model=nm, seed=s, f1=q["f1"], acc=q["acc"], ov_acc=q["ov_acc"], params=nparams(m_), infer_ms=float(np.median(tm)), n_train_rows=int(len(tr_i))))
        del st_
    for nm in ["GBDT (tabular)", "MLP (no graph)", "GBDT+graph features", SIGN]:
        r_ = RES[nm][s]; TEMP.append(dict(model=nm, seed=s, f1=r_["f1"], acc=r_["acc"], ov_acc=r_["ov_acc"],
                                          params=LAT.get(nm, {}).get("params", np.nan), infer_ms=LAT.get(nm, {}).get("median_ms", np.nan), n_train_rows=int(D["tr"].sum())))
    print(f" temporal seed {s}: " + " | ".join(f"{r['model'][:20]}={r['f1']:.3f}" for r in TEMP if r["seed"] == s))
    del xt_, y_, zero_
TEMP = pd.DataFrame(TEMP)
assert TEMP.groupby("model").seed.nunique().eq(len(SEEDS)).all(), "temporal table is missing seeds"
TORD = ["GBDT (tabular)", "MLP (no graph)", "GBDT+graph features", SIGN] + TMN
TEMP_SUM = TEMP.groupby("model").agg(f1=("f1", "mean"), f1_sd=("f1", "std"), ov_acc=("ov_acc", "mean"), ov_acc_sd=("ov_acc", "std"), acc=("acc", "mean"),
                                     params=("params", "first"), infer_ms=("infer_ms", "mean"), n_train_rows=("n_train_rows", "mean")).reindex(TORD).fillna({"f1_sd": 0, "ov_acc_sd": 0})
TEMP.to_csv(os.path.join(OUT, "table_temporal_models.csv"), index=False); TEMP_SUM.reset_index().to_csv(os.path.join(OUT, "table_temporal_summary.csv"), index=False)
print(TEMP_SUM.round(4).to_string())
_pf = TEMP.pivot(index="seed", columns="model", values="f1")


def _pt(a_, b_):
    d_ = _pf[a_] - _pf[b_]; p_ = paired_p(_pf[a_], _pf[b_]); print(f" paired F1 delta {a_} - {b_}: {d_.mean():+.4f} (p={p_:.3f})"); return float(d_.mean()), p_


PT = {}
for tag, _, _ in TCFG:
    PT[("raw", tag)] = _pt(f"GRU raw [{tag}]", "MLP (no graph)"); PT[("eng", tag)] = _pt(f"GRU raw+eng [{tag}]", "MLP (no graph)")
    PT[("eng-raw", tag)] = _pt(f"GRU raw+eng [{tag}]", f"GRU raw [{tag}]")
PT[("pad-raw", "")] = _pt("GRU raw [10f]", "GRU raw [10p]"); PT[("pad-eng", "")] = _pt("GRU raw+eng [10f]", "GRU raw+eng [10p]")
_bg = TEMP_SUM.loc[TMN, "f1"].idxmax(); d_best, p_best = _pt(_bg, "MLP (no graph)")

print("\n[8/10] Location-analysis service ...")
sin_el = np.sin(np.radians(CFG["elev_deg"])); S_all = geodetic_to_ecef(EPH["lat"][:, -1], EPH["lon"][:, -1], EPH["alt"][:, -1])


def visible_count(G):
    out = np.zeros(len(G), int)
    for i in range(0, len(G), 400):
        g = G[i:i + 400]; v = S_all[None] - g[:, None]; d = np.linalg.norm(v, axis=2); up = g / np.linalg.norm(g, axis=1, keepdims=True)
        out[i:i + 400] = (((v * up[:, None]).sum(2) / d) >= sin_el).sum(1)
    return out


glat, glon = np.meshgrid(np.arange(-85, 86, 5.0), np.arange(-180, 181, 5.0), indexing="ij"); COV = visible_count(geodetic_to_ecef(glat.ravel(), glon.ravel(), 0.0)).reshape(glat.shape)
LAS = []
for s in SEEDS:
    D = DATA[s]; te = D["te"] & (D["y"] > 0); ii = np.where(te)[0]
    G = geodetic_to_ecef(D["lat"][ii], D["lon"][ii], D["alt"][ii]); vis = visible_count(G) >= 1
    ok = PREDS[(HEADLINE, s)][ii] == D["y"][ii]; LAS.append(dict(coverage=vis.mean(), id_correct_and_covered=(ok & vis).mean(), id_correct=ok.mean()))
LAS = pd.DataFrame(LAS)

print("\n[9/10] Tables ...")
f1_head = np.array([r["f1"] for r in RES[HEADLINE]])
rows = []
for n_ in NAMES:
    a, f, o, r1, r2 = agg(n_, "acc"), agg(n_, "f1"), agg(n_, "ov_acc"), agg(n_, "rec1"), agg(n_, "rec2"); L = LAT.get(n_, {}); po, lo_, hi_ = ov_pooled(n_)
    f1_n = np.array([r["f1"] for r in RES[n_]])
    pv = "-" if (n_ == HEADLINE or len(SEEDS) < 2) else f"{stats.ttest_rel(f1_n, f1_head).pvalue:.3f}"
    e2e = np.nan if "tree" in n_ else round(GRAPH_MS + L.get("median_ms", np.nan), 2)
    rows.append({"Model": n_ + ("  <== HEADLINE" if n_ == HEADLINE else "") + ("  <== REAL-TIME" if n_ == RT_HEAD and n_ != HEADLINE else ""),
                 "Accuracy %": f"{a[0]*100:.2f} ± {a[1]*100:.2f}", "Acc 95%CI ±": f"{a[2]*100:.2f}", "Macro-F1": f"{f[0]:.4f} ± {f[1]:.4f}", "F1 95%CI ±": f"{f[2]:.4f}",
                 "Selection-set F1": f"{SELF1[n_]:.4f}", "Overlap acc % (per-seed)": f"{o[0]*100:.1f} ± {o[1]*100:.1f}",
                 "Overlap acc % pooled [95% Wilson]": f"{po*100:.1f} [{lo_*100:.1f}, {hi_*100:.1f}] (n={sum(r['ov_n'] for r in RES[n_])})",
                 "UAV recall %": f"{r1[0]*100:.1f}", "GS recall %": f"{r2[0]*100:.1f}", "Params": L.get("params", np.nan),
                 "Infer ms/snapshot": round(L.get("median_ms", np.nan), 3), "End-to-end ms (graph+infer)": e2e, "Train s": round(float(np.mean(TIMES[n_])), 2),
                 "paired-t p vs headline (F1)": pv})
T_MAIN = pd.DataFrame(rows); T_MAIN.to_csv(os.path.join(OUT, "table_main_results.csv"), index=False)
t1 = []
for k_, nm in enumerate(CLS):
    m = D0["y"] == k_; used = D0["tr"] | D0["va"] | D0["sel"] | D0["te"]
    t1.append({"Node type": nm, "Entities": int((D0["cls_e"] == k_).sum()), "Node-snapshots (total)": int(m.sum()),
               "Altitude range km (measured)": f"{D0['alt'][m].min():.2f} - {D0['alt'][m].max():.1f}", "Speed range m/s (measured)": f"{D0['spd'][m].min():.1f} - {D0['spd'][m].max():.0f}",
               "Train": int((D0["tr"] & m).sum()), "Early-stop": int((D0["va"] & m).sum()), "Selection": int((D0["sel"] & m).sum()), "Test": int((D0["te"] & m).sum()),
               "Unlabelled context": int((m & ~used).sum()), "Overlap-zone (test)": int((D0["ov"] & D0["te"] & m).sum())})
T1 = pd.DataFrame(t1)
assert (T1["Train"] + T1["Early-stop"] + T1["Selection"] + T1["Test"] + T1["Unlabelled context"] == T1["Node-snapshots (total)"]).all(), "split inconsistency"
T1.loc[len(T1)] = ["TOTAL"] + [T1[c].sum() if T1[c].dtype != object else "-" for c in T1.columns[1:]]
T1.to_csv(os.path.join(OUT, "table1_dataset_statistics.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(T1.to_string(index=False)); print(T_MAIN.to_string(index=False)); print("\nFeature-set ablation:\n", ABL_F.round(4).to_string(index=False)); print("\nGraph ablation:\n", ABL_G.round(4).to_string(index=False))
sens_tab = SENS.groupby(["scenario", "sigma_m", "model"]).agg(f1=("f1", "mean"), f1_sd=("f1", "std"), ov_acc=("ov_acc", "mean")).reset_index()
print("\nSensitivity (scenario x noise):\n", sens_tab.round(4).to_string(index=False))
shift_tab = SHIFT.groupby(["train", "model"]).agg(f1=("f1", "mean"), f1_sd=("f1", "std"), ov_acc=("ov_acc", "mean")).reset_index(); print("\nScenario shift:\n", shift_tab.round(4).to_string(index=False))


from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap

print("\n[10/10] Figures (IEEE style, 600 dpi PNG + PDF) ...")
W1, W2 = 3.5, 7.16
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4.5, "grid.linewidth": 0.4, "grid.alpha": 0.35,
    "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "figure.facecolor": "white",
    "figure.dpi": 130, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})

SHORT = {"Altitude-only tree": "Altitude-only tree", "Speed-only tree": "Speed-only tree", "GBDT (tabular)": "GBDT", "MLP (no graph)": "MLP",
         "GCN-3L+Res (original)": "GCN-3L+Res", "GraphSAGE": "GraphSAGE", "EdgeMPNN (ENGNN-style)": "EdgeMPNN", SIGN: "SIGN-Lite",
         "GBDT+graph features": "GBDT + graph feat.", "GLNN student (EdgeMPNN->MLP)": "GLNN (EdgeMPNN)", "GLNN student (GBDT+graph->MLP)": "GLNN (GBDT+graph)"}
SHORT_B = {L_MAXEL: "Max-elevation", L_DWELL: "Elev.+dwell", L_PAIR: "Pair-GBDT", L_CONT: "Pair-GBDT + contention", L_GNN: "Bipartite GNN",
           L_GNNC: "Bipartite GNN + contention", L_REF: "Known-policy solver"}
CA_NAME = "Bipartite GNN + contention (proposed)"
CLS_S = ["Satellite", "UAV/HAPS", "Ground\nstation"]


def short(n):
    return SHORT.get(n, n.split(" (")[0])


def savefig(name):
    fig = plt.gcf()
    try:
        fig.tight_layout(pad=0.4)
    except Exception:
        pass
    p = os.path.join(OUT, name)
    plt.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.savefig(p.replace(".png", ".pdf"), bbox_inches="tight", pad_inches=0.03)
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close("all")
    print("saved", p)


def ptitle(ax, s):
    ax.set_title(s, loc="left", fontsize=8, fontweight="bold", pad=4)


ti = D0["N"] - D0["NE"]; sl = slice(ti, D0["N"]); FIG_OK = []


def safe(fn):
    try:
        fn(); FIG_OK.append(fn.__name__)
    except Exception as ex:
        print(f"!! {fn.__name__} FAILED: {type(ex).__name__}: {ex}"); plt.close("all")


def hl_color(n):
    return "#D55E00" if n == HEADLINE else ("#009E73" if n == RT_HEAD else "#8da0cb")


DEG = FuncFormatter(lambda v, _: f"{v:.0f}°")


def fig01():
    fig, ax = plt.subplots(figsize=(W2, 2.3)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
    boxes = [(.1, "Real Starlink\nTLE / CSV\n(CelesTrak)\nSGP4 propagation", "#D55E00"), (2.1, "Synthetic UAV,\nHAPS, ground nodes\n(realistic motion,\nwind, stop-and-go)", "#0072B2"),
             (4.1, "Noisy measurement\n+ 12 % sensor dropout\n(same for all classes)", "#555555"), (6.1, "Label-free graph:\n3-D KNN +\nground-track KNN", "#009E73"),
             (8.1, "Task A: node role\nTask B: serving satellite\n+ service metrics", "#B0508A")]
    for x0, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x0, .7), 1.8, 1.7, boxstyle="round,pad=0.03", fc=c, ec="k", lw=.6))
        ax.text(x0 + .9, 1.55, t, ha="center", va="center", color="w", fontsize=6.5, weight="bold", linespacing=1.3)
    for x0 in (1.95, 3.95, 5.95, 7.95):
        ax.annotate("", xy=(x0 + .2, 1.55), xytext=(x0, 1.55), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="k"))
    ax.text(5, 2.85, "Entity-disjoint 4-way split (train / early-stop / selection / test); train on past, test on future snapshots", ha="center", fontsize=7.5)
    ax.text(5, .25, "No class label is used to build edges or features at inference time", ha="center", fontsize=7.5, style="italic")
    savefig("fig01_framework.png")


def fig02():
    fig, ax = plt.subplots(figsize=(W2, 3.5))
    for k_ in (0, 2, 1):
        m = D0["y"][sl] == k_
        ax.scatter(D0["lon"][sl][m], D0["lat"][sl][m], s=5 if k_ == 0 else 12, c=COL[k_], label=f"{CLS[k_]} (n = {m.sum()})", alpha=.75,
                   marker="^" if k_ == 1 else "o", edgecolors="none")
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
    ax.xaxis.set_major_formatter(DEG); ax.yaxis.set_major_formatter(DEG); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, markerscale=2)
    savefig("fig02_topology_map.png")


def fig03():
    fig = plt.figure(figsize=(W1 + .4, 3.3)); ax = fig.add_subplot(projection="3d"); r3 = np.random.default_rng(0)
    for k_ in (0, 1, 2):
        ii = np.where(D0["y"][sl] == k_)[0]; ii = r3.choice(ii, min(500, len(ii)), replace=False)
        ax.scatter(D0["lon"][sl][ii], D0["lat"][sl][ii], np.log10(D0["alt"][sl][ii] + 0.01), c=COL[k_], s=5, label=CLS[k_], alpha=.8)
    ax.set_xlabel("Longitude (°)", fontsize=7, labelpad=-3); ax.set_ylabel("Latitude (°)", fontsize=7, labelpad=-3)
    ax.set_zlabel("log$_{10}$ altitude (km)", fontsize=7, labelpad=-3); ax.tick_params(labelsize=6, pad=-3)
    ax.legend(loc="upper left", fontsize=6.5, markerscale=1.5); ax.view_init(22, -60)
    savefig("fig03_altitude_3d.png")


def fig04():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.3), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=.32)); te_ = D0["te"]
    for k_ in (0, 2, 1):
        m = te_ & (D0["y"] == k_)
        ax[0].scatter(D0["spd"][m] + .01, D0["alt"][m] + .01, s=5, c=COL[k_], alpha=.45, edgecolors="none", marker="^" if k_ == 1 else "o")
    ovm = te_ & D0["ov"]
    ax[0].scatter(D0["spd"][ovm] + .01, D0["alt"][ovm] + .01, s=13, facecolors="none", edgecolors="k", lw=.3, alpha=.8)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(.05, 3e4); ax[0].set_ylim(.007, 1500)
    ax[0].set_xlabel("Measured speed (m/s)"); ax[0].set_ylabel("Measured altitude (km)")
    hs = [Line2D([], [], marker="^" if k_ == 1 else "o", ls="", c=COL[k_], ms=5, label=CLS[k_]) for k_ in (0, 2, 1)]
    hs.append(Line2D([], [], marker="o", ls="", mfc="none", mec="k", ms=6, mew=.6, label=f"Overlap zone (n = {ovm.sum()})"))
    ax[0].legend(handles=hs, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, fontsize=6.5, handletextpad=.3, columnspacing=1.5)
    ptitle(ax[0], "(a) Test nodes in speed–altitude space")
    from matplotlib.colors import LinearSegmentedColormap
    cm_ = LinearSegmentedColormap.from_list("gsuav", ["#009E73", "#f7f7f7", "#0072B2"])
    ba = np.linspace(0, np.log1p(25), 13); bs = np.linspace(0, np.log1p(300), 13); Xc_, tr_, yy_ = D0["Xc"], D0["tr"], D0["y"]
    ia = np.clip(np.digitize(Xc_[:, 3], ba) - 1, 0, 11); isp = np.clip(np.digitize(Xc_[:, 4], bs) - 1, 0, 11)
    cu = np.zeros((12, 12)); cg = np.zeros((12, 12)); mu_ = tr_ & (yy_ == 1); mg_ = tr_ & (yy_ == 2)
    np.add.at(cu, (ia[mu_], isp[mu_]), 1); np.add.at(cg, (ia[mg_], isp[mg_]), 1)
    tot = cu + cg; frac = np.where(tot > 0, cu / np.maximum(tot, 1), np.nan)
    q = ax[1].pcolormesh(ba, bs, np.ma.masked_invalid(frac.T), cmap=cm_, vmin=0, vmax=1, edgecolors="w", linewidth=.3)
    for i, j in zip(*np.where(D0["ov_cell"])):
        ax[1].add_patch(Rectangle((ba[i], bs[j]), ba[i + 1] - ba[i], bs[j + 1] - bs[j], fill=False, ec="#b2182b", lw=1.3))
    xt = [0, .3, 1, 3, 10, 25]; yt = [0, 1, 3, 10, 30, 100, 300]
    ax[1].set_xticks(np.log1p(xt)); ax[1].set_xticklabels([str(v) for v in xt]); ax[1].set_yticks(np.log1p(yt)); ax[1].set_yticklabels([str(v) for v in yt])
    ax[1].set_xlim(0, np.log1p(25)); ax[1].set_ylim(0, np.log1p(300)); ax[1].grid(False)
    ax[1].set_xlabel("Measured altitude (km)"); ax[1].set_ylabel("Measured speed (m/s)")
    cb = plt.colorbar(q, ax=ax[1], pad=.03, fraction=.06); cb.set_label("UAV share of UAV + ground train samples", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax[1].legend(handles=[Patch(fill=False, ec="#b2182b", lw=1.3, label="Overlap zone (mix ≥ 10 %)")], loc="upper right", fontsize=6.5)
    ptitle(ax[1], "(b) Class mix per cell (train data)")
    savefig("fig04_feature_space_overlap.png")


def fig04b():
    ba = np.linspace(0, np.log1p(25), 13); bs = np.linspace(0, np.log1p(300), 13); ia_, is_ = np.where(D0["ov_cell"])
    if len(ia_):
        s_lo = max(float(np.expm1(bs[is_.min()])), .1); s_hi = float(np.expm1(bs[is_.max() + 1])); a_hi = float(np.expm1(ba[ia_.max() + 1]))
    else:
        s_lo, s_hi, a_hi = 1.6, 27., .31
    fig, ax = plt.subplots(figsize=(W2, 3.4)); BL, GR, OR = "#0072B2", "#009E73", "#D55E00"
    R = [(7200, 7700, 220, 610, OR, "Satellites\n(LEO)", (6000, 360, "right")), (2, 30, 17, 22, BL, "HAPS", (40, 19.5, "left")),
         (.1, 2, 1, 5, GR, "Mountain\nstations", None), (20, 250, .3, 5, BL, "Fixed-wing UAV", None), (.1, 20, .05, .5, BL, "Multirotor UAV", (.13, .33, "left")),
         (.1, 1.8, .01, .05, GR, "Fixed ground\nstations", None), (4, 25, .01, .05, GR, "Mobile\nterminals", None)]
    for x0, x1, y0, y1, c, t, tp in R:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=c, ec=c, alpha=.22, lw=0)); ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=1))
        if tp is None:
            ax.text(np.sqrt(x0 * x1), np.sqrt(y0 * y1), t, ha="center", va="center", fontsize=6.5)
        else:
            ax.text(tp[0], tp[1], t, ha=tp[2], va="center", fontsize=6.5)
    ax.add_patch(Rectangle((s_lo, .01), s_hi - s_lo, a_hi - .01, fill=False, ec="k", ls="--", lw=1.3))
    ax.annotate(f"Overlap zone (train UAV/GS mix ≥ 10 %)\n{s_lo:.1f}–{s_hi:.0f} m/s, ≤ {a_hi:.2f} km", xy=(s_hi, np.sqrt(.01 * a_hi)), xytext=(90, .02),
                fontsize=6.5, va="center", arrowprops=dict(arrowstyle="-", lw=.6))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(.08, 2e4); ax.set_ylim(.008, 1500)
    ax.set_xlabel("Measured speed (m/s)"); ax.set_ylabel("Measured altitude (km)")
    savefig("fig04b_class_regions_schematic.png")


def fig05():
    Pl = PREDS[(HEADLINE, 0)][sl]; yl = D0["y"][sl]; la, lo = D0["lat"][sl], D0["lon"][sl]
    g_idx = np.where(yl == 2)[0]; H_, _, _ = np.histogram2d(la[g_idx], lo[g_idx], bins=[np.arange(-90, 91, 20), np.arange(-180, 181, 30)]); ia_, ib_ = np.unravel_index(H_.argmax(), H_.shape)
    cy, cx = np.arange(-90, 91, 20)[ia_] + 10, np.arange(-180, 181, 30)[ib_] + 15; win = (np.abs(la - cy) < 25) & (np.abs(lo - cx) < 40)
    fig, ax = plt.subplots(figsize=(5.4, 3.9)); mm = (D0["src"] >= ti) & (D0["src"] < D0["N"]); es, ed, ef = D0["src"][mm] - ti, D0["dst"][mm] - ti, D0["fl"][mm]
    ks = np.where(win[es] & win[ed] & (es < ed))[0]; ks = ks[np.random.default_rng(0).permutation(len(ks))[:2500]]
    segs = [[(lo[es[j]], la[es[j]]), (lo[ed[j]], la[ed[j]])] for j in ks]; cl_ = ["#0072B2" if (ef[j] & 1) else "#9a9a9a" for j in ks]
    ax.add_collection(LineCollection(segs, colors=cl_, linewidths=.4, alpha=.45))
    for k_ in (0, 2, 1):
        m = win & (yl == k_); ax.scatter(lo[m], la[m], s=12 if k_ else 7, c=COL[k_], label=CLS[k_], zorder=3, marker="^" if k_ == 1 else "o", edgecolors="none")
    wr = win & (Pl != yl); ax.scatter(lo[wr], la[wr], s=40, marker="x", c="k", label=f"Misclassified ({short(HEADLINE)})", zorder=4, lw=1)
    ax.plot([], [], c="#0072B2", lw=1.2, label="3-D KNN link"); ax.plot([], [], c="#9a9a9a", lw=1.2, label="Ground-track link")
    ax.set_xlim(cx - 40, cx + 40); ax.set_ylim(cy - 25, cy + 25); ax.xaxis.set_major_formatter(DEG); ax.yaxis.set_major_formatter(DEG)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, fontsize=6.5, markerscale=1.5)
    savefig("fig05_communication_graph.png")


def fig06():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7)); cyc = ["#999999", "#0072B2", "#E69F00", "#CC79A7", "#009E73"]
    for c_, nm in zip(cyc, ["MLP (no graph)", "GCN-3L+Res (original)", "GraphSAGE", "EdgeMPNN (ENGNN-style)", SIGN]):
        L_ = min(len(HIST[(nm, s)]["loss"]) for s in SEEDS)
        for a_i, key in enumerate(["loss", "val_f1"]):
            arr = np.array([HIST[(nm, s)][key][:L_] for s in SEEDS]); mu_, sd_ = arr.mean(0), arr.std(0)
            ax[a_i].plot(mu_, c=c_, label=short(nm), lw=1); ax[a_i].fill_between(range(L_), mu_ - sd_, mu_ + sd_, color=c_, alpha=.18, lw=0)
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Training loss"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Early-stopping macro-F1")
    ptitle(ax[0], "(a) Training loss"); ptitle(ax[1], f"(b) Validation macro-F1 (mean ± std, {len(SEEDS)} seeds)")
    h, l = ax[1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.07))
    savefig("fig06_training_curves.png")


def fig07():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.0)); cmS = sum(r["cm"] for r in RES[HEADLINE])
    for a_i, (M_, ttl, fmt) in enumerate([(cmS, "Counts", "d"), (cmS / cmS.sum(1, keepdims=True), "Row-normalised", ".3f")]):
        ax[a_i].imshow(M_, cmap="Blues", vmin=0, vmax=None if a_i == 0 else 1); ax[a_i].set_xticks(range(3)); ax[a_i].set_yticks(range(3))
        ax[a_i].set_xticklabels(CLS_S); ax[a_i].set_yticklabels(CLS_S); ax[a_i].grid(False)
        for i in range(3):
            for j in range(3):
                ax[a_i].text(j, i, format(M_[i, j], fmt), ha="center", va="center", fontsize=8, color="w" if M_[i, j] > M_.max() / 2 else "k")
        ax[a_i].set_xlabel("Predicted class"); ax[a_i].set_ylabel("True class"); ptitle(ax[a_i], f"({'ab'[a_i]}) {short(HEADLINE)}: {ttl.lower()}, {len(SEEDS)} seeds")
    savefig("fig07_confusion_matrix.png")


def fig08():
    fig, ax = plt.subplots(1, 3, figsize=(W2, 3.6), sharey=True); n = len(NAMES)
    for a_i, (key, lab) in enumerate([("acc", "Accuracy"), ("f1", "Macro-F1"), ("ov_acc", "Overlap-zone accuracy")]):
        mu_ = [agg(q, key)[0] for q in NAMES]; ci_ = [agg(q, key)[2] for q in NAMES]; lo_ = max(0, min(mu_) - .08)
        ax[a_i].barh(range(n), mu_, xerr=ci_, color=[hl_color(q) for q in NAMES], height=.72, error_kw=dict(lw=.7, capsize=1.5)); ax[a_i].set_xlim(lo_, 1.0)
        for yi, m in enumerate(mu_):
            ax[a_i].text(lo_ + .004, yi, f"{m:.3f}", va="center", ha="left", fontsize=6)
        ax[a_i].set_xlabel(lab + " (mean ± 95 % CI)"); ptitle(ax[a_i], f"({'abc'[a_i]})")
    ax[0].set_yticks(range(n)); ax[0].set_yticklabels([short(q) for q in NAMES]); ax[0].invert_yaxis()
    fig.legend(handles=[Patch(fc="#D55E00", label="Best on selection set"), Patch(fc="#009E73", label="Best real-time (≤ 5 ms)"), Patch(fc="#8da0cb", label="Other models")],
               loc="lower center", ncol=3, bbox_to_anchor=(.5, -.05))
    savefig("fig08_model_comparison.png")


def fig09():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.38))
    LBL = {"GLNN student (EdgeMPNN->MLP)": (.42, .9610), "GLNN student (GBDT+graph->MLP)": (.42, .9580), "MLP (no graph)": (.42, .9550),
           SIGN: (.15, .9345), "GraphSAGE": (.15, .9295), "GCN-3L+Res (original)": (2.2, .9255), "EdgeMPNN (ENGNN-style)": (2.6, .9475),
           "GBDT (tabular)": (100, .9640), "GBDT+graph features": (100, .9585)}
    for nm, L in LAT.items():
        if nm not in NAMES:
            continue
        x_, y_, sd_ = L["median_ms"], agg(nm, "f1")[0], agg(nm, "f1")[1]; cpu = np.isnan(L["params"])
        ax[0].errorbar(x_, y_, yerr=sd_, fmt="none", ecolor="#c8c8c8", lw=.5, zorder=1)
        ax[0].scatter(x_, y_, s=30, marker="s" if cpu else "o", c="#D55E00" if cpu else "#0072B2", edgecolors="w", lw=.5, zorder=3)
        ax[0].annotate(short(nm), xy=(x_, y_), xytext=LBL.get(nm, (x_ * 1.4, y_ + .004)), textcoords="data", ha="left", va="center", fontsize=6.5, zorder=4,
                       bbox=dict(boxstyle="square,pad=.12", fc="white", ec="none", alpha=.9), arrowprops=dict(arrowstyle="-", lw=.4, color="#666", shrinkA=0, shrinkB=2))
    ax[0].set_xscale("log"); ax[0].set_xlim(.12, 1500); ax[0].set_ylim(.915, .972)
    ax[0].set_xlabel("Inference time per snapshot (ms, log scale)"); ax[0].set_ylabel("Macro-F1 (mean ± std)")
    ax[0].legend(handles=[Line2D([], [], marker="o", ls="", c="#0072B2", label="GPU"), Line2D([], [], marker="s", ls="", c="#D55E00", label="CPU (GBDT)")], loc="lower right")
    ptitle(ax[0], "(a) Accuracy vs. inference cost")
    cand_ = [q for q in NAMES if "tree" not in q]; rows_ = sorted([(q, ov_pooled(q)) for q in cand_], key=lambda t: -t[1][0]); yy = np.arange(len(rows_))
    for yi, (q, (p, lo_, hi_)) in zip(yy, rows_):
        ax[1].errorbar(p * 100, yi, xerr=[[(p - lo_) * 100], [(hi_ - p) * 100]], fmt="o", c=hl_color(q), ecolor="#444", capsize=2, lw=1, ms=4.5)
        ax[1].text(hi_ * 100 + .5, yi, f"{p*100:.1f}", va="center", fontsize=6.5)
    ax[1].set_yticks(yy); ax[1].set_yticklabels([short(q) for q, _ in rows_]); ax[1].invert_yaxis(); ax[1].set_xlabel("Overlap-zone accuracy (%, 95 % Wilson CI)")
    ax[1].set_xlim(min(r[1][1] for r in rows_) * 100 - 2, max(r[1][2] for r in rows_) * 100 + 4); ptitle(ax[1], "(b) Hard (overlap-zone) nodes")
    savefig("fig09_pareto_latency.png")


def fig10():
    fig = plt.figure(figsize=(W2, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1], width_ratios=[1.25, 1], hspace=.6, wspace=.5)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1]); names = list(FSETS); y = np.arange(len(names))
    g = ABL_F[ABL_F.graph == "with graph"].set_index("features").loc[names]; n_ = ABL_F[ABL_F.graph == "no graph"].set_index("features").loc[names]
    a.errorbar(g.f1, y - .13, xerr=g.f1_sd, fmt="o", c="#0072B2", ecolor="#0072B2", capsize=1.5, lw=.8, label="With graph")
    a.errorbar(n_.f1, y + .13, xerr=n_.f1_sd, fmt="D", c="#E8590C", ecolor="#E8590C", capsize=1.5, lw=.8, ms=4, label="No graph")
    for yi, nm in zip(y, names):
        a.text(1.015, yi, f"{g.loc[nm, 'f1'] - n_.loc[nm, 'f1']:+.3f}", transform=a.get_yaxis_transform(), va="center", fontsize=7)
    a.text(1.015, 1.0, "Graph gain", transform=a.transAxes, fontsize=7, fontweight="bold", va="bottom")
    a.set_yticks(y); a.set_yticklabels([nm.replace(" (", "\n(") for nm in names], fontsize=6.5); a.invert_yaxis(); a.set_xlim(.33, 1.0)
    a.set_xlabel("Macro-F1 (SIGN-Lite, mean ± std over simulations)"); a.legend(loc="center left", bbox_to_anchor=(.02, .35), ncol=1); ptitle(a, "(a) Feature-set ablation")
    yb = np.arange(len(ABL_G)); b.errorbar(ABL_G.f1, yb, xerr=ABL_G.f1_sd, fmt="o", c="#0072B2", ecolor="#444", capsize=2, lw=1)
    for yi, v in zip(yb, ABL_G.f1):
        b.text(v + .0035, yi - .28, f"{v:.4f}", fontsize=6.5, ha="center")
    b.set_yticks(yb); b.set_yticklabels(ABL_G.graph, fontsize=6.5); b.invert_yaxis(); b.set_xlabel("Macro-F1 (mean ± std)"); ptitle(b, "(b) Graph construction")
    pv = grid.pivot(index="hops", columns="hidden", values="sel_f1"); im = c.imshow(pv.values, cmap="Blues", aspect="auto")
    c.set_xticks(range(len(pv.columns))); c.set_xticklabels(pv.columns); c.set_yticks(range(len(pv.index))); c.set_yticklabels(pv.index)
    c.set_xlabel("Hidden units"); c.set_ylabel("Propagation hops"); c.grid(False); cb = plt.colorbar(im, ax=c, fraction=.07, pad=.04); cb.set_label("Selection macro-F1", fontsize=7); cb.ax.tick_params(labelsize=6)
    mid = (pv.values.max() + pv.values.min()) / 2
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            c.text(j, i, f"{pv.values[i, j]:.3f}", ha="center", va="center", color="w" if pv.values[i, j] > mid else "k", fontsize=7)
    ptitle(c, "(c) SIGN-Lite hyper-parameters")
    savefig("fig10_ablation_study.png")


def fig12():
    zP = mP.prep(xall0, get_ops(D0)[1]); embs = mP(zP, emb=True).detach().cpu().numpy(); ti_ = np.where(D0["te"])[0]; ti_ = np.random.default_rng(0).choice(ti_, min(2000, len(ti_)), replace=False)
    pca = PCA(2).fit_transform(embs[ti_]); tsn = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(embs[ti_]); fig, ax = plt.subplots(1, 2, figsize=(W2, 3.1))
    for a_i, (E, ttl) in enumerate([(pca, "PCA"), (tsn, "t-SNE")]):
        for k_ in (0, 1, 2):
            m = D0["y"][ti_] == k_; ax[a_i].scatter(E[m, 0], E[m, 1], s=5, c=COL[k_], label=CLS[k_], alpha=.65, edgecolors="none")
        ptitle(ax[a_i], f"({'ab'[a_i]}) {ttl} of test-node embeddings"); ax[a_i].set_xlabel("Component 1" if a_i == 0 else "Dimension 1"); ax[a_i].set_ylabel("Component 2" if a_i == 0 else "Dimension 2")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, markerscale=2.5, bbox_to_anchor=(.5, -.06))
    savefig("fig12_embeddings.png")


def fig13():
    fig, ax = plt.subplots(figsize=(W2, 3.1)); xs_ = np.arange(len(NAMES)); pp = [ov_pooled(n) for n in NAMES]; no_m = [np.mean([r["non_ov_acc"] for r in RES[n]]) for n in NAMES]
    ax.bar(xs_ - .2, no_m, .4, label="Outside overlap zone", color="#8da0cb")
    ax.bar(xs_ + .2, [p[0] for p in pp], .4, yerr=[[p[0] - p[1] for p in pp], [p[2] - p[0] for p in pp]], label="Inside overlap zone (pooled, 95 % Wilson CI)", color="#D55E00",
           capsize=1.5, error_kw=dict(lw=.7))
    for x_, p in zip(xs_ + .2, pp):
        ax.text(x_, p[2] + .012, f"{p[0]*100:.0f}", ha="center", fontsize=6)
    ax.set_xticks(xs_); ax.set_xticklabels([short(n) for n in NAMES], rotation=30, ha="right"); ax.set_ylabel("Accuracy"); ax.set_ylim(.2, 1.14); ax.set_yticks(np.arange(.2, 1.01, .1))
    ax.legend(loc="upper center", ncol=2)
    savefig("fig13_overlap_zone.png")


def fig14():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw=dict(width_ratios=[2.2, 1])); im = ax[0].pcolormesh(glon, glat, COV, cmap="viridis", shading="auto")
    cb = plt.colorbar(im, ax=ax[0], pad=.02); cb.set_label(f"Visible satellites (elevation ≥ {CFG['elev_deg']:.0f}°)", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax[0].set_xlabel("Longitude"); ax[0].set_ylabel("Latitude"); ax[0].xaxis.set_major_formatter(DEG); ax[0].yaxis.set_major_formatter(DEG); ax[0].grid(False)
    ax[0].set_xticks(range(-180, 181, 60)); ax[0].set_yticks(range(-90, 91, 30)); ptitle(ax[0], f"(a) Coverage from {len(S_all)} real Starlink satellites")
    ax[1].plot(COV.mean(1), glat[:, 0], c="#D55E00"); ax[1].set_xlabel("Mean visible satellites"); ax[1].set_ylabel("Latitude"); ax[1].yaxis.set_major_formatter(DEG)
    ax[1].set_yticks(range(-90, 91, 30)); ptitle(ax[1], "(b) Latitude profile")
    savefig("fig14_service_coverage.png")


def fig15():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.9)); cy_ = ["#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#555555"]; mk = ["o", "s", "^", "D", "v"]
    for c_, m_, nm in zip(cy_, mk, [SIGN, "GCN-3L+Res (original)", "GraphSAGE", "EdgeMPNN (ENGNN-style)", "MLP (no graph)"]):
        ax[0].plot(SCAL.N, SCAL[nm], marker=m_, c=c_, ms=3.5, label=short(nm))
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Number of nodes"); ax[0].set_ylabel("Inference latency (ms)"); ax[0].legend(fontsize=6.5)
    ptitle(ax[0], f"(a) Inference scalability ({DEV.type.upper()})")
    ax[1].plot(SCAL.N, SCAL.graph_ms, marker="s", c="k", ms=3.5); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("Number of nodes")
    ax[1].set_ylabel("Graph construction (ms)"); ptitle(ax[1], "(b) Label-free KNN graph build (2 kd-trees)")
    savefig("fig15_scalability.png")


def fig16():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.1)); mk = ["o", "s", "^", "D", "v", "P", "X"]
    for m_, (nm, v) in zip(mk, ROB.items()):
        ax[0].errorbar(np.array(ROB_P) * 100, [q[0] for q in v], [q[1] for q in v], marker=m_, ms=3.5, capsize=1.5, lw=1, label=short(nm))
    ax[0].set_xlabel("Test-time sensor-dropout rate (%) [trained at 12 %]"); ax[0].set_ylabel("Macro-F1"); ax[0].legend(fontsize=6, loc="lower left"); ptitle(ax[0], "(a) Robustness to missing data")
    GN = {"geo": "Geo (lat/lon)", "alt": "Altitude", "kin": "Kinematics", "temporal": "Short temporal", "tlong": "6-snapshot track", "topo": "Topology", "physics": "Physics ratio"}
    ks_ = list(IMP); ax[1].barh(range(len(ks_)), [IMP[k][0] for k in ks_], xerr=[IMP[k][1] for k in ks_], color="#0072B2", capsize=1.5, height=.65, error_kw=dict(lw=.7))
    ax[1].set_yticks(range(len(ks_))); ax[1].set_yticklabels([GN.get(k, k) for k in ks_]); ax[1].invert_yaxis(); ax[1].axvline(0, c="k", lw=.5)
    ax[1].set_xlabel("Macro-F1 drop when group is permuted"); ptitle(ax[1], "(b) Feature-group importance (SIGN-Lite)")
    savefig("fig16_robustness_importance.png")


def fig17():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.0)); cols = {"GBDT (tabular)": "#D55E00", "MLP (no graph)": "#0072B2", SIGN: "#009E73"}
    for key, a_i, ttl in [("f1", 0, "Macro-F1"), ("ov_acc", 1, "Overlap-zone accuracy")]:
        for sc, ls in [(SC_EASY, "-"), (SC_HARD, "--")]:
            for nm in SENS_M:
                d_ = SENS[(SENS.scenario == sc) & (SENS.model == nm)].groupby("sigma_m")[key].agg(["mean", "std"]).fillna(0)
                ax[a_i].errorbar(d_.index, d_["mean"], d_["std"], ls=ls, marker="o", ms=3.5, c=cols[nm], capsize=1.5, lw=1.1)
        ax[a_i].set_xscale("log"); ax[a_i].set_xticks(SIGMAS_M := [s * 1000 for s in SIGMAS]); ax[a_i].set_xticklabels([f"{v:.0f}" for v in SIGMAS_M]); ax[a_i].xaxis.set_minor_formatter(NullFormatter())
        ax[a_i].set_xlabel("Position-measurement noise σ (m)"); ax[a_i].set_ylabel(ttl); ptitle(ax[a_i], f"({'ab'[a_i]}) {ttl}")
    h1 = [Line2D([], [], c=cols[m], marker="o", lw=1.1, ms=3.5, label=short(m)) for m in SENS_M]; h2 = [Line2D([], [], c="k", ls=ls, lw=1.1, label=sc.capitalize()) for sc, ls in [(SC_EASY, "-"), (SC_HARD, "--")]]
    fig.legend(handles=h1 + h2, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.06))
    savefig("fig17_sensitivity_scenario_noise.png")


def fig18():
    fig, ax = plt.subplots(figsize=(W1, 2.8)); w = .38; xs_ = np.arange(len(SENS_M))
    for j, (tr_, col) in enumerate([("idealised -> realistic-motion", "#CC79A7"), ("realistic-motion -> realistic-motion", "#0072B2")]):
        d_ = SHIFT[SHIFT.train == tr_].groupby("model").f1.agg(["mean", "std"]).reindex(SENS_M).fillna(0)
        ax.bar(xs_ + (j - .5) * w, d_["mean"], w, yerr=d_["std"], label="Train: " + tr_.split(" ->")[0].capitalize(), color=col, capsize=2, error_kw=dict(lw=.7))
        for x_, v in zip(xs_ + (j - .5) * w, d_["mean"]):
            ax.text(x_, v + .012, f"{v:.3f}", ha="center", fontsize=6)
    ax.set_xticks(xs_); ax.set_xticklabels([short(m) for m in SENS_M]); ax.set_ylabel("Macro-F1 (realistic-motion test)"); ax.set_ylim(.8, 1.02); ax.legend(loc="upper right", fontsize=6.5)
    savefig("fig18_scenario_shift.png")


def fig19():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.1), sharey=True); n = len(LPN)
    for a_i, key in enumerate(["top1", "top3"]):
        mu_ = [np.mean([r[key] for r in LPRES[q]]) for q in LPN]; sd_ = [np.std([r[key] for r in LPRES[q]], ddof=1) if len(LP_SEEDS) > 1 else 0 for q in LPN]
        ax[a_i].barh(range(n), mu_, xerr=sd_, color=LP_COL, capsize=1.5, height=.7, error_kw=dict(lw=.7)); lo_ = max(0, min(mu_) - .1); ax[a_i].set_xlim(lo_, 1.0)
        for yi, m in enumerate(mu_):
            ax[a_i].text(lo_ + .004, yi, f"{m*100:.1f}", va="center", fontsize=6.5, color="w" if LP_COL[yi] in ("#000000", "#D55E00", "#009E73") else "k")
        ax[a_i].set_xlabel(f"{'Top-1' if key == 'top1' else 'Top-3'} accuracy (mean ± std, {len(LP_SEEDS)} seeds)"); ptitle(ax[a_i], f"({'ab'[a_i]}) {'Top-1' if key == 'top1' else 'Top-3'}")
    ax[0].set_yticks(range(n)); ax[0].set_yticklabels([SHORT_B[q] for q in LPN]); ax[0].invert_yaxis()
    savefig("fig19_taskB_serving_satellite.png")


def fig20():
    dem = np.concatenate(LPDEM); bins = [(0, 1), (2, 2), (3, 4), (5, 8), (9, 10 ** 6)]; lab = ["1", "2", "3–4", "5–8", "9+"]; fig, ax = plt.subplots(figsize=(5.6, 3.0)); mk = ["o", "s", "^", "D", "v", "P", "X"]
    for n, c_, m_ in zip(LPN, LP_COL, mk):
        ok = np.concatenate(LPDIAG[n]); acc = [ok[(dem >= lo) & (dem <= hi)].mean() if ((dem >= lo) & (dem <= hi)).sum() > 5 else np.nan for lo, hi in bins]
        ax.plot(lab, acc, marker=m_, ms=3.5, c=c_, label=SHORT_B[n], lw=1.1)
    ax.set_xlabel("Users competing for the user's preferred satellite (demand)"); ax.set_ylabel("Top-1 accuracy"); ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), fontsize=6.5)
    savefig("fig20_taskB_contention.png")


def fig21():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.9)); w = .26; xs_ = np.arange(len(MIX_M)); cl = ["#999999", "#CC79A7", "#0072B2"]
    for a_i, (key, ttl) in enumerate([("f1", "Macro-F1"), ("ov_acc", "Overlap-zone accuracy")]):
        for j, cn in enumerate(MIX_C):
            d_ = MIX[MIX.condition == cn].groupby("model")[key].agg(["mean", "std"]).reindex(MIX_M).fillna(0)
            ax[a_i].bar(xs_ + (j - 1) * w, d_["mean"], w, yerr=d_["std"], color=cl[j], capsize=1.5, label=cn.capitalize(), error_kw=dict(lw=.7))
        ax[a_i].set_xticks(xs_); ax[a_i].set_xticklabels([short(m_) for m_ in MIX_M]); ax[a_i].set_ylabel(ttl); ax[a_i].set_ylim(max(0, float(np.nanmin(MIX[key])) - .08), 1.0)
        ptitle(ax[a_i], f"({'ab'[a_i]}) {ttl}")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.06))
    savefig("fig21_mixed_training.png")


def fig22():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.6), sharey=True); ordr = list(TEMP_SUM.index); cl = ["#8da0cb"] * 4 + ["#E69F00", "#D55E00"] * len(TCFG)
    for a_i, (key, ttl) in enumerate([("f1", "Macro-F1"), ("ov_acc", "Overlap-zone accuracy")]):
        lo_ = max(0, float(np.nanmin(TEMP_SUM[key])) - .08)
        ax[a_i].barh(range(len(ordr)), TEMP_SUM[key], xerr=TEMP_SUM[key + "_sd"], color=cl, capsize=1.5, height=.7, error_kw=dict(lw=.7)); ax[a_i].set_xlim(lo_, 1.0)
        for yi, v in enumerate(TEMP_SUM[key]):
            ax[a_i].text(lo_ + .004, yi, f"{v:.3f}", va="center", fontsize=6.5)
        ax[a_i].set_xlabel(f"{ttl} (mean ± std, {len(SEEDS)} seeds)"); ptitle(ax[a_i], f"({'ab'[a_i]}) {ttl}")
    ax[0].set_yticks(range(len(ordr))); ax[0].set_yticklabels([short(o) for o in ordr]); ax[0].invert_yaxis()
    fig.text(.5, -.02, "[10p] 10-snapshot track, padded early rows;  [10f] 10-snapshot track, full-history rows only;  [6] 6-snapshot track", ha="center", fontsize=6.5)
    savefig("fig22_temporal_models.png")


def fig23():
    cfgs = [f"{p.capitalize()}\nCAP = {c}" for p, c in TB_CFGS]; w = .84 / len(LPN); xs_ = np.arange(len(cfgs)); fig, ax = plt.subplots(figsize=(W2, 3.3))
    for j, n in enumerate(LPN):
        mu_, sd_ = [], []
        for p, c in TB_CFGS:
            d_ = TB[(TB.policy == p) & (TB.cap == c) & (TB.model == n)].top1; mu_.append(d_.mean()); sd_.append(d_.std(ddof=1) if len(d_) > 1 else 0)
        ax.bar(xs_ + (j - (len(LPN) - 1) / 2) * w, mu_, w, yerr=sd_, color=LP_COL[j], capsize=1, label=SHORT_B[n], error_kw=dict(lw=.6))
    ax.set_xticks(xs_); ax.set_xticklabels(cfgs); ax.set_ylabel("Top-1 serving-satellite accuracy"); ax.set_ylim(.4, 1.02)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=4, fontsize=6.5)
    savefig("fig23_taskB_policy_cap_sweep.png")


def fig24():
    fig, ax = plt.subplots(figsize=(W2, 3.4)); xs_ = np.arange(len(TB_GAIN)); w = .24
    series = [("contention_gbdt_gain", "#E69F00", "Pair-GBDT + contention features"), ("gnn_gain", "#009E73", "Bipartite edge-update GNN"), ("gnn_cont_gain", "#0072B2", CA_NAME)]
    for j, (k_, c_, lb) in enumerate(series):
        v = TB_GAIN[k_].values; xb = xs_ + (j - 1) * w; ax.bar(xb, v, w, color=c_, label=lb)
        if j == 2:
            for x_, q in zip(xb, v):
                ax.text(x_, q + .5, f"{q:+.1f}", ha="center", fontsize=7, fontweight="bold")
    for x_, r in zip(xs_, TB_GAIN.itertuples()):
        sg = r.solver - r.pair; ax.hlines(sg, x_ - 1.5 * w, x_ + 1.5 * w, colors="k", lw=2); ax.text(x_, sg + .6, f"{sg:+.1f}", ha="center", fontsize=6.5)
    ax.plot([], [], c="k", lw=2, label="Known-policy solver (reference)")
    ax.set_xticks(xs_); ax.set_xticklabels([f"{r.policy.capitalize()}\nCAP = {r.cap}\n(pair-GBDT {r.pair:.1f} %)" for r in TB_GAIN.itertuples()])
    ax.set_ylabel("Top-1 gain over pair-only GBDT (pts)"); ax.set_ylim(0, max(TB_GAIN.solver - TB_GAIN.pair) * 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.25), ncol=2, fontsize=7)
    savefig("fig24_taskB_gain_over_pair_gbdt.png")


FIGS = [fig01, fig02, fig03, fig04, fig04b, fig05, fig06, fig07, fig08, fig09, fig10, fig12, fig13, fig14, fig15, fig16, fig17, fig18, fig19, fig20, fig21, fig22, fig23, fig24]
for f_ in FIGS:
    safe(f_)
print(f"figures OK: {len(FIG_OK)}/{len(FIGS)}")



json.dump(dict(profile=PROFILE, scenario=CFG["scenario"], ephemeris=EPH["source"], selected=dict(hops=BEST_HOPS, hidden=BEST_H), headline=HEADLINE, real_time=RT_HEAD, test_best=TEST_BEST,
               selection_f1=SELF1, results=T_MAIN.to_dict("records"), latency=LAT, graph_build_ms=GRAPH_MS, LAS=LAS.mean().to_dict(), taskB=LPT.to_dict("records"),
               taskB_info=LPINFO.to_dict("records"), taskB_sweep=TB_SUM.to_dict("records"), taskB_gain=TB_GAIN.to_dict("records"), main_cap=MAIN_CAP,
               sensitivity=sens_tab.to_dict("records"), shift=shift_tab.to_dict("records"), figures_ok=FIG_OK,
               mixed=MIX_SUM.to_dict("records"), temporal=TEMP_SUM.reset_index().to_dict("records"), version=SCRIPT_VERSION, runtime_min=(time.time() - T0_ALL) / 60),
          open(os.path.join(OUT, "results_summary.json"), "w"), indent=1, default=str)
shutil.make_archive(os.path.join(os.path.dirname(OUT) if os.path.dirname(OUT) else ".", "sagin_outputs"), "zip", OUT)
print(f"DONE in {(time.time() - T0_ALL) / 60:.1f} min. Files in {OUT}:"); print(sorted(os.listdir(OUT)))
