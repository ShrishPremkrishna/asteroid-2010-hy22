#!/usr/bin/env python3
"""Where was 2010 HY22 in spring 2010? Repeats the main measurements of the note from public data.

    python3 hy22.py            everything (about 5 minutes and 100 MB of downloads the first time)

Needs numpy, scipy, astropy, requests, matplotlib, rebound, assist, and two ephemeris files for ASSIST:
DE440 (de440.bsp) and the 16 large asteroids (sb441-n16.bsp or sb441-n16s.bsp).
Give their folder in ASSIST_DIR. Downloads are kept in ./cache.
"""
import csv, io, json, os, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import assist
import numpy as np
import rebound
import requests
from astropy.coordinates import EarthLocation
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.integrate import solve_ivp
from scipy.signal import fftconvolve

warnings.filterwarnings("ignore", category=FITSFixedWarning)
HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("HY22_CACHE", HERE / "cache"))
KERNELS = Path(os.environ.get("ASSIST_DIR", HERE / "kernels"))
AS = 206264.806
AU_KM = 149597870.7
C = 299792.458 * 86400 / AU_KM
SMALL = next((KERNELS / n for n in ("sb441-n16.bsp", "sb441-n16s.bsp") if (KERNELS / n).exists()), None)
if SMALL is None or not (KERNELS / "de440.bsp").exists():
    sys.exit("Put de440.bsp and sb441-n16.bsp in a folder and name it in ASSIST_DIR.")
EPH = assist.Ephem(str(KERNELS / "de440.bsp"), str(SMALL))
JR = EPH.jd_ref
R2, WATER = (1.0, 0.0, 2.0, 0.0, 1.0), (0.1112620426, 4.6142, 2.15, 5.093, 2.808)
PERIHELION_2016 = 2457525.7 - JR


def fetch(name, url, check=b"", **kw):
    p = CACHE / name
    if p.exists():
        return p.read_bytes()
    for k in range(6):
        try:
            r = requests.get(url, timeout=120, **kw)
            if r.ok and r.content.startswith(check):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(r.content)
                return r.content
        except requests.RequestException:
            pass
        time.sleep(2 + 4 * k)
    raise IOError("could not download " + url)


# ------------------------------------------------------------------ positions and orbit
def observations():
    """Reported positions from the Minor Planet Center, with simple weights."""
    j = json.loads(fetch("mpc.json", "https://data.minorplanetcenter.net/api/get-obs",
                         json={"desigs": ["2010 HY22"], "output_format": ["ADES_DF"]}))[0]["ADES_DF"]
    low = [{k.lower(): v for k, v in r.items()} for r in j]
    num = lambda v: float(v) if v not in (None, "") else np.nan
    t = Time([r["obstime"].rstrip("Z") for r in low], scale="utc")
    o = dict(t=t, stn=np.array([r["stn"] for r in low]), ra=np.array([num(r["ra"]) for r in low]),
             dec=np.array([num(r["dec"]) for r in low]))
    rms = np.array([np.nanmean([num(r.get("rmsra")), num(r.get("rmsdec"))]) if r.get("rmsra") else np.nan for r in low])
    s = np.where(np.isfinite(rms), np.maximum(rms, 0.15), np.where(o["stn"] == "W84", 0.20, 0.45))
    night = np.array([f"{a}{int(m)}" for a, m in zip(o["stn"], t.mjd)])
    count = np.array([(night == n).sum() for n in night])
    o["sig"] = np.sqrt(s**2 + count * 0.10**2)  # 0.1" shared by a station's night
    o["pos"] = np.array([[num(r.get("pos1")), num(r.get("pos2")), num(r.get("pos3"))] for r in low])
    return o


def site(code):
    text = fetch("ObsCodes.html", "https://www.minorplanetcenter.net/iau/lists/ObsCodes.html").decode()
    line = next(x for x in text.splitlines() if x.startswith(code))
    lon, c, s = float(line[4:13]), float(line[13:21]), float(line[21:30])
    a, L = 6378.137 * u.km, np.radians(lon)
    return EarthLocation.from_geocentric(a * c * np.cos(L), a * c * np.sin(L), a * s)


def sun_earth(td):
    g = lambda n: np.array([EPH.get_particle(n, x).xyz for x in td])
    return g("Sun"), g("Earth")


def observer(t, loc=None, km=None):
    td = t.tdb.jd - JR
    e = sun_earth(td)[1]
    return td, e + (km / AU_KM if km is not None else loc.get_gcrs_posvel(t)[0].xyz.to_value(u.au).T)


def all_observers(o):
    P = np.zeros((len(o["ra"]), 3))
    td = o["t"].tdb.jd - JR
    for s in sorted(set(o["stn"])):
        k = o["stn"] == s
        P[k] = observer(o["t"][k], km=o["pos"][k])[1] if s == "C51" else observer(o["t"][k], loc=site(s))[1]
    return td, P


def path(par, td, P, sun, law=R2, kick=None, t0=0.0):
    """Astrometric RA, Dec (rad). par = barycentric state at t0, A2, and a velocity change at date `kick`."""
    out = np.zeros((len(td), 2))
    for part in (np.argsort(td)[::-1][np.sort(td)[::-1] < t0], np.argsort(td)[np.sort(td) >= t0]):
        if not len(part):
            continue
        sim = rebound.Simulation()
        sim.t = t0
        sim.add(x=par[0], y=par[1], z=par[2], vx=par[3], vy=par[4], vz=par[5])
        ex = assist.Extras(sim, EPH)
        ex.particle_params = np.array([0.0, par[6], 0.0])
        ex.alpha, ex.nk, ex.nm, ex.nn, ex.r0 = law
        if "NON_GRAVITATIONAL" not in ex.forces:
            ex.forces = ex.forces + ["NON_GRAVITATIONAL"]
        done = kick is None
        for j in part:
            if not done and td[j] < kick:
                sim.integrate(kick)
                q = sim.particles[0]
                q.vx -= par[7]; q.vy -= par[8]; q.vz -= par[9]
                done = True
            sim.integrate(td[j])
            q = sim.particles[0]
            x, v = np.array([q.x, q.y, q.z]), np.array([q.vx, q.vy, q.vz])
            h = x - sun[j]
            acc = -2.959122e-4 * h / np.linalg.norm(h) ** 3
            lt = np.linalg.norm(x - P[j]) / C
            for _ in range(4):
                r = x - v * lt + 0.5 * acc * lt * lt - P[j]
                lt = np.linalg.norm(r) / C
            out[j] = np.arctan2(r[1], r[0]), np.arcsin(r[2] / np.linalg.norm(r))
    return out


STEP = np.r_[[1e-7] * 3, [1e-9] * 3, 1e-12, [1e-9] * 3]


def fit(start, t0, td, P, ra, de, sig, free, law=R2, kick=None):
    sun = sun_earth(td)[0]
    par = np.array(start, float)
    idx = list(range(6)) + list(free)

    def res(p):
        m = path(p, td, P, sun, law, kick, t0)
        return (np.c_[((ra - m[:, 0] + np.pi) % (2 * np.pi) - np.pi) * np.cos(de), de - m[:, 1]] * AS / sig[:, None]).ravel()

    for _ in range(7):
        r = res(par)
        J = np.array([(res(par + STEP * np.eye(10)[k]) - res(par - STEP * np.eye(10)[k])) / 2 for k in idx]).T
        dx = np.linalg.lstsq(J, -r, rcond=1e-13)[0]
        par[idx] += dx * STEP[idx]
        if abs(dx).max() < 1e-2:
            break
    cov = np.linalg.pinv(J.T @ J, rcond=1e-15) * np.outer(STEP[idx], STEP[idx])
    return par, cov, float((res(par) ** 2).sum()), res(par).reshape(-1, 2)


def start_state():
    """JPL Horizons barycentric state at JD 2459600.5 TDB, only a starting guess."""
    q = dict(format="text", COMMAND="'DES=2010 HY22;'", OBJ_DATA="NO", MAKE_EPHEM="YES", EPHEM_TYPE="VECTORS", CENTER="'500@0'",
             REF_PLANE="FRAME", TLIST="2459600.5", OUT_UNITS="AU-D", VEC_TABLE="2", CSV_FORMAT="YES")
    x = fetch("horizons.txt", "https://ssd.jpl.nasa.gov/api/horizons.api", params=q).decode()
    row = x.split("$$SOE")[1].split("$$EOE")[0].strip().split(",")
    return np.r_[[float(v) for v in row[2:8]], 0, 0, 0, 0], 2459600.5 - JR


# ------------------------------------------------------------------ images
def matched(im, s):
    """Flux of a Gaussian source of width s plus a free local mean, at every pixel."""
    n = int(np.ceil(4 * s))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    k = np.exp(-(x * x + y * y) / 2 / s / s) * (x * x + y * y <= n * n)
    k /= k.sum()
    d = (x * x + y * y <= n * n).astype(float)
    ok = np.isfinite(im).astype(float)
    v = np.where(ok > 0, im, 0)
    c = lambda a, b: fftconvolve(a, b, mode="same")
    n0, sk, skk, sv, svk = c(ok, d), c(ok, k), c(ok, k * k), c(v, d), c(v, k)
    with np.errstate(all="ignore"):
        r = (svk - sk * sv / n0) / (skk - sk * sk / n0)
    r[c(ok, k) < 0.7] = np.nan
    return r


# Absolute magnitudes from the asteroid's own reported DECam photometry (g, r 2015; r, i, z 2022), G = 0.15
HMAG = dict(g=17.28, r=16.77, i=16.26, z=16.27)
PS1 = """2517.056 r.55252_30250|2517.056 r.55252_31494|2517.056 i.55252_32986|2517.057 z.55254_37468|2517.057 z.55254_38325
2517.057 z.55254_39407|2517.057 z.55254_40340|2473.092 g.55272_33161""".replace("\n", "|").split("|")


def phase_term(r, dl, R):
    a = np.arccos((r * r + dl * dl - R * R) / 2 / r / dl)
    f = lambda A, B: np.exp(-A * np.tan(a / 2) ** B)
    return 5 * np.log10(r * dl) - 2.5 * np.log10(0.85 * f(3.33, 0.63) + 0.15 * f(1.87, 1.22))


def panstarrs(models, t0):
    """Flux on two paths in eight exposures, in units of the asteroid's known brightness."""
    F, seen = [], []
    for e in PS1:
        cell, lab = e.split()
        proj, sky = cell.split(".")
        w = f"/rings.v3.skycell/{proj}/{sky}/rings.v3.skycell.{cell}.wrp.{lab}.fits"
        s = f"/rings.v3.skycell/{proj}/{sky}/rings.v3.skycell.{cell}.stk.{lab[0]}.unconv.fits"
        where = {"55252": (164.879, 66.1065), "55254": (163.55, 66.0065), "55272": (153.8538, 63.9332)}[lab[2:7]]
        pair = []
        for kind, u_ in (("sci", w), ("ref", s)):
            url = f"https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?ra={where[0]}&dec={where[1]}&size=1600&format=fits&red={u_}"
            pair.append(fits.open(io.BytesIO(fetch(f"ps1/{kind}.{lab}.fits", url, b"SIMPLE")))[0])
        F.append((lab, *pair))
    t = Time([f[1].header["MJD-OBS"] + f[1].header["EXPTIME"] / 172800 for f in F], format="mjd", scale="tai").utc
    td, P = observer(t, loc=site("F51"))
    sun, earth = sun_earth(td)
    sky = np.array([path(m, td, P, sun, t0=t0) for m in models])
    stars = []
    for ra, de in ((164.879, 66.1065), (163.55, 66.0065), (153.8538, 63.9332)):
        txt = fetch(f"ps1/stars{ra:.0f}.csv", "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv", params={
            "ra": ra, "dec": de, "radius": 0.08, "nDetections.gte": 6, "pagesize": 20000,
            "columns": "[raMean,decMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,zMeanPSFMag,iMeanKronMag]"}).decode()
        stars += [{k: float(v or -999) for k, v in r.items()} for r in csv.DictReader(io.StringIO(txt))]
    S = {k: np.array([r[k] for r in stars]) for k in stars[0]}
    D = []
    for j, (lab, sci, ref) in enumerate(F):
        im, w, b = sci.data.astype(float), WCS(sci.header), lab[0]
        s = sci.header["CHIP.SEEING"] / 2.355
        x, y = w.all_world2pix(S["raMean"], S["decMean"], 0)
        m = S[b + "MeanPSFMag"]
        k = (x > 20) & (y > 20) & (x < im.shape[1] - 20) & (y < im.shape[0] - 20) & (m > 15) & (m < 20.7) & (abs(S["iMeanPSFMag"] - S["iMeanKronMag"]) < 0.15)

        def calibrated(a):
            f = matched(a, s)
            z = []
            for xx, yy, mm in zip(x[k], y[k], m[k]):
                c = f[int(yy) - 2:int(yy) + 4, int(xx) - 2:int(xx) + 4]
                if np.isfinite(c).any() and np.nanmax(c) > 0:
                    z.append(mm + 2.5 * np.log10(np.nanmax(c)))
            return f * 10 ** (-0.4 * (np.median(z) - 23.9))

        sm, rm = calibrated(im), calibrated(ref.data.astype(float))
        # noise: the same measurement at random places away from catalogue stars
        rng = np.random.default_rng(j)
        q = rng.uniform(40, min(im.shape) - 40, (6000, 2))
        q = q[np.min(np.hypot(q[:, :1] - x[None], q[:, 1:] - y[None]), axis=1) > 16]
        v = map_coordinates(np.nan_to_num(sm, nan=-1e9), q.T[::-1], order=1)
        v = v[v > -1e8]
        sg = 1.4826 * np.median(abs(v - np.median(v)))
        g = np.degrees(sky[:, j])
        pos = np.array([w.all_world2pix(a, d, 0) for a, d in g], float)
        c = np.cos(np.radians(g[0, 1]))
        J = np.array(w.all_world2pix([[g[0, 0] + 1 / 3600 / c, g[0, 1]], [g[0, 0], g[0, 1] + 1 / 3600]], 0)) - pos[0]
        X = body(models[0], t0, td[j])
        r_, dl, R = np.linalg.norm(X - sun[j]), np.linalg.norm(X - P[j]), np.linalg.norm(P[j] - sun[j])
        exp = 10 ** (-0.4 * (HMAG[b] + phase_term(r_, dl, R) - 23.9))
        D.append(dict(map=np.nan_to_num(sm - rm, nan=-1e9), pos=pos, J=J, exp=exp, sg=sg, s=s * 0.25))
    e, sg = np.array([d["exp"] for d in D]), np.array([d["sg"] for d in D])
    W, N = e / sg**2, (e * e / sg**2).sum()

    def ratio(which, off):
        V = np.array([map_coordinates(d["map"], (d["pos"][which][:, None] + d["J"].T @ off.T)[::-1], order=1, cval=-1e9) for d in D])
        return np.where((V > -1e6).all(0), V.T @ W / N, np.nan), V

    rng = np.random.default_rng(20261222)
    sh = rng.uniform(-28, 28, (12000, 2))
    sh = sh[np.hypot(*sh.T) > 7]
    r = ratio(0, sh)[0]
    r = r[np.isfinite(r)][:2000]
    err = 1.4826 * np.median(abs(r - np.median(r)))
    z = np.zeros((1, 2))
    a = [ratio(p, z)[0][0] for p in (0, 1)]
    print("\nPan-STARRS1, 8 exposures, 25 Feb to 17 Mar 2010. Light in units of the asteroid's known brightness (error %.2f):" % err)
    print("   on the gravity path   %+.2f" % a[0])
    print("   on the displaced path %+.2f   (empty places this bright: %.1f%% of %d)" % (a[1], 100 * np.mean(r >= a[1]), len(r)))
    # how often would the known asteroid, sitting near the gravity path, look this empty?
    v = np.arange(-1, 1.01, 0.2)
    dk = np.array([(p, q) for p in v for q in v if p * p + q * q <= 1.0001])
    best = np.nanmax(ratio(0, dk)[0])
    B = [ratio(0, c + dk)[1] for c in sh[:3000]]
    B = np.array([b for b in B if (b > -1e6).all()])
    wid = np.array([d["s"] for d in D])
    for scale, txt in ((1.0, "as bright as usual"), (0.76, "0.3 mag fainter than usual")):
        p = rng.normal(size=(len(B), 2)) * [0.20, 0.31]
        r2 = ((dk[None] - p[:, None]) ** 2).sum(-1)
        lc = 10 ** (-0.4 * rng.normal(0, 0.15, (len(B), 8)))
        m = ((B + (scale * e * lc)[:, :, None] * np.exp(-r2[:, None] / 4 / wid[None, :, None] ** 2)) * W[None, :, None]).sum(1) / N
        print('   body on the gravity path, %s: nothing brighter than seen (%.2f) within 1" in %.1f%% of %d trials' % (txt, best, 100 * np.mean(m.max(1) <= best), len(B)))
    v = np.arange(-9, 9.01, 0.2)
    x, y = np.meshgrid(v, v)
    return np.nan_to_num(ratio(0, np.c_[x.ravel(), y.ravel()])[0].reshape(x.shape))


def body(par, t0, t):
    sim = rebound.Simulation()
    sim.t = t0
    sim.add(x=par[0], y=par[1], z=par[2], vx=par[3], vy=par[4], vz=par[5])
    assist_ = assist.Extras(sim, EPH)
    sim.integrate(t)
    q = sim.particles[0]
    return np.array([q.x, q.y, q.z])


def wise(models, t0):
    """Stack the 12-micron exposures that cover the gravity path. Position of the light relative to that path."""
    t = Time(np.linspace(55305.7, 55311.6, 60), format="mjd", scale="utc")
    td, P = observer(t, km=np.zeros((60, 3)))
    g = np.degrees(path(models[0], td, P, sun_earth(td)[0], t0=t0))
    q = ("select scan_id,frame_num,mjd_obs,qual_frame,ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4 from allsky_4band_p1bm_frm where band=3 and "
         f"mjd_obs between {t.mjd[0]} and {t.mjd[-1]} and crval1 between {g[:, 0].min() % 360 - 1.3} and {g[:, 0].max() % 360 + 1.3} "
         f"and crval2 between {g[:, 1].min() - .7} and {g[:, 1].max() + .7}")
    rows = list(csv.DictReader(io.StringIO(fetch("wise/frames.csv", "https://irsa.ipac.caltech.edu/TAP/sync", b"scan_id", params=dict(query=q, format="csv")).decode())))
    use = []
    for f in rows:
        m = float(f["mjd_obs"])
        a, d = np.interp(m, t.mjd, g[:, 0] % 360), np.interp(m, t.mjd, g[:, 1])
        X = [(float(f[f"ra{k}"]) - a) * np.cos(np.radians(d)) for k in (1, 2, 3, 4)]
        Y = [float(f[f"dec{k}"]) - d for k in (1, 2, 3, 4)]
        s = [X[i] * Y[(i + 1) % 4] - X[(i + 1) % 4] * Y[i] for i in range(4)]
        if float(f["qual_frame"]) > 0 and (min(s) > 0 or max(s) < 0):
            use.append((f["scan_id"], int(f["frame_num"]), a, d))

    def get(f):
        s, n, a, d = f
        url = f"https://irsa.ipac.caltech.edu/ibe/data/wise/allsky/4band_p1bm_frm/{s[-2:]}/{s}/{n:03d}/{s}{n:03d}-w3-int-1b.fits"
        try:
            return fits.open(io.BytesIO(fetch(f"wise/{s}{n:03d}.fits", url, b"SIMPLE", params=dict(center=f"{a:.6f},{d:.6f}", size="240arcsec", gzip="false"))))[0]
        except IOError:
            return None

    with ThreadPoolExecutor(4) as p:
        H = [h for h in p.map(get, use) if h is not None]
    t = Time([h.header["MJD_OBS"] for h in H], format="mjd", scale="utc")
    loc = EarthLocation.from_geodetic([h.header["GEOLON"] for h in H] * u.deg, [h.header["GEOLAT"] for h in H] * u.deg, [h.header["GEOALT"] for h in H] * u.km)
    td, P = observer(t, loc=loc)
    g = np.degrees(path(models[0], td, P, sun_earth(td)[0], t0=t0))
    v = np.arange(-9, 9.01, 0.25)
    xy = np.array(np.meshgrid(v, v)).reshape(2, -1)
    Z = []
    for h, (a, d) in zip(H, g):
        im, w = h.data.astype(float), WCS(h.header)
        p = np.array(w.all_world2pix([[a, d], [a + 1 / 3600 / np.cos(np.radians(d)), d], [a, d + 1 / 3600]], 0)).T
        if p[:, 0].min() < 6 or p[0, 0] > im.shape[1] - 7 or p[1, 0] > im.shape[0] - 7:
            continue
        ok = np.isfinite(im)
        b = gaussian_filter(np.where(ok, im - np.nanmedian(im), 0), 1.05)
        b[gaussian_filter(ok.astype(float), 1.05) < 0.85] = np.nan
        b -= np.nanmedian(b)
        b /= 1.4826 * np.nanmedian(abs(b))
        Z.append(map_coordinates(b, (p[:, :1] + (p[:, 1:] - p[:, :1]) @ xy)[::-1], order=1, cval=np.nan))
    S = np.nansum(Z, 0) / np.sqrt(np.isfinite(Z).sum(0))
    k = np.nanargmax(S)
    print('\nWISE 12 micron, %d exposures, 21 to 24 Apr 2010: light peaks %+.2f" east, %+.2f" north of the gravity path (%.2f")' % (len(Z), *xy[:, k], np.hypot(*xy[:, k])))
    return xy[:, k], S.reshape(len(v), len(v)) / S[k]


def figure(left, right, w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, mute, blue, orange = "#1a1a19", "#5f5e5a", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": ink, "axes.labelcolor": mute, "xtick.color": mute, "ytick.color": mute})
    f, ax = plt.subplots(1, 2, figsize=(7.2, 4.1), sharey=True)
    box = dict(fc="white", ec="none", alpha=0.85, pad=1.3)
    for x, im, title, sun, src in ((ax[0], left, "Visible light, Pan-STARRS1\n25 Feb to 17 Mar 2010, 8 images", 185, (2.71, -4.81)),
                                   (ax[1], right, "12 µm heat, WISE\n21 to 24 Apr 2010, 31 images", 119, w)):
        x.imshow(im, origin="lower", extent=[-9.1, 9.1, -9.1, 9.1], cmap="Greys", vmin=-0.1, vmax=1.0, interpolation="bilinear")
        x.set_xlim(9, -9); x.set_ylim(-9, 9)
        x.set_title(title, fontsize=9.5, loc="left", color=ink)
        d = 8.2 * np.array([np.sin(np.radians(sun)), np.cos(np.radians(sun))])
        x.annotate("", d, (0, 0), arrowprops=dict(arrowstyle="-|>", color=blue, lw=1.6, ls=(0, (4, 2)), shrinkA=0, shrinkB=0))
        x.plot(0, 0, "o", ms=9, color=blue, mec="white", mew=1.6)
        x.add_patch(plt.Circle(src, 1.5, fill=False, lw=2.2, color=orange))
        x.text(0, 1.25, "gravity puts it here", ha="center", fontsize=8.5, bbox=box)
        x.set_xticks([8, 4, 0, -4, -8]); x.set_yticks([-8, -4, 0, 4, 8]); x.tick_params(length=2)
        x.set_xlabel("arcsec east of the gravity prediction")
        for q in x.spines.values():
            q.set_color("#c9c8c2")
    ax[0].text(4.5, -4.8, "light is\nhere", ha="right", va="center", fontsize=8.5, bbox=box)
    ax[1].text(w[0], -4.2, "light is here", ha="center", fontsize=8.5, bbox=box)
    ax[0].text(-1.0, -7.6, "dust would\ndrift this way", ha="left", va="center", fontsize=8.5, bbox=box)
    ax[1].text(4.2, -6.4, "dust would\ndrift this way", ha="center", va="center", fontsize=8.5, bbox=box)
    ax[0].set_ylabel("arcsec north of the gravity prediction")
    f.tight_layout(w_pad=1.5)
    f.savefig(HERE / "shift.png", dpi=220)
    f.savefig(HERE / "shift.pdf", metadata=dict(CreationDate=None, Creator=None, Producer=None))


def dust(G, t0):
    """Directions on the sky that dust released at rest from a body on the gravity path could take."""
    print("\nDust released at rest from a body on the gravity path, 1 to 15 arcsec away (position angle, north through east):")
    for m, code, seen in ((55252.3158, "F51", (2.83, -5.12)), (55254.3890, "F51", (2.57, -4.90)), (55308.6, None, (3.25, -1.25))):
        t = Time([m], format="mjd", scale="utc")
        td, P = observer(t, loc=site(code)) if code else observer(t, km=np.zeros((1, 3)))
        s = EPH.get_particle("Sun", td[0])
        S = np.array([s.x, s.y, s.z, s.vx, s.vy, s.vz])
        sim = rebound.Simulation()
        sim.t = t0
        sim.add(x=G[0], y=G[1], z=G[2], vx=G[3], vy=G[4], vz=G[5])
        ex = assist.Extras(sim, EPH)
        sim.integrate(td[0])
        q = sim.particles[0]
        X = np.array([q.x, q.y, q.z, q.vx, q.vy, q.vz]) - S
        l0 = X[:3] + S[:3] - P[0]
        d0 = np.linalg.norm(l0)
        ra, de = np.arctan2(l0[1], l0[0]), np.arcsin(l0[2] / d0)
        e = np.array([-np.sin(ra), np.cos(ra), 0])
        n = np.array([-np.sin(de) * np.cos(ra), -np.sin(de) * np.sin(ra), np.cos(de)])
        out = []
        beta = np.geomspace(1e-5, 0.9, 40)
        for age in np.geomspace(5, 1100, 40):
            back = twobody(X[None], np.zeros(1), -age)
            y = twobody(np.repeat(back, 40, 0), beta, age)
            l = y[:, :3] + S[:3] - P[0]
            out.append(np.c_[l @ e, l @ n] / (l @ l0 / d0)[:, None] * AS)
        out = np.concatenate(out)
        r = np.hypot(*out.T)
        pa = np.degrees(np.arctan2(*out.T)) % 360
        near = pa[(r > 1) & (r < 15)]
        print("   %s: between %.0f and %.0f; light seen at %.0f; nearest reachable spot %.1f arcsec from it" % (
            t[0].iso[:10], near.min(), near.max(), np.degrees(np.arctan2(*seen)) % 360, np.hypot(*(out - np.array(seen)).T).min()))


def twobody(x, beta, dt):
    n, m = len(x), 2.959122082855911e-4 * (1 - beta)

    def f(_, y):
        y = y.reshape(6, n)
        return np.r_[(y[3:] * dt).ravel(), (-m * y[:3] / np.sqrt((y[:3] ** 2).sum(0)) ** 3 * dt).ravel()]

    return solve_ivp(f, (0, 1), x.T.ravel(), rtol=1e-9, atol=1e-12).y[:, -1].reshape(6, n).T


def forecast(G, push, kick, t0):
    d = ["2028-04-15", "2029-05-10", "2030-08-15", "2031-01-20"]
    t = Time(d, scale="utc")
    td, P = observer(t, km=np.zeros((len(d), 3)))
    sun = sun_earth(td)[0]
    a, b, c = (path(p, td, P, sun, t0=t0) for p in (G, push, kick))
    print("\nWhere next (geocentric). Arcsec east, north of the gravity path fitted to 2015-2023:")
    for i, x in enumerate(d):
        o = [((q[i, 0] - a[i, 0]) * np.cos(a[i, 1]) * AS, (q[i, 1] - a[i, 1]) * AS) for q in (b, c)]
        print("   %s  RA %.4f Dec %+.4f   steady push %+.1f %+.1f   one kick in 2016 %+.1f %+.1f" % (x, np.degrees(a[i, 0]) % 360, np.degrees(a[i, 1]), *o[0], *o[1]))


def published(o, td, P, ra, de, late, G, t0):
    """The same fits with none of our own 2010 measurements: only positions reported to the Minor Planet Center."""
    w = o["stn"] == "C51"
    k = late | w
    print("\nReported positions only, %d of 2015 to 2023 and %d by WISE in 2010, %d numbers:" % (late.sum(), w.sum(), 2 * k.sum()))
    for s in (1.0, 2.0):
        sig = np.where(w, s, o["sig"])
        d = (td[k], P[k], ra[k], de[k], sig[k])
        a, (p, cv, c, _) = fit(G, t0, *d, [])[2], fit(G, t0, *d, [6])
        print('   WISE positions good to %.0f"   gravity alone chi2 %.1f   steady push chi2 %.1f   A2 = (%.1f +- %.1f)e-11 au/d^2' % (s, a, c, p[6] * 1e11, cv[-1, -1] ** 0.5 * 1e11))


def main():
    CACHE.mkdir(exist_ok=True)
    o = observations()
    td, P = all_observers(o)
    ra, de = np.radians(o["ra"]), np.radians(o["dec"])
    late = (o["t"].mjd > 56000) & (o["stn"] != "W62")
    x0, t0 = start_state()
    pick = lambda k: (td[k], P[k], ra[k], de[k], o["sig"][k])
    G, _, c, _ = fit(x0, t0, *pick(late), [])
    print("Gravity alone, %d positions 2015 to 2023: chi2 %.1f" % (late.sum(), c))
    T0 = G.copy()
    T0[6] = -4e-11
    T, _, c, _ = fit(T0, t0, *pick(late), [])
    print("Displaced path, same positions, A2 held at -4e-11 au/d^2: chi2 %.1f" % c)
    left = panstarrs([G, T], t0)
    w, right = wise([G, T], t0)
    figure(left, right, w)

    # the 2010 light as positions, for the steady-push and single-kick fits
    tm = Time([55252.3158, 55254.3890, 55272.3315], format="mjd", scale="utc")
    a, A = observer(tm, loc=site("F51"))
    # The WISE stack counts as two points. On 33 ordinary asteroids stacked the same way the light sat 0.04" west
    # and 0.54" north of where their orbits put them, so that average is taken off here (and only here).
    k = np.flatnonzero(o["stn"] == "C51")[[3, 11]]
    te, Pe = np.r_[a, td[k]], np.r_[A, P[k]]
    off = np.array([[2.83, -5.12], [2.57, -4.90], [2.52, -4.70], w - [-0.04, 0.54], w - [-0.04, 0.54]])
    g = path(G, te, Pe, sun_earth(te)[0], t0=t0)
    all_ = (np.r_[te, td[late]], np.r_[Pe, P[late]], np.r_[g[:, 0] + off[:, 0] / AS / np.cos(g[:, 1]), ra[late]],
            np.r_[g[:, 1] + off[:, 1] / AS, de[late]], np.r_[[0.35, 0.35, 0.8, 0.45, 0.45], o["sig"][late]])
    print("\nFits to 2010 (our 3 Pan-STARRS1 and 2 WISE measurements) and 2015 to 2023 (%d reported positions), %d numbers:" % (late.sum(), 2 * len(all_[0])))
    print("   gravity alone               chi2 %.1f" % fit(G, t0, *all_, [])[2])
    for law, n in ((R2, "1/r^2"), (WATER, "water ice")):
        p, cv, c, _ = fit(G, t0, *all_, [6], law=law)
        if law is R2:
            push = p.copy()
        print("   steady push, %-9s      chi2 %.1f   A2 = (%.1f +- %.1f)e-11 au/d^2" % (n, c, p[6] * 1e11, cv[-1, -1] ** 0.5 * 1e11))
    p, cv, c, _ = fit(G, t0, *all_, [7, 8, 9], kick=PERIHELION_2016)
    m = AU_KM * 1e5 / 86400
    print("   one kick, May 2016          chi2 %.1f   speed change (x, y, z) %s cm/s" % (c, np.round(p[7:] * m, 1)))
    published(o, td, P, ra, de, late, G, t0)
    dust(G, t0)
    forecast(G, push, np.r_[p[:7], 0, 0, 0], t0)


if __name__ == "__main__":
    main()
