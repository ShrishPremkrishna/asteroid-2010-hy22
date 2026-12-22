#!/usr/bin/env python3
"""Is there extra light around 2010 HY22 in ZTF images of July and August 2023?

    python3 coma.py              the asteroid, and the same sky on nights when it was elsewhere (about 210 small files)
    python3 coma.py --controls   also the ordinary asteroids moving at a similar speed (about 440 more files)

Needs numpy, scipy, astropy, requests, matplotlib. frames.csv lists every image, the predicted position, the
motion in 30 s and the brightness term 5 log(r delta) + phase. The archive limits heavy use, so files come two at
a time; the first run can take 10 to 60 minutes. Downloads are kept in ./cache/ztf.
"""
import csv, os, sys, time, warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("HY22_CACHE", HERE / "cache")) / "ztf"
BASE = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/"
PIX, STEP = 1.012, 0.5
g = np.arange(-14, 14.01, STEP)
E, N = np.meshgrid(g, g)
OFF, R = np.c_[E.ravel(), N.ravel()], np.hypot(E, N)
CORE, RING, SKY = R < 3, (R > 3) & (R < 8), (R > 10) & (R < 14)
BARE_H = 16.77  # r-band absolute magnitude of the bare body, DECam 2015 and 2022


def urls(f):
    s, F, c = f["image"], f"{int(f['field']):06d}", f"c{int(f['ccd']):02d}"
    q = f"?center={float(f['ra']):.6f},{float(f['dec']):.6f}&size=200arcsec&gzip=false"
    return (f"{BASE}sci/{s[:4]}/{s[4:8]}/{s[8:]}/ztf_{s}_{F}_zr_{c}_o_q{f['quad']}_sciimg.fits{q}",
            f"{BASE}ref/{F[:3]}/field{F}/zr/ccd{int(f['ccd']):02d}/q{f['quad']}/ztf_{F}_zr_{c}_q{f['quad']}_refimg.fits{q}")


def names(f):
    tag = f"{f['object'].replace(' ', '_')}.{f['set']}.{f['image']}"
    return CACHE / (tag + ".sci.fits"), CACHE / (tag + ".ref.fits")


def fetch(job):
    u, p = job
    for k in range(15):
        if p.exists():
            return True
        try:
            r = requests.get(u, timeout=150)
            if r.ok and r.content[:6] == b"SIMPLE":
                p.write_bytes(r.content)
                return True
            if r.status_code == 404 or (r.status_code == 500 and k > 1):
                return False  # not in the archive, or the position falls outside the reference image
        except requests.RequestException:
            pass
        time.sleep(5 + 4 * k)
    return False


def matched(im, s):
    n = int(np.ceil(4 * s))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    k = np.exp(-(x * x + y * y) / 2 / s / s) * (x * x + y * y <= n * n)
    k /= k.sum()
    d = (x * x + y * y <= n * n).astype(float)
    ok, v = np.isfinite(im).astype(float), np.nan_to_num(im)
    c = lambda a, b: fftconvolve(a, b, mode="same")
    n0, sk, skk = c(ok, d), c(ok, k), c(ok, k * k)
    r = (c(v, k) - sk * c(v, d) / n0) / (skk - sk * sk / n0)
    r[sk < 0.7] = np.nan
    return r


def prepare(f):
    """Difference image and geometry for one frame, or the reason it is not used. The body's own light is never consulted."""
    a, b = names(f)
    if not (a.exists() and b.exists()):
        return "missing"
    im, h = fits.getdata(a, header=True)
    rf, rh = fits.getdata(b, header=True)
    im, rf, w, rw = im.astype(float), rf.astype(float), WCS(h), WCS(rh)
    ra, dec = float(f["ra"]), float(f["dec"])
    x, y = map(float, w.all_world2pix(ra, dec, 0))
    u, v = map(float, rw.all_world2pix(ra, dec, 0))
    H, W = im.shape

    def bad(q, p, r):
        c = q[max(int(r) - 7, 0):int(r) + 9, max(int(p) - 7, 0):int(p) + 9]
        return c.shape != (16, 16) or not np.isfinite(c).all()

    if h["SEEING"] > 4:
        return "seeing"
    if min(x, y, W - 1 - x, H - 1 - y) < 15:
        return "edge"
    if bad(im, x, y) or bad(rf, u, v):
        return "bad pixels"
    med = np.nanmedian(im)
    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    uu, vv = rw.all_world2pix(*w.all_pix2world(X.ravel(), Y.ravel(), 0), 0)
    ref = map_coordinates(np.nan_to_num(rf - np.nanmedian(rf)), [vv, uu], order=1).reshape(H, W)
    ref *= 10 ** (-0.4 * (rh.get("MAGZP", 26.0) - h["MAGZP"]))
    near = np.hypot(X - x, Y - y) < 4 / PIX
    if f["set"] != "absent" and np.nanmax(matched(ref, max(h["SEEING"], 1.5) / 2.355 / PIX)[near]) > 10 ** (-0.4 * (21 - h["MAGZP"])):
        return "star underneath"
    best = None
    for s in (0, 0.5, 0.8, 1.1, 1.4, 1.8):  # match the sharpness of the reference, then subtract
        z = gaussian_filter(ref, s) if s else ref
        m = (abs(z) < np.nanpercentile(abs(z), 99.7)) & np.isfinite(im)
        k = (z[m] * (im - med)[m]).sum() / (z[m] ** 2).sum()
        e = np.std((im - med - k * z)[m])
        if best is None or e < best[0]:
            best = (e, k * z)
    c = 10 ** (0.4 * (23.9 - h["MAGZP"]))  # to microjansky
    diff = (im - med - best[1]) * c
    diff[gaussian_filter(ref, 1.5) > 10 ** (-0.4 * (18.5 - h["MAGZP"])) / 20] = np.nan
    J = np.array(w.all_world2pix([[ra + 1 / 3600 / np.cos(np.radians(dec)), dec], [ra, dec + 1 / 3600]], 0)) - [x, y]
    out = dict(diff=diff, raw=(im - med) * c, x=x, y=y, J=J, mot=np.array([float(f["move_e"]), float(f["move_n"])]),
               scale=10 ** (0.4 * float(f["dmag"])), r=float(f["r_au"]), night=f["night"], seeing=h["SEEING"])
    out["star"] = star(out)
    return out


def cut(f, sh=(0.0, 0.0), im=None, at=None, order=1):
    a = f["diff"] if im is None else im
    p = np.array([f["x"], f["y"]] if at is None else at)[:, None] + f["J"].T @ (OFF + np.array(sh)).T
    v = map_coordinates(np.nan_to_num(a), p[::-1], order=order, mode="constant")
    v[map_coordinates(np.isfinite(a).astype(float), p[::-1], order=1) < 0.999] = np.nan
    return v.reshape(E.shape) / PIX**2


def star(f):
    """Clean stars in the same frame, smeared by the body's motion, scaled to unit light inside 3 arcsec."""
    im = np.nan_to_num(f["raw"])
    H, W = im.shape
    sd, out = 1.48 * np.median(abs(im)), []
    for b, a in zip(*np.where((im == maximum_filter(im, 25)) & (im > 0))):
        if min(a, b, W - 1 - a, H - 1 - b) < 20 or not 15 * sd < im[b, a] < 400 * sd or np.hypot(a - f["x"], b - f["y"]) < 15:
            continue
        c = im[b - 4:b + 5, a - 4:a + 5]
        cy, cx = np.mgrid[-4:5, -4:5]
        px = py = 0.0
        for _ in range(40):  # Gaussian-weighted centre, repeated until it settles
            t = c * np.exp(-((cx - px) ** 2 + (cy - py) ** 2) / 2 / 1.2**2)
            px, py = px + 1.5 * (t * (cx - px)).sum() / t.sum(), py + 1.5 * (t * (cy - py)).sum() / t.sum()
        if not np.hypot(px, py) < 1.5:
            continue
        q = (a + px, b + py)
        m = np.mean([cut(f, -t * f["mot"], im, q, 3) for t in np.linspace(-0.5, 0.5, 7)], 0)
        m = m - np.nanmedian(m[SKY])
        co, e = m[R < 2].sum(), m[(R > 6) & (R < 10)]
        if co > 0 and np.isfinite(m).all() and abs(np.median(e)) * 200 / co < 0.1 and e.max() < 0.08 * m.max():
            out.append(m / (m[CORE].sum() * STEP**2))
    return np.median(out, 0) if len(out) >= 2 else None


def light(v):
    """Light inside 3 arcsec, and between 3 and 8 arcsec, above the sky at 10 to 14 arcsec."""
    if np.isfinite(v[SKY]).mean() < 0.6 or np.isfinite(v[RING]).mean() < 0.8 or not np.isfinite(v[CORE]).all():
        return np.nan, np.nan
    v = v - np.nanmedian(v[SKY])
    return v[CORE].sum() * STEP**2, np.nanmean(v[RING]) * RING.sum() * STEP**2


def summary(F, n=150):
    """The body against empty places on the same moving track."""
    rng = np.random.default_rng(1)
    sc = np.array([f["scale"] for f in F])
    T = np.array([light(cut(f)) for f in F]) * sc[:, None]
    th, q = rng.uniform(0, 2 * np.pi, n), rng.uniform(20, 70, n)
    M = np.array([[light(cut(f, (b * np.cos(a), b * np.sin(a)))) for f in F] for a, b in zip(th, q)]) * sc[None, :, None]
    e = 1.48 * np.nanmedian(abs(M - np.nanmedian(M, 0)), 0)
    k = np.isfinite(T).all(1)
    w = 1 / e**2
    mean = lambda x, j: np.nansum(x * w[k, j], -1) / np.nansum(w[k, j] * np.isfinite(x), -1)
    b0, b1 = mean(M[:, k, 0], 0), mean(M[:, k, 1], 1)
    sd = lambda x: 1.48 * np.nanmedian(abs(x - np.nanmedian(x)))
    return dict(n=int(k.sum()), core=mean(T[k, 0], 0), ecore=sd(b0), ring=mean(T[k, 1], 1) - np.nanmedian(b1), ering=sd(b1),
                positive=float(np.mean(T[k, 1] > 0)), T=T, e=e, k=k)


def stack(F, w, norm=None):
    V = np.array([cut(f) * f["scale"] / (1 if norm is None else norm) for f in F])
    V -= np.nanmedian(V[:, SKY], 1)[:, None, None]
    k = np.isfinite(V)
    return np.nansum(V * w[:, None, None], 0) / (k * w[:, None, None]).sum(0)


def level(v):
    """Remove a sloping sky, fitted at 9 to 14 arcsec."""
    ann = (R > 9) & (R < 14)
    X, a = np.c_[np.ones(ann.sum()), E[ann], N[ann]], v[ann]
    k = np.isfinite(a)
    if k.mean() < 0.6:
        return v * np.nan
    for _ in range(3):
        c = np.linalg.lstsq(X[k], a[k], rcond=None)[0]
        q = a - X @ c
        k = np.isfinite(a) & (abs(q) < 3 * np.nanstd(q[k]))
    return v - (c[0] + c[1] * E + c[2] * N)


def shape(name, F, z, n=100, fit=False):
    """Light by direction, and the profile, against the same stack made at empty places on the moving track."""
    rng = np.random.default_rng(5)
    w = 1 / z["e"][:, 1] ** 2 * z["k"]
    sh = [(0.0, 0.0)] + [(q * np.cos(t), q * np.sin(t)) for t, q in zip(rng.uniform(0, 6.283, n), rng.uniform(26, 68, n))]

    def add(V):
        k = np.isfinite(V)
        return np.nansum(V * w[:, None, None], 0) / (k * w[:, None, None]).sum(0)

    flat, plain = [], []
    for p in sh:
        V = [cut(f, p) * f["scale"] for f in F]
        flat.append(add(np.array([level(v) for v in V])))
        plain.append(add(np.array([v - np.nanmedian(v[SKY]) for v in V])))
    pa = np.degrees(np.arctan2(E, N)) % 360
    side = [RING & (abs((pa - p + 180) % 360 - 180) <= 45) for p in (0, 90, 180, 270)]
    c = flat[0][CORE].sum() * STEP**2
    q = np.array([[np.nansum(a[m]) * STEP**2 / c for m in side] for a in flat])
    e, d = q[1:].std(0), q[:, 2] - q[:, 0]
    print(f"{name:20s} light at 3-8\" by side, sky slope removed:  " + "  ".join(f"{t} {v:+.2f} +- {s:.2f}" for t, v, s in zip("NESW", q[0], e)) + f"   south minus north {d[0]:+.2f} +- {d[1:].std():.2f}")
    if not fit:
        return
    core = plain[0][CORE].sum() * STEP**2
    good = [i for i, f in enumerate(F) if f["star"] is not None]
    P = np.sum([F[i]["star"] * w[i] for i in good], 0) / w[good].sum()
    pr = lambda a: np.array([np.nanmean(a[(R >= i) & (R < i + 1)]) for i in range(8)])
    D, noise = pr(plain[0]) / core, np.array([pr(a) / core for a in plain[1:]])
    print("\nlight per square arcsec / light in core, by distance:")
    for i in range(8):
        print(f"   {i}-{i + 1}\"   {D[i]:.4f} +- {noise[:, i].std():.4f}   stars {pr(P)[i]:.4f}")
    Ci = np.linalg.inv(np.cov(noise.T))
    sig = np.median([f["seeing"] for f in F]) / 2.355
    g2 = np.arange(-40, 40.01, STEP)
    x, y = np.meshgrid(g2, g2)
    h = gaussian_filter(1 / np.maximum(np.hypot(x, y), 0.25), sig / STEP)
    m, k = len(g2) // 2, len(g) // 2
    h = h[m - k:m + k + 1, m - k:m + k + 1]
    h = h - np.median(h[SKY])
    X = np.c_[pr(P), pr(h)]
    V = np.linalg.inv(X.T @ Ci @ X)
    a = V @ (X.T @ Ci @ D)
    unit = 10 ** (-0.4 * (BARE_H - 23.9)) / core * (P[CORE].sum() / P[R < 9].sum())  # bare body, share of a star inside 3"
    q = D - X @ a
    print(f"point source plus steady 1/distance coma: chi2 {q @ Ci @ q:.1f} for 6; the point source has {a[0] / unit:.2f} +- {V[0, 0] ** .5 / unit:.2f} of the bare body's light; that coma alone gives a ratio of {h[RING].sum() / h[CORE].sum():.2f}")
    y = D - X[:, 0] * unit
    q = y - X[:, 1] * (X[:, 1] @ Ci @ y) / (X[:, 1] @ Ci @ X[:, 1])
    print(f"   with the bare body's full light in the point source: chi2 {q @ Ci @ q:.1f} for 7")


def offset(F, z, n=60):
    """Centre of the bright point relative to the prediction: a round Gaussian fitted inside 2 arcsec. Error from copies put in empty places."""
    rng = np.random.default_rng(8)
    w = 1 / z["e"][:, 0] ** 2 * z["k"]
    m = R < 2
    model = lambda p: p[0] * np.exp(-((E[m] - p[1]) ** 2 + (N[m] - p[2]) ** 2) / 2 / p[3] ** 2) + p[4]

    def add(p):
        V = np.array([cut(f, p) * f["scale"] for f in F])
        V -= np.nanmedian(V[:, SKY], 1)[:, None, None]
        k = np.isfinite(V)
        return (np.nansum(V * w[:, None, None], 0) / (k * w[:, None, None]).sum(0))[m] / z["core"]

    fit = lambda a: least_squares(lambda p: model(p) - a, [0.1, 0, 0, 1, 0]).x
    o = fit(add((0.0, 0.0)))
    e = [fit(add((q * np.cos(t), q * np.sin(t))) + model(o))[1:3] for t, q in zip(rng.uniform(0, 6.283, n), rng.uniform(26, 68, n))]
    return o[1:3], 1.48 * np.median(abs(np.array(e) - np.median(e, 0)), 0)


def main():
    rows = list(csv.DictReader(open(HERE / "frames.csv")))
    if "--controls" not in sys.argv:
        rows = [f for f in rows if f["set"] != "control"]
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(u, p) for f in rows for u, p in zip(urls(f), names(f)) if not p.exists()]
    if jobs:
        print(len(jobs), "files to download")
        with ThreadPoolExecutor(2) as pool:
            got = list(pool.map(fetch, jobs))
        print(sum(got), "arrived,", len(got) - sum(got), "did not")
    S, why = defaultdict(list), defaultdict(int)
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        ready = list(pool.map(prepare, rows, chunksize=4))
    for f, d in zip(rows, ready):
        if isinstance(d, str):
            why[(f["set"], d)] += 1
        else:
            d["image"] = f["image"]
            S[f["set"], f["object"]].append(d)
    print("not used:", dict(why))
    body, absent = S["body", "2010 HY22"], S["absent", "2010 HY22"]
    b, a = summary(body), summary(absent)
    line = lambda n, z, c: print(f'{n:22s} {z["n"]:3d} images   light at 3-8" / light in 3" core {z["ring"] / c:+.2f} +- {z["ering"] / c:.2f}   core {z["core"] / z["ecore"]:.0f} errors above sky')
    line("2010 HY22", b, b["core"])
    line("same sky, body absent", a, b["core"])
    st = np.array([light(f["star"])[1] for f in body if f["star"] is not None])
    print(f'field stars, same motion        light at 3-8" / core {np.median(st):+.2f}')
    bare = 10 ** (-0.4 * (BARE_H - 23.9))
    print("\nnight         r (au)  total light inside 8 arcsec / bare body")
    X = []
    for night in sorted({f["night"] for f in body}):
        q = np.array([f["night"] == night for f in body]) & b["k"]
        if q.any():
            w = 1 / b["e"][q] ** 2
            v, s = (b["T"][q] * w).sum(0) / w.sum(0) / bare, np.hypot(*(1 / np.sqrt(w.sum(0)))) / bare
            X.append((np.mean([f["r"] for f, x in zip(body, q) if x]), v.sum(), s))
            print(f"{night}    {X[-1][0]:.2f}   {v.sum():.1f} +- {s:.1f}")
    o, s = offset(body, b)
    print(f'\ncentral point minus prediction: {o[0]:+.2f} +- {s[0]:.2f}" east, {o[1]:+.2f} +- {s[1]:.2f}" north\n')
    shape("2010 HY22", body, b, fit=True)
    print()
    ctl, cs = [], []
    for (kind, name), F in S.items():
        if kind == "control" and len(F) >= 5:
            z = summary(F)
            if z["core"] > 5 * z["ecore"]:
                line(name, z, z["core"])
                p = offset(F, z, 30)
                if p is not None and z["core"] > 10 * z["ecore"]:
                    print(f'{"":23s}central point minus prediction {p[0][0]:+.2f} +- {p[1][0]:.2f}" east, {p[0][1]:+.2f} +- {p[1][1]:.2f}" north')
                ctl.append((z["ring"] / z["core"], z["ering"] / z["core"], z["n"]))
                cs += [(f, 1 / z["e"][i, 1] ** 2 * z["core"] ** 2, z["core"]) for i, f in enumerate(F) if z["k"][i]]
    if ctl:
        for least in (8, 5):
            r, s, _ = np.array([c for c in ctl if c[2] >= least]).T
            print(f"{len(r)} ordinary asteroids with {least} or more images: mean {(r / s**2).sum() / (1 / s**2).sum():+.2f} +- {(1 / s**2).sum() ** -0.5:.2f}, largest {r.max():+.2f} +- {s[r.argmax()]:.2f}")
        print()
        for name in ("377210", "8037", "3908"):
            shape(name, S["control", name], summary(S["control", name]), n=50)
    w = 1 / b["e"][:, 1] ** 2 * b["k"]
    A = stack(body, w) / b["core"]
    P = np.sum([f["star"] * x for f, x in zip(body, w) if f["star"] is not None], 0) / sum(x for f, x in zip(body, w) if f["star"] is not None)
    Q = stack(absent, 1 / a["e"][:, 1] ** 2 * a["k"]) / b["core"]
    panels = [(A, "2010 HY22", f"{b['n']} images"), (P, "stars in the same images", "smeared by the same motion")]
    if cs:
        V = np.array([(lambda v: (v - np.nanmedian(v[SKY])) / c)(cut(f) * f["scale"]) for f, _, c in cs])
        ww = np.array([x for _, x, _ in cs])[:, None, None]
        panels.append((np.nansum(V * ww, 0) / (np.isfinite(V) * ww).sum(0), "ordinary asteroids", f"{len(ctl)} bodies, {len(cs)} images"))
    panels.append((Q, "same sky, body gone", f"{a['n']} images"))
    figure(panels, X)


def figure(panels, X):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, mute = "#1a1a19", "#5f5e5a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": ink, "axes.labelcolor": mute, "xtick.color": mute, "ytick.color": mute})
    n = len(panels)
    f, ax = plt.subplots(1, n, figsize=(7.4, 7.4 / n + 0.75), sharey=True)
    for x, (im, t, sub) in zip(ax, panels):
        x.imshow(gaussian_filter(np.nan_to_num(im), 1.0), origin="lower", extent=[-14.25, 14.25] * 2, cmap="Greys", vmin=-0.004, vmax=0.05, interpolation="bilinear")
        x.set_xlim(12, -12); x.set_ylim(-12, 12)
        x.add_patch(plt.Circle((0, 0), 8, fill=False, lw=0.8, ls=(0, (4, 3)), color="#2a78d6"))
        x.set_title(f"{t}\n", loc="left", fontsize=8.5, color=ink)
        x.text(0, 1.02, sub, transform=x.transAxes, fontsize=7.5, color=mute, va="bottom")
        x.set_xticks([10, 0, -10]); x.set_yticks([-10, 0, 10]); x.tick_params(length=2)
        for s in x.spines.values():
            s.set_color("#c9c8c2")
    ax[0].set_ylabel("arcsec north")
    ax[0].set_xlabel("arcsec east")
    f.tight_layout(w_pad=0.6)
    f.savefig(HERE / "coma.png", dpi=220)
    f.savefig(HERE / "coma.pdf", metadata=dict(CreationDate=None, Creator=None, Producer=None))


if __name__ == "__main__":
    main()
