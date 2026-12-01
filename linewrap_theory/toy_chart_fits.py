# The toy chart's fits: the toy's centroids and raw activations at one layer, grouped by the predictive
# state (c, L, U) or by (c, w), each mapped onto its theory position by a count-weighted similarity
# Procrustes fit of the layer's top-6 PCs, with the fits' R². make_figure_data.py runs the first part of
# this file, up to where the old page's payload starts (loading, grouping and fitting), to build
# data_toy_chart.json.
#
# Run alone, the whole file builds an earlier version of the toy figure that the post does not use.
#
# Inputs (data/): cache_rawcent_<run>.npz (harvest_toy_centroids.py), cache_hazard_wc.npz (the theory
# chart of the (c, w) states, with the expected bounds of each state).
import base64
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [("c2133e83", "toy c2133e83 · d32"), ("715c318f", "toy 715c318f · d64"),
        ("4847f627", "toy 4847f627 · d8")]
GROUPS = ("cLU", "cW")
LNUM = 1           # L1post only
VIEWS = ("all", "warm")
MINC_ROW = 32      # keep band-rows with total key count >= this
MINC_BIN = 96      # pooled-bin display threshold (also the fit population)
MINN_FIT = 96      # == MINC_BIN so shown bins == fit bins
NFIT = 6           # model PCs entering the fits AND shipped (top-3 = raw view)
WARM_C = 10        # skip-warmup also drops c <= 10
RAW_CAP = 15000    # raw points shipped for display (fits use the full set)


def b64(a, dt):
    return base64.b64encode(np.ascontiguousarray(a.astype(dt)).tobytes()).decode()


def q16(a):
    a = np.asarray(a, np.float64)
    lo, hi = float(a.min()), float(a.max())
    sc = max(hi - lo, 1e-12) / 65535.0
    return {"lo": lo, "scale": sc, "b": b64(np.round((a - lo) / sc), np.uint16)}


def q8(a):
    a = np.asarray(a, np.float64)
    lo, hi = float(a.min()), float(a.max())
    sc = max(hi - lo, 1e-12) / 255.0
    return {"lo": lo, "scale": sc, "b": b64(np.round((a - lo) / sc), np.uint8)}


def procrustes(X, Y, w):
    """count-weighted similarity Procrustes (projection + reflection allowed)."""
    X = np.asarray(X, float); Y = np.asarray(Y, float); w = np.asarray(w, float)
    W = w.sum()
    mx = (w[:, None] * X).sum(0) / W; my = (w[:, None] * Y).sum(0) / W
    Xc, Yc = X - mx, Y - my
    Syy = float((w[:, None] * Yc**2).sum())
    C = (w[:, None] * Yc).T @ Xc
    U, sig, Vt = np.linalg.svd(C, full_matrices=False)
    R = U @ Vt
    Z = Xc @ R.T
    Szz = float((w[:, None] * Z**2).sum())
    s = float(sig.sum() / Szz)
    t = my - s * (R @ mx)
    return {"R": np.round(R, 6).flatten().tolist(), "s": round(s, 6),
            "t": np.round(t, 5).tolist(),
            "r2": round(float(sig.sum() ** 2 / (Szz * Syy)), 4)}


def linfit(X, Y, w):
    """count-weighted OLS [1, X] -> Y; returns B ((NFIT+1)x3) and weighted R²."""
    A = np.column_stack([np.ones(len(X)), X])
    sw = np.sqrt(np.asarray(w, float))[:, None]
    B, *_ = np.linalg.lstsq(A * sw, np.asarray(Y, float) * sw, rcond=None)
    pred = A @ B
    ybar = (w[:, None] * Y).sum(0) / w.sum()
    ssr = float((w[:, None] * (Y - pred) ** 2).sum())
    sst = float((w[:, None] * (Y - ybar) ** 2).sum())
    return {"B": np.round(B, 6).flatten().tolist(), "r2": round(1 - ssr / sst, 4)}


def r2only(fit):
    return {"rigid": fit["rigid"]["r2"], "lin": fit["lin"]["r2"]}


def align(z, g, dm):
    """Union the two halves' (key,band) rows; keep rows with total count>=MINC_ROW."""
    k0, k1 = z[f"h0_{g}_key"], z[f"h1_{g}_key"]
    allk = np.union1d(k0, k1)

    def locate(karr):
        idx = np.searchsorted(karr, allk)
        idxc = np.minimum(idx, len(karr) - 1)
        return idxc, karr[idxc] == allk
    i0, h0 = locate(k0)
    i1, h1 = locate(k1)
    cnt0 = np.where(h0, z[f"h0_{g}_cnt"][i0], 0).astype(np.int64)
    cnt1 = np.where(h1, z[f"h1_{g}_cnt"][i1], 0).astype(np.int64)
    A0 = np.zeros((len(allk), dm)); A1 = np.zeros((len(allk), dm))
    A0[h0] = z[f"h0_{g}_a{LNUM}"][i0[h0]].astype(np.float64)
    A1[h1] = z[f"h1_{g}_a{LNUM}"][i1[h1]].astype(np.float64)
    base = allk // 4
    band = (allk % 4).astype(np.int64)
    ub, inv = np.unique(base, return_inverse=True)
    tot = np.bincount(inv, weights=(cnt0 + cnt1).astype(np.float64))
    keep = tot[inv] >= MINC_ROW
    return dict(base=base[keep], band=band[keep], cnt0=cnt0[keep],
                cnt1=cnt1[keep], A0=A0[keep], A1=A1[keep])


def pool_view(t, mask, mu, V6):
    """Exact pooled bins over masked band-rows; means projected to NFIT PCs."""
    base = t["base"][mask]
    n0 = t["cnt0"][mask].astype(np.float64); n1 = t["cnt1"][mask].astype(np.float64)
    b0 = t["A0"][mask]; b1 = t["A1"][mask]
    ub, inv = np.unique(base, return_inverse=True)
    c0 = np.bincount(inv, weights=n0); c1 = np.bincount(inv, weights=n1)
    dm = b0.shape[1]
    s0 = np.stack([np.bincount(inv, weights=b0[:, d]) for d in range(dm)], 1)
    s1 = np.stack([np.bincount(inv, weights=b1[:, d]) for d in range(dm)], 1)
    ct = c0 + c1
    keep = (ct >= MINC_BIN) & (c0 > 0) & (c1 > 0)
    mean = (s0 + s1)[keep] / ct[keep, None]
    X6 = (mean - mu) @ V6
    m0 = (s0[keep] / c0[keep, None] - mu) @ V6
    m1 = (s1[keep] / c1[keep, None] - mu) @ V6
    w = ct[keep]
    # split-half noise share in the model's top-3 PC frame (as the blog page)
    X3 = X6[:, :3]
    mub = (w[:, None] * X3).sum(0) / w.sum()
    sst = float((w[:, None] * (X3 - mub) ** 2).sum())
    noise = float((w * ((m0[:, :3] - m1[:, :3]) ** 2).sum(1) / 4).sum()) / max(sst, 1e-30)
    return ub[keep], w, X6, noise, float(np.median(w))


# ---------------- chart target for the (c,w) bins ----------------
# cLU chart target = (c, L, U) straight from the key; cW chart target =
# occupancy-averaged (c, E[L], E[U]) theory bins (cache_hazard_wc.npz, skip 1).
WC = {k: v for k, v in np.load(os.path.join(HERE, "data", "cache_hazard_wc.npz")).items()}
WCPOS = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(WC["w"], WC["c"]))}
print(f"wc theory bins: {len(WC['w']):,}")


def wc_rows(base):
    """Per-(c,w)-key theory index into WC arrays; -1 = no theory match."""
    cc = base // 256; wa = base % 256
    return np.array([WCPOS.get((int(a), int(b)), -1) for a, b in zip(wa, cc)])


payload = {"runs": []}
for run, label in RUNS:
    z = np.load(os.path.join(HERE, "data", f"cache_rawcent_{run}.npz"))
    dm = int(z["d_model"][0])
    tabs = {g: align(z, g, dm) for g in GROUPS}

    # per-layer PCA basis: count-weighted over kept cLU band-rows (top NFIT)
    t = tabs["cLU"]
    cnt = (t["cnt0"] + t["cnt1"]).astype(np.float64)
    Xp = (t["A0"] + t["A1"]) / cnt[:, None]
    mu = (cnt[:, None] * Xp).sum(0) / cnt.sum()
    C = (cnt[:, None] * (Xp - mu)).T @ (Xp - mu) / cnt.sum()
    _, vecs = np.linalg.eigh(C)
    V6 = vecs[:, ::-1][:, :NFIT]

    # raw activations projected once (grouping-independent), for fits + display
    Xr6_all = (z[f"raw_a{LNUM}"].astype(np.float64) - mu) @ V6
    rc = z["raw_c"].astype(np.int64); rw = z["raw_w"].astype(np.int64)
    rL = z["raw_L"].astype(np.int64); rU = z["raw_U"].astype(np.int64)
    rn = z["raw_n"].astype(np.int64)

    r = {"name": run, "label": label, "npc": NFIT, "groups": {}}
    for g in GROUPS:
        t = tabs[g]
        cc_row = t["base"] // 1_000_000 if g == "cLU" else t["base"] // 256
        masks = {"all": np.ones(len(t["base"]), bool),
                 "warm": (t["band"] == 3) & (cc_row > WARM_C)}
        # raw keys + (cW only) chart-target rows, constant per view
        if g == "cLU":
            kr = (rc * 1000 + rL) * 1000 + rU
            chart_raw = np.column_stack([rc, rL, rU]).astype(float)
            trr = None
        else:
            kr = rc * 256 + rw
            chart_raw = None
            trr = wc_rows(kr)
        gv = {}
        for v, m in masks.items():
            ub, w, X6, noise, med = pool_view(t, m, mu, V6)
            if g == "cLU":
                c = (ub // 1_000_000).astype(np.uint8)
                L = ((ub // 1000) % 1000).astype(np.uint8)
                U = (ub % 1000).astype(np.uint8)
                Ych = np.column_stack([c, L, U]).astype(float)
                labs = {"c": b64(c, np.uint8), "L": b64(L, np.uint8),
                        "U": b64(U, np.uint8)}
                tch_pl = {}                       # chart target IS (c,L,U)
            else:
                trow = wc_rows(ub)
                good = trow >= 0
                ub, w, X6, trow = ub[good], w[good], X6[good], trow[good]
                c = (ub // 256).astype(np.uint8)
                wv = (ub % 256).astype(np.uint8)
                Ych = WC["chart"][trow]
                labs = {"c": b64(c, np.uint8), "w": b64(wv, np.uint8)}
                tch_pl = {"tch": [q16(Ych[:, k]) for k in range(3)]}
            # centroid fit onto the chart (weighted); baked from FULL-precision X6
            fits = {"rigid": procrustes(X6, Ych, w), "lin": linfit(X6, Ych, w)}
            # raw-fit R² (full raw set restricted to shipped keys in this view)
            pos = np.searchsorted(ub, kr)
            posc = np.minimum(pos, len(ub) - 1)
            okkey = ub[posc] == kr
            if g == "cW":
                okkey = okkey & (trr >= 0)
            vraw = np.ones(len(kr), bool) if v == "all" else ((rn >= 3) & (rc > WARM_C))
            rm = okkey & vraw
            Xr = Xr6_all[rm]
            Yr_ch = chart_raw[rm] if g == "cLU" else WC["chart"][trr[rm]]
            ones = np.ones(int(rm.sum()))
            rawfit = r2only({"rigid": procrustes(Xr, Yr_ch, ones),
                             "lin": linfit(Xr, Yr_ch, ones)})
            gv[v] = {"N": len(ub), **labs, "cnt": q16(w),
                     "X6": [q8(X6[:, j]) for j in range(NFIT)], **tch_pl,
                     "fits": fits, "rawfit": rawfit,
                     "noise": noise, "med": med, "nraw": int(rm.sum())}
            print(f"[{run}] {g}/{v}: {len(ub):,} bins, med {med:.0f}, "
                  f"noise {noise*100:.3f}% · chart "
                  f"{fits['rigid']['r2']:.3f}/{fits['lin']['r2']:.3f}"
                  f" · rawfit {rawfit['lin']:.3f}")
        r["groups"][g] = gv

    # thinned raw points for display (deterministic stride; warm computed client-side)
    N = len(rc)
    stride = max(1, int(np.ceil(N / RAW_CAP)))
    sel = np.arange(0, N, stride)
    r["raw"] = {"N": len(sel),
                "c": b64(rc[sel], np.uint8), "w": b64(rw[sel], np.uint8),
                "L": b64(rL[sel], np.uint8), "U": b64(rU[sel], np.uint8),
                "n": b64(np.minimum(rn[sel], 255), np.uint8),
                "X6": [q8(Xr6_all[sel, j]) for j in range(NFIT)]}
    payload["runs"].append(r)

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>line-wrap belief geometry vs register chart — L1post</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
 :root{--ink:#1a1a1a;--muted:#6b6b6b;--faint:#9a9a9a;--rule:#e5e3df;--tint:#faf8f4;
   --ui:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;}
 html,body{margin:0;padding:0;background:#fff;}
 body{font-family:var(--ui);color:var(--ink);padding:12px 16px 8px;}
 h1{font-size:15px;font-weight:650;margin:0 0 2px;letter-spacing:-0.01em;}
 h1 .cfg{font-size:11px;font-weight:500;color:var(--muted);margin-left:8px;}
 .sub{color:var(--muted);font-size:11.5px;line-height:1.5;margin:2px 0 9px;max-width:1040px;}
 .sub b{color:var(--ink);font-weight:600;}
 .toolbar{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:flex-end;
   border:1px solid var(--rule);border-radius:8px;background:var(--tint);
   padding:7px 11px 8px;margin:0 0 9px;}
 .group{display:flex;flex-direction:column;gap:3px;}
 .group>label{font-size:9.5px;text-transform:uppercase;letter-spacing:.06em;
   color:var(--muted);font-weight:600;}
 .inline{display:flex;align-items:center;gap:7px;}
 input[type=checkbox],input[type=radio]{accent-color:var(--ink);margin:0;}
 select{font-family:var(--ui);font-size:12px;color:var(--ink);
   border:1px solid var(--rule);border-radius:6px;background:#fff;padding:2px 5px;}
 .count{margin-left:auto;align-self:center;font-size:11.5px;color:var(--muted);
   font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right;line-height:1.5;}
 .count b{color:var(--ink);font-weight:600;}
 .panels{display:flex;flex-wrap:wrap;gap:8px;}
 .panel{flex:1 1 380px;min-width:320px;}
 .ptitle{font-size:11px;font-weight:600;color:var(--muted);margin:0 0 1px 2px;}
 .ptitle b{color:var(--ink);}
 .pane{width:100%;height:500px;}
 .foot{color:var(--faint);font-size:10.5px;margin-top:6px;line-height:1.5;max-width:1040px;}
 /* blog editions (2026-09-15, Kyle): descriptive text and instructions are
    hidden — the post's prose and caption carry them. Delete to restore. */
 h1,.sub,.foot{display:none;}
 /* figure mode (?fig=1, 2026-09-22): print styling for static captures */
 body.fig{padding:14px 18px 10px;font-family:"STIXGeneral","STIX Two Text","Times New Roman",Times,serif;}
 body.fig .toolbar,body.fig .count{display:none;}
 body.fig .panels{gap:26px;}
 body.fig .panel{min-width:440px;}
 body.fig .pane{height:620px;}
 /* paper type scale (Kyle 2026-09-23): a 2x capture placed at 6.5 in makes 1 CSS px ≈ 0.31 pt,
    so 30 px heads print at ~9 pt and 21 px ticks at ~6.5 pt */
 body.fig .ptitle{font-size:30px;color:var(--ink);font-weight:500;margin:0 0 8px 6px;line-height:1.3;}
 body.fig .ptitle b{font-weight:750;}
 body.fig .ptitle .lt{font-weight:800;margin-right:12px;}
 /* figure mode shows three panels: chart, raw activations, centroids */
 .fig-only{display:none;}
 body.fig .fig-only{display:block;}
 body.fig .panels{gap:18px;flex-wrap:wrap;}
 body.fig .panel{flex:1 1 44%;min-width:300px;}
 body.fig .pane{height:560px;}
 /* ?row=1 / ?row=2: one row of the 2x2 at a time (the two captures are stacked by stack_figs.py) */
 body.fig.row1 #p-model2,body.fig.row1 #p-model3,body.fig.row2 #p-gt,body.fig.row2 #p-model{display:none;}
 body.fig.row1 .pane,body.fig.row2 .pane{height:620px;}
</style>
</head>
<body>
<h1>belief geometry vs register chart<span class="cfg">L1post · 3 line-wrap toys · rigid / linear alignment</span></h1>
<div class="sub">
<b>Left:</b> the ground-truth <b>register chart</b> — (c, L, U) for the belief
cells, (c, E[L], E[U]) for the (c,w) bins. <b>Right:</b> the model's belief
centroids (and thinned raw activations) <b>aligned onto that chart</b> by a
count-weighted map fit on its top-6 PCs — rigid Procrustes, full linear, or the
model's own raw PCs. <b>shadow</b> ghosts the chart behind the mapped points.
<b>color:</b> progress &times; width, or the register uncertainty U &minus; L.
</div>
<div class="toolbar">
  <div class="group"><label>run</label><div class="inline"><select id="runsel"></select></div></div>
  <div class="group"><label>centroid binning</label><div class="inline"><select id="gsel">
    <option value="cLU" selected>(c, L, U) belief cells</option>
    <option value="cW">(c, true width)</option></select></div></div>
  <div class="group"><label>axes</label><div class="inline"><select id="axsel" title="chart coordinates: (c, L, U) as stored, or the gap coordinates (c, L − c, U − L) — the same affine change applied to the chart and to the mapped points, so the wedge loses its slant; the fit and its R² are unchanged">
    <option value="clu" selected>(c, L, U)</option>
    <option value="gaps">gaps (c, L − c, U − L)</option>
    <option value="rooms">rooms (c, L − c, U − c)</option></select></div></div>
  <div class="group"><label>show</label><div class="inline"><select id="showsel">
    <option value="raw" selected>raw activations</option>
    <option value="cent">centroids</option></select></div></div>
  <div class="group"><label>view</label><div class="inline">
    <label class="inline" style="font-size:12px"><input type="checkbox" id="warmck"> skip warmup</label></div></div>
  <div class="group"><label>map</label>
    <div class="inline">
      <label class="inline" style="font-size:12px"><input type="radio" name="mode" value="rigid" checked> rigid</label>
      <label class="inline" style="font-size:12px"><input type="radio" name="mode" value="lin"> linear</label>
      <label class="inline" style="font-size:12px"><input type="radio" name="mode" value="raw"> raw PCs</label>
      <label class="inline" style="font-size:12px;margin-left:4px"><input id="ghostck" type="checkbox" checked> shadow</label>
    </div></div>
  <div class="group"><label>color</label><div class="inline"><select id="colorsel" title="progress × width: hue = c / w, lightness = width; U − L: the register uncertainty of each point (cells: U − L of the belief cell, or E[U] − E[L] of the (c,w) bin; raw points: their own U − L)">
    <option value="eric" selected>progress × width (eric)</option>
    <option value="ul">U − L (register uncertainty)</option></select></div></div>
  <div class="count" id="readout"></div>
</div>
<div class="panels">
  <div class="panel" id="p-gt"><div class="ptitle" id="gttitle"></div><div id="gt" class="pane"></div></div>
  <div class="panel" id="p-model"><div class="ptitle" id="mdtitle"></div><div id="model" class="pane"></div></div>
  <div class="panel fig-only" id="p-model2"><div class="ptitle" id="mdtitle2"></div><div id="model2" class="pane"></div></div>
  <div class="panel fig-only" id="p-model3"><div class="ptitle" id="mdtitle3"></div><div id="model3" class="pane"></div></div>
</div>
<div class="foot">
Centroids: exact count-weighted means over 65,536 fresh docs per run, two
independent seed-halves; the noise line is the split-half share of visible
centroid variance in the model's PCA frame. Fits are baked per run &times;
grouping &times; <b>view</b> from the exact (unquantized) sums — centroid fits
count-weighted over pooled bins (count ≥ 96); <b>raw-fit</b> R² regresses the
full ~100k activations (weight 1) onto each point's own chart position, so the
centroid−raw gap is the within-state activation noise. Model PCs are shipped q8
(dot positions carry invisible jitter; the R² numbers are exact). The (c,w)
chart bins are skip-first-line occupancy averages (E[L], E[U]), so read the
(c,w) fit under <b>skip warmup</b>. Same pipeline as linewrap_rawcent_align.html
(validated to 1e-13), which carries all layers, pools, filters and the hazard
target.
</div>
<script id="ca-payload" type="application/json">__PAYLOAD__</script>
<script>
/*==CA-MATH-BEGIN==*/
// apply a baked map to component r of point i (X = array of NFIT per-dim arrays)
function applyRigid(al,X,i,r){
  let v=0;for(let j=0;j<6;j++)v+=al.R[r*6+j]*X[j][i];
  return al.s*v+al.t[r];
}
function applyLin(al,X,i,r){
  let v=al.B[r];for(let j=0;j<6;j++)v+=al.B[(j+1)*3+r]*X[j][i];
  return v;
}
/*==CA-MATH-END==*/

const P=JSON.parse(document.getElementById("ca-payload").textContent);
function b64bytes(s){const bin=atob(s),u=new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u;}
function unpack16(p){const b=b64bytes(p.b),q=new Uint16Array(b.buffer),
  o=new Float64Array(q.length);
  for(let i=0;i<q.length;i++)o[i]=p.lo+p.scale*q[i];return o;}
function unpack8(p){const q=b64bytes(p.b),o=new Float64Array(q.length);
  for(let i=0;i<q.length;i++)o[i]=p.lo+p.scale*q[i];return o;}

const Q=new URLSearchParams(location.search);
// figure mode: ?fig=1 strips the controls and restyles for a static capture; ?cam= fixes the camera
const FIG=Q.get("fig")==="1";
const CAM=(()=>{try{return Q.get("cam")?JSON.parse(Q.get("cam")):null;}catch(e){return null;}})();
const FIGFONT='"STIXGeneral","STIX Two Text","Times New Roman",Times,serif';   // the paper's serif (Kyle 2026-09-23)
// ?row=1 | ?row=2: one row of figure mode's 2x2 at a time (two captures, stacked for the paper)
const ROW=FIG?(Q.get("row")||""):"";
if(ROW)document.body.classList.add("row"+ROW);
if(FIG)document.body.classList.add("fig");
// axes (toolbar select, or ?axes=gaps): "gaps" draws the chart and the mapped
// points in (c, L − c, U − L) — the same affine change of coordinates on both
// sides, which removes the wedge's slant (U ≥ L ≥ c); the fit and its R² are
// still computed in (c, L, U)
// defaults (Kyle 2026-09-17): the d8 toy, rigid map, skip warmup, raw activations, eric colors
const DEFAULT_RUN=P.runs.some(r=>r.name==="4847f627")?"4847f627":P.runs[0].name;
const F={run:P.runs.some(r=>r.name===Q.get("run"))?Q.get("run"):DEFAULT_RUN, g:Q.get("g")||"cLU",
         v:Q.get("v")||"warm", show:Q.get("show")||"raw",
         mode:Q.get("mode")||"rigid", ghost:Q.get("ghost")!=="0",
         color:Q.get("color")==="ul"?"ul":"eric",
         axes:["gaps","rooms"].includes(Q.get("axes"))?Q.get("axes"):"clu"};
function getRun(){return P.runs.find(r=>r.name===F.run)||P.runs[0];}
function prep(r){
  if(r._p)return r;
  r._p={g:{},raw:null};
  for(const g of Object.keys(r.groups)){
    r._p.g[g]={};
    for(const v of Object.keys(r.groups[g])){
      const gd=r.groups[g][v];
      const o={N:gd.N,c:b64bytes(gd.c),cnt:unpack16(gd.cnt),
               X6:gd.X6.map(unpack8),
               fits:gd.fits,rawfit:gd.rawfit,noise:gd.noise,med:gd.med,nraw:gd.nraw};
      if(g==="cLU"){o.L=b64bytes(gd.L);o.U=b64bytes(gd.U);}
      else{o.w=b64bytes(gd.w);o.tch=gd.tch.map(unpack16);}
      r._p.g[g][v]=o;
    }
  }
  const rw=r.raw;
  r._p.raw=rw.N?{N:rw.N,c:b64bytes(rw.c),w:b64bytes(rw.w),L:b64bytes(rw.L),
            U:b64bytes(rw.U),n:b64bytes(rw.n),X6:rw.X6.map(unpack8)}:{N:0};
  return r;
}
let syncing=false;
function linkCam(a,b){
  const el=document.getElementById(a);
  el.on("plotly_relayout",e=>{
    if(syncing||!e["scene.camera"])return;
    window.__cam=e["scene.camera"];
    if(F.mode==="raw")return;                 // raw-PCs mode = own frame: independent cameras
    syncing=true;
    Plotly.relayout(b,{"scene.camera":e["scene.camera"]}).then(()=>{syncing=false;});
  });
}
function syncCams(){const cam=window.__cam||defaultEye();syncing=true;
  Promise.all([Plotly.relayout("gt",{"scene.camera":cam}),
    Plotly.relayout("model",{"scene.camera":cam})]).then(()=>{syncing=false;});}
let linked=false;
function ericOf(c,wv){return ericColor(Math.min(c/Math.max(wv,1e-9),1),wv,20,150);}
function scene(ax,mode,noTicks){
  // figure mode: bold axis titles, few ticks; panels that share (a)'s axes drop their tick labels
  const A=t=>FIG?{title:{text:t?"<b>"+t+"</b>":"",font:{size:26,color:"#1a1a1a"}},tickfont:{size:17,color:"#444"},showbackground:false,
                  gridcolor:"#e3e3e3",zerolinecolor:"#c8c8c8",linecolor:"#8a8a8a",nticks:3,showspikes:false,
                  showticklabels:!noTicks,ticks:noTicks?"":"outside"}
                :{title:t,tickfont:{size:9}};
  // gap coordinates span very different ranges (U − L is a few characters), so
  // they get an equal-axis cube and a camera of their own
  if(F.axes!=="clu"&&mode==="data")mode="cube";
  return {xaxis:A(ax[0]),yaxis:A(ax[1]),zaxis:A(ax[2]),
          aspectmode:mode,camera:CAM||window.__cam||defaultEye()};
}
// opening camera for the current axes; the user's own camera (window.__cam) wins once they have turned the scene
function defaultEye(){return F.axes!=="clu"?{eye:{x:1.55,y:-1.85,z:1.15}}:(FIG?{eye:{x:2.0,y:-1.75,z:0.95}}:{eye:{x:1.7,y:-1.5,z:0.8}});}
// (c, L, U) -> gaps (c, L − c, U − L) or rooms (c, L − c, U − c): the same affine change of
// coordinates applied to the chart and to the mapped points (the fits are untouched)
function toAxes(X,Y,Z){const n=X.length,y=new Array(n),z=new Array(n),rooms=F.axes==="rooms";
  for(let i=0;i<n;i++){y[i]=Y[i]-X[i];z[i]=rooms?Z[i]-X[i]:Z[i]-Y[i];}return [X,y,z];}
function syncCaps(r){            // grey out what a run's export cannot support
  const $=id=>document.getElementById(id);
  const cap=r.caps||{cLU:true,all:true,raw:true};
  $("gsel").querySelector('option[value="cLU"]').disabled=!cap.cLU;
  if(!cap.cLU&&F.g==="cLU")F.g="cW";
  const wk=$("warmck"); wk.disabled=!cap.all; if(!cap.all)F.v="warm";
  $("showsel").querySelector('option[value="raw"]').disabled=!cap.raw;
  if(!cap.raw&&F.show==="raw")F.show="cent";
  $("gsel").value=F.g; wk.checked=(F.v==="warm"); $("showsel").value=F.show;
}
function draw(){
  const r=prep(getRun());
  syncCaps(r);
  const o=r._p.g[F.g][F.v],rw=r._p.raw,D=r.npc;
  const nb=o.N;
  // per-centroid labels + eric colors + U−L values + chart-target coords
  const bc=new Array(nb),bw=new Array(nb),bcol=new Array(nb),bval=new Array(nb),
        tx=new Array(nb),ty=new Array(nb),tz=new Array(nb);
  for(let i=0;i<nb;i++){
    let wv;
    if(F.g==="cLU"){bc[i]=o.c[i];wv=(o.L[i]+o.U[i])/2;tx[i]=o.c[i];ty[i]=o.L[i];tz[i]=o.U[i];bval[i]=o.U[i]-o.L[i];}
    else{bc[i]=o.c[i];wv=o.w[i];tx[i]=o.tch[0][i];ty[i]=o.tch[1][i];tz[i]=o.tch[2][i];bval[i]=o.tch[2][i]-o.tch[1][i];}
    bw[i]=wv;bcol[i]=ericOf(o.c[i],wv);
  }
  // active map
  const A=o.fits;
  const al=F.mode==="lin"?A.lin:A.rigid;
  const mapped=F.mode!=="raw";
  const app=F.mode==="lin"?applyLin:applyRigid;
  const mapc=a=>{const out=new Array(nb);
    for(let i=0;i<nb;i++)out[i]=mapped?app(al,o.X6,i,a):o.X6[a][i];return out;};
  const bX=mapc(0),bY=mapc(1),bZ=mapc(2);
  // raw indices for this view
  const ridx=[];
  if(FIG||F.show!=="cent")for(let i=0;i<rw.N;i++){
    if(F.v==="warm"&&!(rw.n[i]>=3&&rw.c[i]>10))continue;ridx.push(i);}
  const mapr=a=>ridx.map(i=>mapped?app(al,rw.X6,i,a):rw.X6[a][i]);
  const rX=mapr(0),rY=mapr(1),rZ=mapr(2);
  const rcol=ridx.map(i=>ericOf(rw.c[i],(rw.L[i]+rw.U[i])/2));
  const rval=ridx.map(i=>rw.U[i]-rw.L[i]);
  // U−L coloring: Viridis over ONE range across everything drawn (both panels)
  const ul=F.color==="ul";
  let ulLo=Infinity,ulHi=-Infinity;
  if(ul){for(const v of bval){if(v<ulLo)ulLo=v;if(v>ulHi)ulHi=v;}
    if(F.show!=="cent")for(const v of rval){if(v<ulLo)ulLo=v;if(v>ulHi)ulHi=v;}
    if(!(ulHi>ulLo)){ulLo=Number.isFinite(ulLo)?ulLo:0;ulHi=ulLo+1;}}
  const ulTitle=F.g==="cLU"?"U − L":"E[U] − E[L]";
  function mk(vals,cols,size,op,bar){
    if(FIG)size*=1.9;
    if(!ul)return {size,color:cols,opacity:op};
    const m={size,color:vals,colorscale:"Viridis",cmin:ulLo,cmax:ulHi,opacity:op};
    if(bar)m.colorbar=FIG?{title:{text:"<b>"+ulTitle+"</b>",font:{size:24}},thickness:22,len:0.55,x:1.0,tickfont:{size:21},outlinewidth:0}
                         :{title:{text:ulTitle,font:{size:10}},thickness:11,len:0.55,x:1.0,tickfont:{size:9}};
    return m;
  }

  const gaps=F.axes!=="clu", rooms=F.axes==="rooms";
  const tax=rooms?(F.g==="cLU"?["c","L − c","U − c"]:["c","E[L] − c","E[U] − c"])
           :gaps?(F.g==="cLU"?["c","L − c","U − L"]:["c","E[L] − c","E[U] − E[L]"])
                :(F.g==="cLU"?["c","L","U"]:["c","E[L]","E[U]"]);
  const rax=["PC 1","PC 2","PC 3"];
  // the gap coordinates: chart always; model points only when they live in chart space
  let cx=tx,cy=ty,cz=tz, mbX=bX,mbY=bY,mbZ=bZ, mrX=rX,mrY=rY,mrZ=rZ;
  if(gaps){[cx,cy,cz]=toAxes(tx,ty,tz);
    if(mapped){[mbX,mbY,mbZ]=toAxes(bX,bY,bZ);[mrX,mrY,mrZ]=toAxes(rX,rY,rZ);}}
  // figure mode labels the shared (c, L, U) axes once, on panel (a)
  const maxTitles=FIG&&mapped?["","",""]:(mapped?tax:rax);

  // ---- LEFT: ground truth (register chart, centroids only) ----
  const gt=[{type:"scatter3d",mode:"markers",x:cx,y:cy,z:cz,
    marker:mk(bval,bcol,3.2,0.92,false),
    customdata:tx.map((_,i)=>F.g==="cLU"?[bc[i],o.L[i],o.U[i]]:[bc[i],o.w[i]]),
    hovertemplate:(F.g==="cLU"?"c %{customdata[0]} L %{customdata[1]} U %{customdata[2]}"
      :"c %{customdata[0]} w %{customdata[1]}")+"<extra>chart</extra>",
    showlegend:false}];
  if(ROW!=="2")Plotly.react("gt",gt,{margin:{l:0,r:0,t:2,b:0},paper_bgcolor:"#fff",...(FIG?{font:{family:FIGFONT}}:{}),
    scene:scene(tax,"data"),uirevision:"keep:"+F.axes},
    {displaylogo:false,responsive:true,displayModeBar:!FIG});

  // ---- RIGHT: model mapped onto chart ----
  const ghostTrace={type:"scatter3d",mode:"markers",x:cx,y:cy,z:cz,
      marker:{size:1.5,opacity:0.16,color:"#b9b5ae"},
      hoverinfo:"skip",showlegend:false};
  const rawTrace={type:"scatter3d",mode:"markers",x:mrX,y:mrY,z:mrZ,
      marker:mk(rval,rcol,2.0,0.6,FIG||F.show==="raw"),
      customdata:ridx.map(i=>[rw.c[i],rw.w[i],rw.L[i],rw.U[i],rw.n[i]+1]),
      hovertemplate:"raw · c %{customdata[0]} w %{customdata[1]} "+
        "L %{customdata[2]} U %{customdata[3]} line %{customdata[4]}<extra></extra>",
      showlegend:false};
  const centTrace={type:"scatter3d",mode:"markers",x:mbX,y:mbY,z:mbZ,
      marker:mk(bval,bcol,3.4,0.92,true),
      customdata:tx.map((_,i)=>F.g==="cLU"?[bc[i],o.L[i],o.U[i],Math.round(o.cnt[i])]
        :[bc[i],o.w[i],"","",Math.round(o.cnt[i])]),
      hovertemplate:(F.g==="cLU"?"c %{customdata[0]} L %{customdata[1]} U %{customdata[2]}"
        :"c %{customdata[0]} w %{customdata[1]}")+" · N %{customdata[3]}<extra></extra>",
      showlegend:false};
  const layoutM={margin:{l:0,r:0,t:2,b:0},paper_bgcolor:"#fff",...(FIG?{font:{family:FIGFONT}}:{}),
    scene:scene(maxTitles,mapped?"data":"cube",FIG&&mapped),uirevision:"keep:"+F.axes};
  const cfgM={displaylogo:false,responsive:true,displayModeBar:!FIG};
  // figure mode's fourth panel: the OTHER grouping's centroids under that grouping's own baked fit
  function centTraceFor(g){
    const o2=r._p.g[g]&&r._p.g[g][F.v]; if(!o2)return null;
    const n2=o2.N,col=new Array(n2),val=new Array(n2);
    for(let i=0;i<n2;i++){
      if(g==="cLU"){col[i]=ericOf(o2.c[i],(o2.L[i]+o2.U[i])/2);val[i]=o2.U[i]-o2.L[i];}
      else{col[i]=ericOf(o2.c[i],o2.w[i]);val[i]=o2.tch[2][i]-o2.tch[1][i];}
    }
    const A2=o2.fits,al2=F.mode==="lin"?A2.lin:A2.rigid;
    const mp=a=>{const out=new Array(n2);for(let i=0;i<n2;i++)out[i]=mapped?app(al2,o2.X6,i,a):o2.X6[a][i];return out;};
    let X=mp(0),Y=mp(1),Z=mp(2);
    if(gaps&&mapped)[X,Y,Z]=toAxes(X,Y,Z);
    return {trace:{type:"scatter3d",mode:"markers",x:X,y:Y,z:Z,marker:mk(val,col,3.4,0.92,true),hoverinfo:"skip",showlegend:false},
            r2:mapped?(F.mode==="lin"?A2.lin.r2:A2.rigid.r2):null};
  }
  let other=null;
  if(FIG){                                   // 2x2: (a) chart, (b) raw activations; (c) this grouping's centroids, (d) the other's
    const ghosts=F.ghost&&mapped?[ghostTrace]:[];
    if(ROW!=="2")Plotly.react("model",ghosts.concat([rawTrace]),layoutM,cfgM);
    if(ROW!=="1"){
      other=centTraceFor(F.g==="cLU"?"cW":"cLU");
      // the left panel of the second row carries the shared axes' titles and ticks, like (a)
      const layoutC=Object.assign({},layoutM,{scene:scene(tax,mapped?"data":"cube",false)});
      Plotly.react("model2",ghosts.concat([centTrace]),layoutC,cfgM);
      if(other)Plotly.react("model3",ghosts.concat([other.trace]),layoutM,cfgM);
    }
  }else{
    const md=[];
    if(F.ghost&&mapped)md.push(ghostTrace);
    if(F.show!=="cent")md.push(rawTrace);
    if(F.show!=="raw")md.push(centTrace);
    Plotly.react("model",md,layoutM,cfgM);
  }

  if(!linked&&!FIG){linkCam("gt","model");linkCam("model","gt");linked=true;}

  const rf=o.rawfit;
  const f3=x=>x==null?"n/a":x.toFixed(3);
  const cR=A.rigid.r2,cL=A.lin.r2,rR=rf?rf.rigid:null,rL=rf?rf.lin:null;

  // titles + readout (figure mode: lettered captions naming the run, the map and its R²)
  const runLabel=getRun().label, mapName=F.mode==="lin"?"linear":"rigid";
  const r2Of=x=>x==null?"":` · R² <b>${x.toFixed(3)}</b>`;
  // figure mode (Kyle 2026-09-23): short bold heads; the run, layer, view and the kind of fit go in the caption
  const figAxes=rooms?"(c, L − c, U − c)":gaps?"(c, L − c, U − L)":"(c, L, U)";
  document.getElementById("gttitle").innerHTML=FIG
    ?`<span class="lt">(a)</span><b>Register chart</b> ${figAxes}`
    :`ground truth · <b>register chart</b>${rooms?" · room coordinates":gaps?" · gap coordinates":""}`;
  document.getElementById("mdtitle").innerHTML=FIG
    ?(mapped?`<span class="lt">(b)</span><b>Raw activations</b>${r2Of(F.mode==="lin"?rL:rR)}`
            :`<span class="lt">(b)</span><b>Raw activations</b> · own PCs`)
    :(mapped?`model → chart · <b>${F.mode==="lin"?"linear":"rigid"}</b> map`:`model · <b>own top-3 PCs</b>`);
  if(FIG){
    const lab=g=>g==="cLU"?`<b>(c, L, U) centroids</b>`:`<b>(c, w) centroids</b>`;   // named by their registers (Kyle 2026-09-23)
    document.getElementById("mdtitle2").innerHTML=
      `<span class="lt">(c)</span>${lab(F.g)}${mapped?r2Of(F.mode==="lin"?cL:cR):" · own PCs"}`;
    document.getElementById("mdtitle3").innerHTML=
      `<span class="lt">(d)</span>${lab(F.g==="cLU"?"cW":"cLU")}${other&&other.r2!=null?r2Of(other.r2):(other?" · own PCs":"")}`;
  }
  const rline=F.show==="cent"?"":` · raw <b>${ridx.length.toLocaleString()}</b>`;
  let fitline;
  if(F.mode==="raw"){
    fitline=`raw PCs · unaligned — linear→chart R²: centroids ${cL.toFixed(3)} · raw ${f3(rL)}`;
  }else{
    const cA=F.mode==="lin"?cL:cR,rA=F.mode==="lin"?rL:rR;
    const cO=F.mode==="lin"?cR:cL,rO=F.mode==="lin"?rR:rL;
    const on=F.mode==="lin"?"rigid":"linear";
    fitline=`<b>${F.mode==="lin"?"linear":"rigid"}</b> fit → chart · centroids R² <b>${cA.toFixed(3)}</b>`+
            ` · raw R² <b>${f3(rA)}</b> · <span style="color:#9a9a9a">${on}: cent ${cO.toFixed(3)}, raw ${f3(rO)}</span>`;
  }
  const note=(r.caps&&!r.caps.raw)?` · <span style="color:#9a9a9a">centroids-only export · chart = resolved (c,w,w)</span>`:"";
  document.getElementById("readout").innerHTML=
    `<b>${nb.toLocaleString()}</b> centroids · median <b>${Math.round(o.med).toLocaleString()}</b>`+
    (o.noise==null?"":` · noise <b>${(100*o.noise).toFixed(2)}%</b>`)+rline+note+`<br>`+fitline;
  const q=new URLSearchParams();
  q.set("run",F.run);q.set("g",F.g);q.set("v",F.v);q.set("show",F.show);
  q.set("mode",F.mode);if(!F.ghost)q.set("ghost","0");if(F.color!=="eric")q.set("color",F.color);
  if(F.axes!=="clu")q.set("axes",F.axes);
  try{history.replaceState(null,"","?"+q.toString());}catch(e){}   // sandboxed embeds may refuse
}
function init(){
  const $=id=>document.getElementById(id);
  const rs=$("runsel");
  for(const r of P.runs){const op=document.createElement("option");
    op.value=r.name;op.textContent=r.label;rs.appendChild(op);}
  rs.value=F.run;$("gsel").value=F.g;$("showsel").value=F.show;
  $("warmck").checked=(F.v==="warm");
  {const el=document.querySelector(`input[name="mode"][value="${F.mode}"]`);
   if(el)el.checked=true;}
  $("ghostck").checked=F.ghost; $("colorsel").value=F.color; $("axsel").value=F.axes;
  $("colorsel").onchange=e=>{F.color=e.target.value;draw();};
  // new coordinates: drop the user's camera so each axes choice opens on its own view
  $("axsel").onchange=e=>{F.axes=e.target.value;window.__cam=null;draw();};
  rs.onchange=()=>{F.run=rs.value;draw();};
  $("gsel").onchange=e=>{F.g=e.target.value;draw();};
  $("warmck").onchange=e=>{F.v=e.target.checked?"warm":"all";draw();};
  $("showsel").onchange=e=>{F.show=e.target.value;draw();};
  for(const el of document.querySelectorAll(`input[name="mode"]`))
    el.addEventListener("input",()=>{F.mode=el.value;draw();if(F.mode!=="raw")syncCams();});
  $("ghostck").onchange=e=>{F.ghost=e.target.checked;draw();};
  draw();
}
init();
</script>
</body>
</html>
"""

from widget_common import eric_color_js  # noqa: E402  (shared colormap JS, eric_color.js)
MATH_ERIC = eric_color_js()
out = os.path.join(HERE, "data", f"linewrap_rawcent_align_blog_L{LNUM}post.html")
html = HTML.replace("/*==CA-MATH-END==*/", "/*==CA-MATH-END==*/\n" + MATH_ERIC).replace("LNUM_JS", str(LNUM))
html = html.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
open(out, "w").write(html)
print(f"wrote {out} ({os.path.getsize(out)/1e6:.1f} MB)")
