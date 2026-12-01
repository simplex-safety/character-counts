"""Shared feature-coloring + mean-activation-manifold helpers (belief-free linewrap analysis).

Used both offline (scratchpads/linewrap_geometry.py) and online during training
(train_patterns.py analysis_step) so the in-training plots match the offline ones.
"""

from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

from visualization.styles import PAPER_BG, PLOT_BG, DEFAULT_FONT, TITLE_FONT

# Eric Michaud's 2D colormap: hue = character position along the line (blue=start -> red=end),
# lightness = line width (pale=narrow -> dark=wide), saturation fixed.
_ERIC = dict(HUE_MAX=240.0, SAT=80, LIGHT_PALE=75.0, LIGHT_DARK=30.0)
ERIC_NOTE = ("Eric 2D colormap — hue: position along line (blue=start→red=end) · "
             "lightness: line width (pale=narrow→dark=wide)")


def eric_hsl(c_arr, w_arr, mode="c_over_w"):
    """Per-point CSS hsl() strings (a 2-D colormap: hue encodes one quantity, lightness another).
    'c_over_w' : hue = c/W (position along line), lightness = W (width).
    'c'        : hue = c/maxC,                    lightness = W (width).
    'prog_rem' : hue = c/W (position along line), lightness = W-c (chars remaining).
    All are invertible relabelings of the same full-res cloud — colour only, no binning."""
    c = np.asarray(c_arr, float)
    w = np.asarray(w_arr, float)
    minW, maxW, maxC = float(w.min()), float(w.max()), float(c.max())
    if mode in ("c_over_w", "prog_rem"):
        frac = np.divide(c, w, out=np.zeros_like(c), where=w > 0)
    else:
        frac = c / maxC if maxC > 0 else np.zeros_like(c)
    frac = np.clip(frac, 0.0, 1.0)
    hue = (1.0 - frac) * _ERIC["HUE_MAX"]
    if mode == "prog_rem":                                   # lightness from chars-remaining (W-c)
        rem = np.maximum(w - c, 0.0)
        rmin, rmax = float(rem.min()), float(rem.max())
        lfrac = np.full_like(w, 0.5) if rmax == rmin else (rem - rmin) / (rmax - rmin)
    else:                                                    # lightness from width
        lfrac = np.full_like(w, 0.5) if maxW == minW else (w - minW) / (maxW - minW)
    light = _ERIC["LIGHT_PALE"] - (_ERIC["LIGHT_PALE"] - _ERIC["LIGHT_DARK"]) * lfrac
    return [f"hsl({h:.0f}, {_ERIC['SAT']}%, {l:.0f}%)" for h, l in zip(hue, light)]


LANGUAGE_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def feature_color_arrays(char, width, line_idx, position, token=None, language=None,
                         char_name="Chars into line", width_name="Line width",
                         language_name="Language", short_char="c", short_width="W",
                         progress_name="Line progress"):
    """Build the {name: (array, colorscale)} dict used to recolor PCA/manifold scatters.

    Eric-2D entries carry per-point hsl STRINGS with colorscale=None (plot_pca_grid / the manifold
    recolor menus treat string arrays as raw colors and hide the colorbar). All inputs are 1-D flat.
    char_name/width_name relabel the two latent axes for sibling processes (e.g. the secret-count
    experiment passes "Secret count" / "Threshold k") — the geometry/semantics are identical.
    """
    char = np.asarray(char, float)
    width = np.asarray(width, float)
    progress = char / np.maximum(width, 1.0)
    chars_left = np.maximum(width - char, 0.0)            # capacity remaining before the next newline
    out = {
        f"Eric 2D: hue={short_char}/{short_width}, light={short_width}":
            (np.asarray(eric_hsl(char, width, "c_over_w"), dtype=object), None),
        f"Eric 2D: hue={short_char}, light={short_width}":
            (np.asarray(eric_hsl(char, width, "c"), dtype=object), None),
        char_name: (char, "Turbo"),
        "Chars left in line": (chars_left, "Hot"),
        progress_name: (progress, "Cividis"),
        width_name: (width, "Plasma"),
        "Line index": (np.asarray(line_idx, float), "Viridis"),
        "Position": (np.asarray(position, float), "RdBu"),
    }
    if token is not None:
        out["Token"] = (np.asarray(token, float), "Rainbow")
    if language is not None:
        out[language_name] = (np.asarray([LANGUAGE_COLORS[int(g) % len(LANGUAGE_COLORS)]
                                          for g in np.asarray(language).flatten()], dtype=object), None)
    return out


def _is_raw_colors(arr):
    return np.asarray(arr).dtype.kind in ("U", "S", "O")


# Injected control bar for the manifold HTML. Layer + recolor dropdowns, and TRIPLE dual-handle range
# sliders (chars-into-line, line-width, line-index). The PCA basis is frozen per layer; filtering never
# refits it. char/width just hide centroids; the line slider RE-AVERAGES each centroid over the selected
# line buckets and re-projects through the SAME frozen basis (option A). The right subplot shows the two
# marginals (char-spine: only char varies, averaged over the filtered widths; width-spine: vice-versa),
# recomputed the same way. All aggregation is count-weighted sums of pre-projected cell coords, so it's
# light and exact (PCA projection is linear: mean of projections = projection of the mean).
_MANIFOLD_CONTROLS_JS = """
(function(){
  var D = __LWDATA__;
  var gd = document.getElementsByClassName('plotly-graph-div')[0];
  if(!gd) return;
  function opts(a, def){ return a.map(function(o,i){return '<option value="'+i+'"'+(i===def?' selected':'')+'>'+o+'</option>';}).join(''); }
  // one TRUE dual-handle slider: two range inputs overlaid on a shared track; only the thumbs take
  // pointer events (track clicks ignored), so both handles drag independently. Crossing is clamped below.
  function dual(idmin, idmax, lo, hi){
    return '<span class="lwdual"><span class="lwtrack"></span>'
         + '<input type="range" id="'+idmin+'" min="'+lo+'" max="'+hi+'" value="'+lo+'" step="1">'
         + '<input type="range" id="'+idmax+'" min="'+lo+'" max="'+hi+'" value="'+hi+'" step="1"></span>';
  }
  var LWCSS = '<style>'
    + '.lwdual{position:relative;display:inline-block;width:150px;height:20px;vertical-align:middle}'
    + '.lwtrack{position:absolute;left:0;right:0;top:9px;height:3px;background:#ccc;border-radius:2px}'
    + '.lwdual input[type=range]{position:absolute;left:0;top:0;width:150px;height:20px;margin:0;background:none;pointer-events:none;-webkit-appearance:none;appearance:none}'
    + '.lwdual input[type=range]::-webkit-slider-runnable-track{background:transparent;border:0}'
    + '.lwdual input[type=range]::-moz-range-track{background:transparent;border:0}'
    + '.lwdual input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;pointer-events:auto;width:13px;height:13px;margin-top:-5px;border-radius:50%;background:#2b8cbe;border:1px solid #fff;cursor:pointer}'
    + '.lwdual input[type=range]::-moz-range-thumb{pointer-events:auto;width:13px;height:13px;border-radius:50%;background:#2b8cbe;border:1px solid #fff;cursor:pointer}'
    + '</style>';
  var RMAX=0; for(var _i=0;_i<D.w.length;_i++){var _r=D.w[_i]-D.c[_i]; if(_r>RMAX)RMAX=_r;}   // max chars-remaining (w-c) for the remaining filter
  var bar = document.createElement('div');
  bar.style.cssText = 'font-family:Georgia,serif;font-size:13px;color:#333;padding:8px 12px 6px;line-height:1.9;'
    + 'position:sticky;top:0;z-index:100;background:#faf8f5;border-bottom:1px solid #e2ddd4;';   // pin controls while the manifold scrolls
  var langsel = '';
  if(D.G > 1){
    var lopts = '<option value="pooled" selected>pooled</option>';
    for(var g=0; g<D.G; g++){ var _t=(D.ldesc&&D.ldesc[g])?' title="'+D.ldesc[g]+'"':'';
      lopts += '<option value="g'+g+'"'+_t+'>'+D.lnames[g]+'</option>'; }
    lopts += '<option value="overlay">overlay (color = '+D.gtitle.toLowerCase()+')</option>';
    langsel = '&nbsp;&nbsp;'+D.gtitle+' <select id="lw_lang" title="hover an option for its rule">'+lopts+'</select>';
  }
  // 'reduce to' dropdown names WHAT SURVIVES the averaging: 0=joint (w,c) cloud; 1=char-count spine;
  // 2=width spine; 3=chars-remaining (w-c) spine. (Pooled-to-one-point lives in the language selector,
  // not here.) The else branch below is a harmless fallback. Old two-checkbox design labelled what got
  // averaged OVER, which read backwards.
  bar.innerHTML = LWCSS +
    'Layer <select id="lw_layer">'+opts(D.names, D.default_layer)+'</select>'
    + '&nbsp;&nbsp;Color <select id="lw_color">'+opts(D.modes, 0)+'</select>' + langsel
    + '&nbsp;&nbsp;reduce to <select id="lw_reduce">'
    +   '<option value="0" selected>joint ('+D.wlabel+' \\u00d7 '+D.clabel+')</option>'
    +   '<option value="1">'+D.clabel+'</option>'
    +   '<option value="2">'+D.wlabel+'</option>'
    +   '<option value="3">chars remaining (w-c)</option>'
    + '</select>'
    + '&nbsp;<span id="lw_n" style="color:#888"></span><br>'
    + D.clabel+' '+dual('lw_cmin','lw_cmax',D.cmin,D.cmax)+' <span id="lw_clab" style="color:#666"></span>'
    + '&nbsp;&nbsp;'+D.wlabel+' '+dual('lw_wmin','lw_wmax',D.wmin,D.wmax)+' <span id="lw_wlab" style="color:#666"></span>'
    + '&nbsp;&nbsp;lines '+dual('lw_lmin','lw_lmax',0,D.nbuckets-1)+' <span id="lw_llab" style="color:#666"></span>'
    + '&nbsp;&nbsp;chars left (w-c) '+dual('lw_rmin','lw_rmax',0,RMAX)+' <span id="lw_rlab" style="color:#666"></span>'
    + '&nbsp;&nbsp;<label><input type="checkbox" id="lw_rlog" checked> log color (w-c)</label>'
    + '<br><span id="lw_cbar" style="display:none;font-size:10px;color:#666;vertical-align:middle">color&nbsp;'
    +   '<span style="display:inline-block;position:relative;vertical-align:middle;width:150px">'
    +     '<span id="lw_cbar_grad" style="display:block;width:150px;height:11px;border:1px solid #ccc"></span>'
    +     '<span id="lw_cbar_ticks" style="display:block;position:relative;width:150px;height:16px"></span>'
    +   '</span>&nbsp;<span id="lw_cbar_note" style="color:#999"></span></span>';
  gd.parentNode.insertBefore(bar, gd);
  function cellAgg(lc, mlist, blo, bhi, gsel){  // count-weighted mean of pre-projected cell coords
    var sx=0,sy=0,sz=0,cn=0, B=D.nbuckets, G=D.G;   // flat layout: idx = (mm*B + b)*G + g; sum at idx*3
    for(var k=0;k<mlist.length;k++){var mm=mlist[k];
      for(var b=blo;b<=bhi;b++){ for(var gi=0;gi<gsel.length;gi++){var g=gsel[gi];
        var idx=(mm*B+b)*G+g; var c=lc.cnt[idx];
        if(c>0){var s3=idx*3; sx+=lc.sum[s3];sy+=lc.sum[s3+1];sz+=lc.sum[s3+2];cn+=c;}}}}
    return cn>0 ? [sx/cn, sy/cn, sz/cn] : null;
  }
  function apply(){
    var li=+document.getElementById('lw_layer').value;
    var mode=D.modes[+document.getElementById('lw_color').value];
    function rng(a,b){var x=+document.getElementById(a).value,y=+document.getElementById(b).value;return x<=y?[x,y]:[y,x];}
    var cr=rng('lw_cmin','lw_cmax'), wr=rng('lw_wmin','lw_wmax'), lr=rng('lw_lmin','lw_lmax'), rr=rng('lw_rmin','lw_rmax');
    var reduce=+document.getElementById('lw_reduce').value;   // 0 joint | 1 char | 2 width | 3 remaining | 4 pooled
    var rlog=document.getElementById('lw_rlog').checked;   // log-space the chars-remaining color (default on)
    document.getElementById('lw_clab').textContent='['+cr[0]+', '+cr[1]+']';
    document.getElementById('lw_wlab').textContent='['+wr[0]+', '+wr[1]+']';
    document.getElementById('lw_rlab').textContent='['+rr[0]+', '+rr[1]+']';
    document.getElementById('lw_llab').textContent='lines '+D.blabels[lr[0]].split('\\u2013')[0]+'\\u2013'+D.blabels[lr[1]].split('\\u2013')[1];
    var lsel=document.getElementById('lw_lang'); var lmode = lsel ? lsel.value : 'pooled';
    var groups;                       // list of [gsel, color-override or null, tag]
    if(lmode==='overlay'){ groups=[]; for(var g=0; g<D.G; g++) groups.push([[g], D.langcolors[g], D.lnames[g]]); }
    else if(lmode.charAt(0)==='g'){ groups=[[[parseInt(lmode.slice(1))], null, '']]; }
    else { var all=[]; for(var g2=0; g2<D.G; g2++) all.push(g2); groups=[[all, null, '']]; }
    var lc=D.cells[li], col=(mode==='chars left in line' && !rlog)?D.remlin:D.colors[mode], W=D.w, C=D.c;
    // colorbar: joint -> the color-mode dropdown; a spine -> that spine's own axis; overlay -> none.
    var cbmode=null, cblog=false;
    if(lmode!=='overlay'){
      if(reduce===1) cbmode=D.cbars['chars into line'];
      else if(reduce===2) cbmode=D.cbars['line width'];
      else if(reduce===3){ cbmode=D.cbars['chars left in line']; cblog=rlog; }
      else { cbmode=D.cbars[mode]; if(mode==='chars left in line') cblog=rlog; }
    }
    var _cbe=document.getElementById('lw_cbar');
    if(cbmode){ _cbe.style.display='inline-block';
      document.getElementById('lw_cbar_grad').style.background='linear-gradient(to right,'+cbmode.stops.join(',')+')';
      var F=[0,0.5,1], th='';                                       // a few ticks: lo / mid / hi
      for(var ti=0; ti<F.length; ti++){ var tf=F[ti];
        var tv = cblog ? Math.round(Math.expm1(tf*Math.log1p(cbmode.hi)))
                       : Math.round((cbmode.lo+tf*(cbmode.hi-cbmode.lo))*100)/100;
        var lp = ti===0?'left:0':(ti===F.length-1?'right:0':'left:50%;transform:translateX(-50%)');
        var mp = ti===0?'left:0':(ti===F.length-1?'left:100%':'left:50%');
        th += '<span style="position:absolute;top:0;'+mp+';width:1px;height:4px;background:#999"></span>';
        th += '<span style="position:absolute;top:5px;'+lp+'">'+tv+'</span>';
      }
      document.getElementById('lw_cbar_ticks').innerHTML=th;
      document.getElementById('lw_cbar_note').textContent=cblog?'(log)':'';
    } else { _cbe.style.display='none'; }
    var vis=[]; for(var mm=0;mm<C.length;mm++){ var rem=W[mm]-C[mm]; if(C[mm]>=cr[0]&&C[mm]<=cr[1]&&W[mm]>=wr[0]&&W[mm]<=wr[1]&&rem>=rr[0]&&rem<=rr[1]) vis.push(mm); }
    // reduce -> point-groups: each {m:[cell ids], col, lab}
    var keys;
    if(reduce===0){                                      // joint (w,c) cloud
      keys = vis.map(function(mm){ return {m:[mm], col:col[mm], lab:D.wlabel+'='+W[mm]+' '+D.clabel+'='+C[mm]}; });
    } else if(reduce===1){                               // keep char-count -> c-spine
      keys = D.cvals.map(function(cv,i){ if(cv<cr[0]||cv>cr[1]) return null;
        var mem=vis.filter(function(mm){return C[mm]===cv;}); return mem.length?{m:mem,col:D.ccolors[i],lab:D.clabel+'='+cv}:null; }).filter(Boolean);
    } else if(reduce===2){                               // keep width -> w-spine
      keys = D.wvals.map(function(wv,j){ if(wv<wr[0]||wv>wr[1]) return null;
        var mem=vis.filter(function(mm){return W[mm]===wv;}); return mem.length?{m:mem,col:D.wcolors[j],lab:D.wlabel+'='+wv}:null; }).filter(Boolean);
    } else if(reduce===3){                               // keep chars-remaining -> (w-c)-spine
      keys = D.rvals.map(function(rv,k){ if(rv<rr[0]||rv>rr[1]) return null;
        var mem=vis.filter(function(mm){return (W[mm]-C[mm])===rv;}); return mem.length?{m:mem,col:(rlog?D.rcolors:D.rcolors_lin)[k],lab:'w-c='+rv}:null; }).filter(Boolean);
    } else {                                             // pooled -> single centroid
      keys = vis.length ? [{m:vis, col:'#888', lab:'pooled'}] : [];
    }
    var spine = (reduce>=1 && reduce<=3);                 // a kept 1-D factor -> ordered line
    var xs=[],ys=[],zs=[],cs=[],tx=[];
    for(var gi=0; gi<groups.length; gi++){ var gsel=groups[gi][0], cov=groups[gi][1], tg=groups[gi][2];
      if(gi>0 && spine){ xs.push(null);ys.push(null);zs.push(null);cs.push('#000');tx.push(''); }
      for(var ki=0; ki<keys.length; ki++){ var a=cellAgg(lc, keys[ki].m, lr[0], lr[1], gsel);
        if(a){ xs.push(a[0]);ys.push(a[1]);zs.push(a[2]);cs.push(cov||keys[ki].col);tx.push(keys[ki].lab+(tg?' ('+tg+')':'')); } } }
    document.getElementById('lw_n').textContent = xs.length+' pts';
    Plotly.restyle(gd, {x:[xs],y:[ys],z:[zs],'marker.color':[cs],text:[tx],mode:[spine?'lines+markers':'markers']}, [0]);
  }
  var ids=['lw_layer','lw_color','lw_reduce','lw_rlog','lw_cmin','lw_cmax','lw_wmin','lw_wmax','lw_lmin','lw_lmax','lw_rmin','lw_rmax'];
  if(D.G>1) ids.push('lw_lang');
  ids.forEach(function(id){
    var el=document.getElementById(id); el.addEventListener('input', apply); el.addEventListener('change', apply);
  });
  setTimeout(apply, 0);
})();
"""


def build_wc_manifold(acts_by_layer, char, width, layers, *, line=None, valid=None, min_count=20,
                      fine_lines=8, width_bin=4, layer_slug=lambda L: L, default_layer=0,
                      language=None, language_names=None, language_descriptions=None, group_title="Language",
                      char_label="chars", width_label="width", center_mode="pooled",
                      title="Mean-activation manifold"):
    """1x2 mean-activation manifold: joint (width x char) cloud + (char, width) marginals.

    For each layer the PCA basis is fit ONCE on the all-line (width, char) centroids and FROZEN. We
    pre-project every position and accumulate count-weighted 3D sums per (width, char, line-bucket)
    cell. The injected JS then re-aggregates those cells live for the three dual-handle sliders
    (chars / width / line-index): char & width just hide centroids; the line slider re-averages each
    centroid over the selected line buckets (option A) — all within the frozen basis (projection is
    linear, so mean-of-projections == projection-of-mean). The right subplot shows the char-spine
    (only char varies) and width-spine (only width varies), recomputed under the same filters.

    Returns (fig, post_script), or (None, None) if too few populated bins.
    """
    char = np.asarray(char)
    width = np.asarray(width)
    # Bin widths to bin-centers (default 6-wide) BEFORE building cells. The manifold is smooth in
    # width and the eye can't resolve ~120 distinct integer widths; binning cuts the cell count (and
    # the embedded JSON size) several-fold with no visible loss. Char stays integer (the meaningful
    # counting axis). width_bin=1 disables binning.
    if int(width_bin) > 1:
        wb = int(width_bin)
        width = ((np.asarray(width).astype(np.int64) // wb) * wb + wb // 2)
    N = char.shape[0]
    m = np.ones(N, bool) if valid is None else np.asarray(valid)
    line = np.zeros(N, int) if line is None else np.asarray(line).astype(int)
    # optional LANGUAGE grouping (per position): cells get a language axis; the control bar gains a
    # pooled / per-language / overlay selector. Basis stays fit on POOLED centroids so all languages
    # share one frame (that's the point: do their manifolds superimpose?).
    language = np.zeros(N, int) if language is None else np.asarray(language).astype(int)
    G = int(language.max()) + 1
    lnames = list(language_names) if language_names else [f"lang {g}" for g in range(G)]
    ldesc = list(language_descriptions) if language_descriptions else None   # per-group plain-language rule (tooltip)

    # kept (w, c) bins by ALL-line support — vectorized via a combined key (width-major order,
    # matching the old nested loop). The old per-bin boolean scans were O(M * N).
    key = width.astype(np.int64) * 100000 + char.astype(np.int64)
    kv = key[m]
    uniq, counts = np.unique(kv, return_counts=True)
    kept = counts >= min_count
    if int(kept.sum()) < 4:
        return None, None
    kept_keys = uniq[kept]
    M = len(kept_keys)
    cwl = (kept_keys // 100000).astype(float)
    ccl = (kept_keys % 100000).astype(float)
    cpl = ccl / np.maximum(cwl, 1.0)
    # map every position to its bin index (-1 = masked out or under-supported bin)
    pos_bin = np.full(N, -1, int)
    idx_in_uniq = np.searchsorted(kept_keys, key[m])
    idx_in_uniq = np.clip(idx_in_uniq, 0, M - 1)
    hit = kept_keys[idx_in_uniq] == key[m]
    tmp = np.full(int(m.sum()), -1, int)
    tmp[hit] = idx_in_uniq[hit]
    pos_bin[m] = tmp
    keep = pos_bin >= 0

    # line buckets: PER-LINE resolution for the first `fine_lines` lines (where the in-context cycle-
    # inference dynamics live) + a few coarse buckets for the post-lock-in tail (lines past fine_lines
    # are nearly identical, so they don't need fine resolution). This gives a fine line slider where it
    # matters without the per-cell storage blowing up (B is the dominant size multiplier). edges are
    # bucket boundaries (half-open [edges[b], edges[b+1])).
    maxline = int(line[keep].max()) if keep.any() else 0
    fl = int(fine_lines)
    if maxline + 1 <= fl:
        edges = list(range(maxline + 2))
    else:
        edges = list(range(fl + 1))                                  # lines 0..fl-1 individually
        n_tail = 3
        edges += [int(round(fl + j * (maxline + 1 - fl) / n_tail)) for j in range(1, n_tail + 1)]
        edges = sorted(set(edges)); edges[-1] = maxline + 1
    B = len(edges) - 1
    pos_lb = np.clip(np.searchsorted(edges, line, side="right") - 1, 0, B - 1)
    blabels = [f"{edges[b]}–{edges[b + 1] - 1}" for b in range(B)]   # always lo–hi (JS splits on en-dash)

    def _scale(vals, name):
        v = np.asarray(vals, float)
        lo, hi = float(v.min()), float(v.max())
        t = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
        return list(sample_colorscale(name, t.tolist()))
    _rem = np.maximum(np.asarray(cwl, float) - np.asarray(ccl, float), 0.0)
    color_modes = {
        "Eric 2D: hue=c/W, light=W": list(eric_hsl(ccl, cwl, "c_over_w")),
        "2D: hue=c/w, light=w-c": list(eric_hsl(ccl, cwl, "prog_rem")),
        "chars into line": _scale(ccl, "Turbo"),
        "chars left in line": _scale(np.log1p(_rem), "Viridis"),   # log1p -> more color resolution near end-of-line
        "line progress": _scale(cpl, "Cividis"),
        "line width": _scale(cwl, "Plasma"),
    }
    mode_names = list(color_modes)
    # per-mode CSS-gradient colorbar (shown for the JOINT scalar modes; Eric-2D is a 2-D color -> no bar).
    # 'chars left in line' is log-spaced, so its bar is flagged (log) and lo/hi are the true value range.
    def _stops(name, n=12): return list(sample_colorscale(name, [i / (n - 1) for i in range(n)]))
    color_bars = {
        "chars into line": {"stops": _stops("Turbo"), "lo": int(ccl.min()), "hi": int(ccl.max()), "log": False},
        "chars left in line": {"stops": _stops("Viridis"), "lo": 0, "hi": int(_rem.max()), "log": True},
        "line progress": {"stops": _stops("Cividis"), "lo": round(float(cpl.min()), 2), "hi": round(float(cpl.max()), 2), "log": False},
        "line width": {"stops": _stops("Plasma"), "lo": int(cwl.min()), "hi": int(cwl.max()), "log": False},
    }
    rem_linear = _scale(_rem, "Viridis")   # linear chars-remaining color, used when the 'log' checkbox is OFF

    # distinct char / width values + spine colors and the bin groups each aggregates over
    cvals = sorted({int(x) for x in ccl})
    wvals = sorted({int(x) for x in cwl})
    rvals = sorted({max(int(cwl[i]) - int(ccl[i]), 0) for i in range(M)})   # distinct chars-remaining (w-c); clamp: width-binning can push a bin-center below the char pos
    cbins = [[i for i in range(M) if int(ccl[i]) == cv] for cv in cvals]
    wbins = [[i for i in range(M) if int(cwl[i]) == wv] for wv in wvals]
    ccolors = _scale(cvals, "Turbo")
    wcolors = _scale(wvals, "Plasma")
    rcolors = _scale(np.log1p(rvals), "Viridis")   # log1p, matching the 'chars left in line' color mode
    rcolors_lin = _scale(rvals, "Viridis")          # linear variant for the 'log' checkbox = off

    # per-layer frozen basis + per-(bin, line-bucket) projected 3D cell sums + counts
    layers = list(layers)
    nL = len(layers)
    default_layer = max(0, min(default_layer, nL - 1))
    kb, klb, klg = pos_bin[keep], pos_lb[keep], language[keep]
    cells_np = []   # numpy (csum (M,B,G,3), ccnt (M,B,G)) — used for the initial python-side render
    for L in layers:
        A = np.asarray(acts_by_layer[L])
        d = A.shape[1]
        # center_mode="per_language": subtract each language's own mean before fitting/projecting, so
        # the frozen basis captures the SHAPE of the (width,char) manifold rather than inter-language
        # offsets (which can otherwise dominate PC1). Languages then overlay by shape. "pooled" (default)
        # keeps the original behavior (offsets visible). NB per-language-then-global centering is a no-op,
        # so this is the full centering.
        if center_mode == "per_language":
            mu = np.zeros((G, d)); cg = np.zeros(G)
            np.add.at(mu, language[keep], A[keep]); np.add.at(cg, language[keep], 1.0)
            Ac = A - (mu / np.maximum(cg, 1.0)[:, None])[language]
        else:
            Ac = A
        binsum = np.zeros((M, d))
        bincnt = np.zeros(M)
        np.add.at(binsum, kb, Ac[keep])
        np.add.at(bincnt, kb, 1.0)
        cents = binsum / np.maximum(bincnt, 1.0)[:, None]      # (per-language-centered) centroids -> basis
        pca = PCA(n_components=3).fit(cents)
        s = pca.transform(cents).std() + 1e-9
        proj = pca.transform(Ac) / s                           # frozen projection of every position
        csum = np.zeros((M, B, G, 3))
        ccnt = np.zeros((M, B, G))
        np.add.at(csum, (kb, klb, klg), proj[keep])
        np.add.at(ccnt, (kb, klb, klg), 1.0)
        cells_np.append((csum, ccnt))
    # JSON-ready cells are built ONCE, flat (JS indexes via ((m*B + b)*G + g); sums consecutive x,y,z).
    cells = [{"sum": np.round(cs, 2).ravel().tolist(), "cnt": cn.astype(int).ravel().tolist()}
             for cs, cn in cells_np]

    def _agg(li, mlist, blo, bhi):
        cs, cn = cells_np[li]
        ssum = cs[mlist][:, blo:bhi + 1].sum(axis=(0, 1, 2))   # pooled over languages for the initial view
        n = cn[mlist][:, blo:bhi + 1].sum()
        return (ssum / n) if n > 0 else None

    # SINGLE scene, SINGLE trace; the JS restyles it on every control change. Initial view = joint
    # (w,c) cloud at the default layer (both checkboxes unchecked).
    li0 = default_layer
    jx, jy, jz, jcol, jtx = [], [], [], [], []
    for i in range(M):
        a = _agg(li0, [i], 0, B - 1)
        if a is not None:
            jx.append(a[0]); jy.append(a[1]); jz.append(a[2])
            jcol.append(color_modes[mode_names[0]][i])
            jtx.append(f"{width_label}={int(cwl[i])} {char_label}={int(ccl[i])}")

    fig = go.Figure(go.Scatter3d(
        x=jx, y=jy, z=jz, mode="markers",
        marker=dict(size=4, color=jcol, showscale=False, line=dict(width=0.3, color="#555")),
        line=dict(color="#bbb", width=2), text=jtx,
        hovertemplate="%{text}<extra></extra>", showlegend=False))
    fig.update_layout(
        title=dict(text=title, font=TITLE_FONT, x=0.5, xanchor="center"),
        font=DEFAULT_FONT, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG, width=1150, height=820,
        margin=dict(l=0, r=10, t=120, b=0),
        scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3", aspectmode="data"))
    fig.add_annotation(text="'reduce to' = what survives averaging: joint cloud · a 1-D spine "
                            "(char count / width / chars-remaining) · single centroid  ·  " + ERIC_NOTE,
                       showarrow=False, xref="paper", yref="paper", x=0.5, xanchor="center",
                       y=-0.02, yanchor="top", font=dict(size=11, color="#aaa"))

    D = {
        "names": [layer_slug(L) for L in layers], "default_layer": default_layer,
        "w": [int(x) for x in cwl], "c": [int(x) for x in ccl],
        "colors": color_modes, "modes": mode_names,
        "cmin": int(ccl.min()), "cmax": int(ccl.max()),
        "wmin": int(cwl.min()), "wmax": int(cwl.max()),
        "nbuckets": B, "blabels": blabels,
        "cvals": cvals, "cbins": cbins, "ccolors": ccolors,
        "wvals": wvals, "wbins": wbins, "wcolors": wcolors,
        "rvals": rvals, "rcolors": rcolors, "rcolors_lin": rcolors_lin, "remlin": rem_linear, "cbars": color_bars,
        "G": G, "lnames": lnames, "ldesc": ldesc, "gtitle": group_title,
        "clabel": char_label, "wlabel": width_label,
        "langcolors": [LANGUAGE_COLORS[g % len(LANGUAGE_COLORS)] for g in range(G)],
        "cells": cells,
    }
    post = _MANIFOLD_CONTROLS_JS.replace("__LWDATA__", json.dumps(D))
    return fig, post


# Control bar for the 2x2 PCA-grid HTML: recolor dropdown + TRIPLE dual-handle filters (chars / width
# / line-index). The projection is frozen; filtering is PURE hide/show of points (no refit). Each of
# the 4 subplots is restyled to the same filtered index set.
_PCA_GRID_JS = """
(function(){
  var D = __LWDATA__;
  var gd = document.getElementsByClassName('plotly-graph-div')[0];
  if(!gd) return;
  function opts(a, def){ return a.map(function(o,i){return '<option value="'+i+'"'+(i===def?' selected':'')+'>'+o+'</option>';}).join(''); }
  function dual(idmin, idmax, lo, hi){
    return '<input type="range" id="'+idmin+'" min="'+lo+'" max="'+hi+'" value="'+lo+'" step="1" style="width:120px;vertical-align:middle">'
         + '<input type="range" id="'+idmax+'" min="'+lo+'" max="'+hi+'" value="'+hi+'" step="1" style="width:120px;vertical-align:middle">';
  }
  var bar = document.createElement('div');
  bar.style.cssText = 'font-family:Georgia,serif;font-size:13px;color:#333;padding:6px 12px 2px;line-height:1.8;';
  bar.innerHTML = 'Color <select id="pg_color">'+opts(D.modes,0)+'</select>'
    + '&nbsp;&nbsp;chars '+dual('pg_cmin','pg_cmax',D.cmin,D.cmax)
    + '&nbsp;&nbsp;width '+dual('pg_wmin','pg_wmax',D.wmin,D.wmax)
    + '&nbsp;&nbsp;lines '+dual('pg_lmin','pg_lmax',D.lmin,D.lmax)
    + ' <span id="pg_lab" style="color:#666"></span>';
  gd.parentNode.insertBefore(bar, gd);
  function apply(){
    var mode = D.modes[+document.getElementById('pg_color').value];
    function rng(a,b){var x=+document.getElementById(a).value,y=+document.getElementById(b).value;return x<=y?[x,y]:[y,x];}
    var cr=rng('pg_cmin','pg_cmax'), wr=rng('pg_wmin','pg_wmax'), lr=rng('pg_lmin','pg_lmax');
    document.getElementById('pg_lab').textContent='c['+cr[0]+','+cr[1]+'] w['+wr[0]+','+wr[1]+'] line['+lr[0]+','+lr[1]+']';
    var P=D.proj, C=D.c, W=D.w, Ln=D.l, col=D.colors[mode];
    var idx=[]; for(var i=0;i<C.length;i++){ if(C[i]>=cr[0]&&C[i]<=cr[1]&&W[i]>=wr[0]&&W[i]<=wr[1]&&Ln[i]>=lr[0]&&Ln[i]<=lr[1]) idx.push(i); }
    var cb=D.combos, ux=[],uy=[],uz=[],uc=[],tr=[];
    for(var t=0;t<cb.length;t++){ var a=cb[t][0],b=cb[t][1],c=cb[t][2],xs=[],ys=[],zs=[],cs=[];
      for(var k=0;k<idx.length;k++){var i=idx[k]; xs.push(P[i][a]); ys.push(P[i][b]); zs.push(P[i][c]); cs.push(col[i]);}
      ux.push(xs);uy.push(ys);uz.push(zs);uc.push(cs);tr.push(t);}
    Plotly.restyle(gd, {x:ux, y:uy, z:uz, 'marker.color':uc}, tr);
  }
  ['pg_color','pg_cmin','pg_cmax','pg_wmin','pg_wmax','pg_lmin','pg_lmax'].forEach(function(id){
    var el=document.getElementById(id); el.addEventListener('input', apply); el.addEventListener('change', apply);
  });
  setTimeout(apply, 0);
})();
"""


def build_pca_grid_filtered(proj, char, width, line, color_mode_arrays, *, layer_name="",
                            max_samples=2000, marker_size=2, opacity=0.7):
    """2x2 PCA grid (4 PC combos) with a recolor dropdown + char/width/line dual-handle filters.

    Pure hide/show on a FROZEN projection (no refit). `proj` is (N, >=4); `color_mode_arrays` is the
    feature_color_arrays dict {name: (array, colorscale)}. Returns (fig, post_script). Separate from
    plot_pca_grid so the width-based train_simple.py is unaffected.
    """
    proj = np.asarray(proj)
    char = np.asarray(char); width = np.asarray(width); line = np.asarray(line)
    N = proj.shape[0]
    if N > max_samples:
        idx = np.random.default_rng(0).choice(N, max_samples, replace=False)
    else:
        idx = np.arange(N)
    proj, char, width, line = proj[idx], char[idx], width[idx], line[idx]

    def _scale(vals, name):
        v = np.asarray(vals, float)
        lo, hi = float(v.min()), float(v.max())
        t = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
        return list(sample_colorscale(name, t.tolist()))
    colors = {}
    for name, (arr, scale) in color_mode_arrays.items():
        a = np.asarray(arr).flatten()[idx]
        colors[name] = list(a) if scale is None else _scale(a, scale)
    mode_names = list(colors)
    combos = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]

    fig = make_subplots(rows=2, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}],
                                               [{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=[f"PC{a}-PC{b}-PC{c}" for a, b, c in combos],
                        horizontal_spacing=0.04, vertical_spacing=0.06)
    init = colors[mode_names[0]]
    for t, (a, b, c) in enumerate(combos):
        r, cc = divmod(t, 2)
        fig.add_trace(go.Scatter3d(
            x=proj[:, a], y=proj[:, b], z=proj[:, c], mode="markers",
            marker=dict(size=marker_size, color=init, opacity=opacity, showscale=False),
            showlegend=False,
            hovertemplate=f"PC{a}:%{{x:.2f}} PC{b}:%{{y:.2f}} PC{c}:%{{z:.2f}}<extra></extra>"),
            row=r + 1, col=cc + 1)
    fig.update_layout(title=dict(text=f"PCA grid — {layer_name}", font=TITLE_FONT),
                      font=DEFAULT_FONT, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                      width=1200, height=1000, margin=dict(l=0, r=10, t=110, b=0))

    D = {"proj": np.round(proj, 3).tolist(), "c": [int(x) for x in char], "w": [int(x) for x in width],
         "l": [int(x) for x in line], "colors": colors, "modes": mode_names, "combos": combos,
         "cmin": int(char.min()), "cmax": int(char.max()), "wmin": int(width.min()), "wmax": int(width.max()),
         "lmin": int(line.min()), "lmax": int(line.max())}
    post = _PCA_GRID_JS.replace("__LWDATA__", json.dumps(D))
    return fig, post


# Control bar for the SECRET-COUNT manifold (scriptorium_secrets). Same machinery as the linewrap
# manifold (frozen pooled basis, count-weighted cell aggregation, triple sliders) but with the
# process's own semantics: joint cloud over (threshold k x count), a SECRET selector
# (pooled / per-secret / overlay), and THREE marginal spines: count, k, and secret (one centroid per
# secret, averaged over everything else in the current filter).
_SECRET_MANIFOLD_JS = """
(function(){
  var D = __LWDATA__;
  var gd = document.getElementsByClassName('plotly-graph-div')[0];
  if(!gd) return;
  function opts(a, def){ return a.map(function(o,i){return '<option value="'+i+'"'+(i===def?' selected':'')+'>'+o+'</option>';}).join(''); }
  function dual(idmin, idmax, lo, hi){
    return '<input type="range" id="'+idmin+'" min="'+lo+'" max="'+hi+'" value="'+lo+'" step="1" style="width:140px;vertical-align:middle">'
         + '<input type="range" id="'+idmax+'" min="'+lo+'" max="'+hi+'" value="'+hi+'" step="1" style="width:140px;vertical-align:middle">';
  }
  var bar = document.createElement('div');
  bar.style.cssText = 'font-family:Georgia,serif;font-size:13px;color:#333;padding:8px 12px 2px;line-height:1.85;';
  var lopts = '<option value="pooled" selected>pooled</option>';
  for(var g=0; g<D.G; g++){ lopts += '<option value="g'+g+'">'+D.lnames[g]+'</option>'; }
  var gt = D.gtitle || 'Secret';
  lopts += '<option value="overlay">overlay (color = '+gt.toLowerCase()+')</option>';
  bar.innerHTML =
    'Layer <select id="lw_layer">'+opts(D.names, D.default_layer)+'</select>'
    + '&nbsp;&nbsp;Color <select id="lw_color">'+opts(D.modes, 0)+'</select>'
    + '&nbsp;&nbsp;'+gt+' <select id="lw_lang">'+lopts+'</select><br>'
    + 'count '+dual('lw_cmin','lw_cmax',D.cmin,D.cmax)+' <span id="lw_clab" style="color:#666"></span><br>'
    + 'k &nbsp;&nbsp;&nbsp;&nbsp;'+dual('lw_wmin','lw_wmax',D.wmin,D.wmax)+' <span id="lw_wlab" style="color:#666"></span><br>'
    + 'lines '+dual('lw_lmin','lw_lmax',0,D.nbuckets-1)+' <span id="lw_llab" style="color:#666"></span>';
  gd.parentNode.insertBefore(bar, gd);
  function cellAgg(lc, mlist, blo, bhi, gsel){
    var sx=0,sy=0,sz=0,cn=0, B=D.nbuckets, G=D.G;
    for(var kk=0;kk<mlist.length;kk++){var mm=mlist[kk];
      for(var b=blo;b<=bhi;b++){ for(var gi=0;gi<gsel.length;gi++){var g=gsel[gi];
        var idx=(mm*B+b)*G+g; var c=lc.cnt[idx];
        if(c>0){var s3=idx*3; sx+=lc.sum[s3];sy+=lc.sum[s3+1];sz+=lc.sum[s3+2];cn+=c;}}}}
    return cn>0 ? [sx/cn, sy/cn, sz/cn] : null;
  }
  function apply(){
    var li=+document.getElementById('lw_layer').value;
    var mode=D.modes[+document.getElementById('lw_color').value];
    var cmin=+document.getElementById('lw_cmin').value, cmax=+document.getElementById('lw_cmax').value;
    var wmin=+document.getElementById('lw_wmin').value, wmax=+document.getElementById('lw_wmax').value;
    var blo=+document.getElementById('lw_lmin').value, bhi=+document.getElementById('lw_lmax').value;
    if(cmin>cmax){var t=cmin;cmin=cmax;cmax=t;}
    if(wmin>wmax){var u=wmin;wmin=wmax;wmax=u;}
    if(blo>bhi){var v=blo;blo=bhi;bhi=v;}
    document.getElementById('lw_clab').textContent='['+cmin+', '+cmax+']';
    document.getElementById('lw_wlab').textContent='['+wmin+', '+wmax+']';
    document.getElementById('lw_llab').textContent='lines '+D.blabels[blo].split('\\u2013')[0]+'\\u2013'+D.blabels[bhi].split('\\u2013')[1];
    var lsel=document.getElementById('lw_lang');
    var lmode = lsel.value;
    var overlay = (lmode === 'overlay');
    var groups;
    if(overlay){ groups=[]; for(var g=0; g<D.G; g++) groups.push([[g], D.langcolors[g]]); }
    else if(lmode.charAt(0)==='g'){ groups=[[[parseInt(lmode.slice(1))], null]]; }
    else { var all=[]; for(var g2=0; g2<D.G; g2++) all.push(g2); groups=[[all, null]]; }
    var lc=D.cells[li], col=D.colors[mode], W=D.w, C=D.c;
    // joint cloud over (k, count)
    var jx=[],jy=[],jz=[],jc=[],jcd=[];
    for(var gi=0; gi<groups.length; gi++){ var gsel=groups[gi][0], cov=groups[gi][1];
      for(var mm=0;mm<C.length;mm++){ if(C[mm]>=cmin&&C[mm]<=cmax&&W[mm]>=wmin&&W[mm]<=wmax){
        var a=cellAgg(lc,[mm],blo,bhi,gsel); if(a){jx.push(a[0]);jy.push(a[1]);jz.push(a[2]);
          jc.push(cov||col[mm]);jcd.push([W[mm],C[mm],W[mm]>0?C[mm]/W[mm]:0]);}}}}
    Plotly.restyle(gd, {x:[jx],y:[jy],z:[jz],'marker.color':[jc],customdata:[jcd]}, [0]);
    // count-marginal spine
    var ax=[],ay=[],az=[],ac=[],at=[];
    for(var gi2=0; gi2<groups.length; gi2++){ var gs2=groups[gi2][0], cv2=groups[gi2][1];
      if(gi2>0){ax.push(null);ay.push(null);az.push(null);ac.push('#000');at.push('');}
      for(var i=0;i<D.cvals.length;i++){var cv=D.cvals[i]; if(cv<cmin||cv>cmax) continue;
        var bl=D.cbins[i].filter(function(mm){return W[mm]>=wmin&&W[mm]<=wmax;});
        var a2=cellAgg(lc,bl,blo,bhi,gs2); if(a2){ax.push(a2[0]);ay.push(a2[1]);az.push(a2[2]);
          ac.push(cv2||D.ccolors[i]);at.push('count='+cv);}}}
    Plotly.restyle(gd, {x:[ax],y:[ay],z:[az],'marker.color':[ac],text:[at]}, [1]);
    // k-marginal spine
    var bx=[],by=[],bz=[],bc=[],bt=[];
    for(var gi3=0; gi3<groups.length; gi3++){ var gs3=groups[gi3][0], cv3=groups[gi3][1];
      if(gi3>0){bx.push(null);by.push(null);bz.push(null);bc.push('#000');bt.push('');}
      for(var j=0;j<D.wvals.length;j++){var wv=D.wvals[j]; if(wv<wmin||wv>wmax) continue;
        var bl2=D.wbins[j].filter(function(mm){return C[mm]>=cmin&&C[mm]<=cmax;});
        var a3=cellAgg(lc,bl2,blo,bhi,gs3); if(a3){bx.push(a3[0]);by.push(a3[1]);bz.push(a3[2]);
          bc.push(cv3||D.wcolors[j]);bt.push('k='+wv);}}}
    Plotly.restyle(gd, {x:[bx],y:[by],z:[bz],'marker.color':[bc],text:[bt]}, [2]);
    // SECRET-marginal spine: one centroid per secret over everything else in the filter (always all secrets)
    var allbins=[]; for(var mm2=0;mm2<C.length;mm2++){ if(C[mm2]>=cmin&&C[mm2]<=cmax&&W[mm2]>=wmin&&W[mm2]<=wmax) allbins.push(mm2); }
    var sx2=[],sy2=[],sz2=[],sc2=[],st2=[];
    for(var g3=0; g3<D.G; g3++){
      var a4=cellAgg(lc,allbins,blo,bhi,[g3]); if(a4){sx2.push(a4[0]);sy2.push(a4[1]);sz2.push(a4[2]);
        sc2.push(D.langcolors[g3]);st2.push(D.lnames[g3]);}}
    Plotly.restyle(gd, {x:[sx2],y:[sy2],z:[sz2],'marker.color':[sc2],text:[st2]}, [3]);
  }
  ['lw_layer','lw_color','lw_cmin','lw_cmax','lw_wmin','lw_wmax','lw_lmin','lw_lmax','lw_lang'].forEach(function(id){
    var el=document.getElementById(id); el.addEventListener('input', apply); el.addEventListener('change', apply);
  });
  setTimeout(apply, 0);
})();
"""


def build_secret_manifold(acts_by_layer, count, k_thr, secret, layers, *, line=None, valid=None,
                          min_count=20, n_line_buckets=8, layer_slug=lambda L: L, default_layer=0,
                          group=None, group_names=None, group_title="Secret",
                          title="Mean-activation manifold (secret-count)"):
    """1x2 manifold for the secret-count process: joint (k x count) cloud + THREE marginal spines.

    Left: one centroid per (threshold k, count-so-far) cell (the (k,count) analogue of the linewrap
    (width,char) manifold), with a Secret selector (pooled / per-secret / overlay) and dual-handle
    filters on count / k / line-index. Right: the count-spine (only count varies), k-spine (only k
    varies) and SECRET-spine (one centroid per secret, averaged over count, k and lines under the
    same filters — shows how the 7 secrets are arranged, e.g. a selection simplex). Frozen pooled
    PCA basis per layer, exactly like build_wc_manifold (which is untouched).
    Returns (fig, post_script) or (None, None).
    """
    count = np.asarray(count)
    k_thr = np.asarray(k_thr)
    secret = np.asarray(secret).astype(int)
    # grouping axis G: the SECRET by default (scriptorium_secrets), or any per-position `group` (e.g.
    # LANGUAGE for scriptorium_secret_languages, so the secret-count manifold breaks out per language).
    grp = secret if group is None else np.asarray(group).astype(int)
    N = count.shape[0]
    m = np.ones(N, bool) if valid is None else np.asarray(valid)
    line = np.zeros(N, int) if line is None else np.asarray(line).astype(int)
    G = int(grp.max()) + 1
    lnames = list(group_names) if group_names else [f"s={g}" for g in range(G)]

    key = k_thr.astype(np.int64) * 100000 + count.astype(np.int64)
    kv = key[m]
    uniq, counts_ = np.unique(kv, return_counts=True)
    kept = counts_ >= min_count
    if int(kept.sum()) < 4:
        return None, None
    kept_keys = uniq[kept]
    M = len(kept_keys)
    cwl = (kept_keys // 100000).astype(float)   # threshold k  (the 'width' slot)
    ccl = (kept_keys % 100000).astype(float)    # count        (the 'char' slot)
    cpl = ccl / np.maximum(cwl, 1.0)
    pos_bin = np.full(N, -1, int)
    idx_in_uniq = np.searchsorted(kept_keys, key[m])
    idx_in_uniq = np.clip(idx_in_uniq, 0, M - 1)
    hit = kept_keys[idx_in_uniq] == key[m]
    tmp = np.full(int(m.sum()), -1, int)
    tmp[hit] = idx_in_uniq[hit]
    pos_bin[m] = tmp
    keep = pos_bin >= 0

    maxline = int(line[keep].max()) if keep.any() else 0
    B = max(1, min(int(n_line_buckets), maxline + 1))
    edges = [int(round(i * (maxline + 1) / B)) for i in range(B + 1)]
    edges[-1] = maxline + 1
    pos_lb = np.clip(np.searchsorted(edges, line, side="right") - 1, 0, B - 1)
    blabels = [f"{edges[b]}–{edges[b + 1] - 1}" for b in range(B)]

    def _scale(vals, name):
        v = np.asarray(vals, float)
        lo, hi = float(v.min()), float(v.max())
        t = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
        return list(sample_colorscale(name, t.tolist()))
    color_modes = {
        "Eric 2D: hue=count/k, light=k": list(eric_hsl(ccl, cwl, "c_over_w")),
        "count": _scale(ccl, "Turbo"),
        "counts to threshold": _scale(np.maximum(cwl - ccl, 0.0), "Hot"),
        "count/k progress": _scale(cpl, "Cividis"),
        "threshold k": _scale(cwl, "Plasma"),
    }
    mode_names = list(color_modes)
    cvals = sorted({int(x) for x in ccl})
    wvals = sorted({int(x) for x in cwl})
    cbins = [[i for i in range(M) if int(ccl[i]) == cv] for cv in cvals]
    wbins = [[i for i in range(M) if int(cwl[i]) == wv] for wv in wvals]
    ccolors = _scale(cvals, "Turbo")
    wcolors = _scale(wvals, "Plasma")

    layers = list(layers)
    nL = len(layers)
    default_layer = max(0, min(default_layer, nL - 1))
    kb, klb, klg = pos_bin[keep], pos_lb[keep], grp[keep]
    cells_np = []
    for L in layers:
        A = np.asarray(acts_by_layer[L])
        d = A.shape[1]
        binsum = np.zeros((M, d))
        bincnt = np.zeros(M)
        np.add.at(binsum, kb, A[keep])
        np.add.at(bincnt, kb, 1.0)
        cents = binsum / np.maximum(bincnt, 1.0)[:, None]
        pca = PCA(n_components=3).fit(cents)
        s = pca.transform(cents).std() + 1e-9
        proj = pca.transform(A) / s
        csum = np.zeros((M, B, G, 3))
        ccnt = np.zeros((M, B, G))
        np.add.at(csum, (kb, klb, klg), proj[keep])
        np.add.at(ccnt, (kb, klb, klg), 1.0)
        cells_np.append((csum, ccnt))
    cells = [{"sum": np.round(cs, 2).ravel().tolist(), "cnt": cn.astype(int).ravel().tolist()}
             for cs, cn in cells_np]

    def _agg(li, mlist, gsel=None):
        cs, cn = cells_np[li]
        gs = list(range(G)) if gsel is None else gsel
        ssum = cs[mlist][:, :, gs].sum(axis=(0, 1, 2))
        n = cn[mlist][:, :, gs].sum()
        return (ssum / n) if n > 0 else None

    li0 = default_layer
    jx, jy, jz, jcol, jcd = [], [], [], [], []
    for i in range(M):
        a = _agg(li0, [i])
        if a is not None:
            jx.append(a[0]); jy.append(a[1]); jz.append(a[2])
            jcol.append(color_modes[mode_names[0]][i]); jcd.append([cwl[i], ccl[i], cpl[i]])

    def _spine(groups):
        xs, ys, zs = [], [], []
        for g in groups:
            a = _agg(li0, g)
            xs.append(None if a is None else a[0]); ys.append(None if a is None else a[1]); zs.append(None if a is None else a[2])
        return xs, ys, zs
    cmx, cmy, cmz = _spine(cbins)
    wmx, wmy, wmz = _spine(wbins)
    smx, smy, smz = [], [], []
    for g in range(G):
        a = _agg(li0, list(range(M)), [g])
        smx.append(None if a is None else a[0]); smy.append(None if a is None else a[1]); smz.append(None if a is None else a[2])

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=["joint  (threshold k × count)",
                                        "marginals  (count · k · secret)"],
                        horizontal_spacing=0.03)
    fig.add_trace(go.Scatter3d(
        x=jx, y=jy, z=jz, mode="markers",
        marker=dict(size=4, color=jcol, showscale=False, line=dict(width=0.3, color="#555")),
        customdata=jcd, showlegend=False,
        hovertemplate="k=%{customdata[0]:.0f}<br>count=%{customdata[1]:.0f}<br>count/k=%{customdata[2]:.2f}<extra></extra>"),
        row=1, col=1)
    fig.add_trace(go.Scatter3d(
        x=cmx, y=cmy, z=cmz, mode="lines+markers",
        marker=dict(size=5, color=ccolors, showscale=False), line=dict(color="#aaa", width=2),
        text=[f"count={v}" for v in cvals], hovertemplate="%{text}<extra></extra>", showlegend=False),
        row=1, col=2)
    fig.add_trace(go.Scatter3d(
        x=wmx, y=wmy, z=wmz, mode="lines+markers",
        marker=dict(size=5, color=wcolors, showscale=False, symbol="diamond"),
        line=dict(color="#aaa", width=2, dash="dot"),
        text=[f"k={v}" for v in wvals], hovertemplate="%{text}<extra></extra>", showlegend=False),
        row=1, col=2)
    fig.add_trace(go.Scatter3d(
        x=smx, y=smy, z=smz, mode="markers",
        marker=dict(size=8, color=[LANGUAGE_COLORS[g % len(LANGUAGE_COLORS)] for g in range(G)],
                    symbol="square", line=dict(width=1, color="#222")),
        text=lnames, hovertemplate="%{text}<extra></extra>", showlegend=False),
        row=1, col=2)
    fig.update_layout(
        title=dict(text=title, font=TITLE_FONT, x=0.5, xanchor="center"),
        font=DEFAULT_FONT, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG, width=1500, height=780,
        margin=dict(l=0, r=10, t=130, b=0),
        scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3", aspectmode="data"),
        scene2=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3", aspectmode="data"))
    fig.add_annotation(text="hue: count/k progress · lightness: threshold k  ·  spines: count=circles, "
                            "k=diamonds, secret=squares",
                       showarrow=False, xref="paper", yref="paper", x=0.5, xanchor="center",
                       y=-0.02, yanchor="top", font=dict(size=11, color="#aaa"))

    D = {
        "names": [layer_slug(L) for L in layers], "default_layer": default_layer,
        "w": [int(x) for x in cwl], "c": [int(x) for x in ccl],
        "colors": color_modes, "modes": mode_names,
        "cmin": int(ccl.min()), "cmax": int(ccl.max()),
        "wmin": int(cwl.min()), "wmax": int(cwl.max()),
        "nbuckets": B, "blabels": blabels,
        "cvals": cvals, "cbins": cbins, "ccolors": ccolors,
        "wvals": wvals, "wbins": wbins, "wcolors": wcolors,
        "G": G, "lnames": lnames, "gtitle": group_title,
        "langcolors": [LANGUAGE_COLORS[g % len(LANGUAGE_COLORS)] for g in range(G)],
        "cells": cells,
    }
    post = _SECRET_MANIFOLD_JS.replace("__LWDATA__", json.dumps(D))
    return fig, post


__all__ = ["eric_hsl", "ERIC_NOTE", "feature_color_arrays", "build_wc_manifold",
           "build_secret_manifold", "build_pca_grid_filtered"]
