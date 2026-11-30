# Still images for the blog index: textless renders of the joint (character count x document
# width) centroid cloud of gemma-2-9b on prose, alone and beside the period-8 structure of
# the hex character count centroids.
#
# Blog figures:
#   figures/sq_joint_L11_e30a-60.png   square: the layer-11 prose cloud, elevation 30,
#                                      azimuth -60
#   figures/ls_joint_L11_hex_L14.png   16:9: the layer-11 prose cloud (elevation 18,
#                                      azimuth -20) beside the layer-14 hex panel
#
# Prose cloud: per-layer PCA(3) (randomized solver, random_state 0) on the 11,366 prose
# centroids, each PC sign-flipped where needed to correlate positively with the same PC of
# the previous layer (the chain starts at layer 0), then the layer divided by its largest
# absolute coordinate. Colours: hue = (1 - min(c / W, 1)) x 240 degrees, lightness
# 0.75 -> 0.30 with increasing width, saturation 0.8. A grey copy of the cloud is drawn
# flattened onto a floor below it.
#
# Hex panel: count-only hex centroids for counts 11-80, each the cell_n-weighted mean over
# widths of the hex (count, width) centroids at that count, mean-centred over the 70 counts.
# The horizontal and vertical axes are an orthonormal basis of the plane spanned by the
# least-squares fit of cos(2 pi c / 8) and sin(2 pi c / 8) to these centroids. The depth axis
# is the minimum-norm least-squares direction that reads out the count from the centroids
# after the three prose PCs of that layer and the plane have been projected out. The plane
# coordinates are divided by their largest absolute value, the depth coordinate by its own.
# The panel is drawn in orthographic projection facing the plane (elevation 8, azimuth -90),
# points coloured by count (hue 240 -> 0 degrees) and joined by a line in count order.
#
# Inputs:
#   data/centroids_gemma-2-9b.npz        from harvest_width_count.py
#   data/centroids_hex_gemma-2-9b.npz    from harvest_width_count_hex.py
# Outputs: the two PNGs above.
#
# Usage (from the repo root): uv run joint_centroids/make_stills.py
# CPU only. Loads both 6.8 GB centroid arrays into memory (about 14 GB); about 2 minutes.

import colorsys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from tqdm import tqdm

STEM = "gemma-2-9b"
HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
JOINT_LAYERS = [11]
HEX_LAYERS = [14]
SIDE_CMIN, SIDE_CMAX = 11, 80
Z_SHADOW = -1.3
DPI = 200

prose = np.load(HERE / "data" / f"centroids_{STEM}.npz")
hexd = np.load(HERE / "data" / f"centroids_hex_{STEM}.npz")
counts = prose["cell_counts"]
widths = prose["cell_widths"]
hex_n = hexd["cell_n"]
prose_centroids = prose["centroids"]  # extract from the npz once (~7 GB each)
hex_centroids = hexd["centroids"]

# colors: standard c/W hue x width lightness (joint), hue-by-count (hex sides)
w_min, w_max = widths.min(), widths.max()
joint_colors = np.empty((len(counts), 3))
for i, (c, w) in enumerate(zip(counts, widths)):
    hue = (1 - min(c / w, 1.0)) * 240 / 360
    light = 0.75 - 0.45 * (w - w_min) / (w_max - w_min)
    joint_colors[i] = colorsys.hls_to_rgb(hue, light, 0.80)
side_counts = np.arange(SIDE_CMIN, SIDE_CMAX + 1)
side_colors = np.array([
    colorsys.hls_to_rgb((1 - (c - SIDE_CMIN) / (SIDE_CMAX - SIDE_CMIN)) * 240 / 360, 0.45, 0.80)
    for c in side_counts
])

# joint projections (sign-alignment chain from layer 0) and prose bases
max_layer = max(JOINT_LAYERS + HEX_LAYERS)
joint_proj, prose_bases, prose_means = {}, {}, {}
prev = None
for l in tqdm(range(max_layer + 1), desc="Prose PCA per layer"):
    pca = PCA(n_components=3, svd_solver="randomized", random_state=0)
    proj = pca.fit_transform(prose_centroids[l].astype(np.float64))
    flips = np.ones(3)
    if prev is not None:
        flips = np.where((proj * prev).sum(axis=0) < 0, -1.0, 1.0)
    prev = proj * flips
    joint_proj[l] = prev / np.abs(prev).max()
    prose_bases[l] = pca.components_.astype(np.float64) * flips[:, None]

# hex period-8 coordinates per layer: (cos, depth, sin), plane/depth normalized
t = side_counts.astype(float)
hex_xyz = {}
for l in HEX_LAYERS:
    cc = np.empty((len(side_counts), hex_centroids.shape[2]))
    for j, c in enumerate(side_counts):
        m = counts == c
        cc[j] = (hex_centroids[l][m].astype(np.float64) * hex_n[m][:, None]).sum(0) / hex_n[m].sum()
    Xc = cc - cc.mean(axis=0, keepdims=True)
    A = np.stack([np.cos(2 * np.pi * t / 8), np.sin(2 * np.pi * t / 8)], axis=1)
    B, *_ = np.linalg.lstsq(A, Xc, rcond=None)
    plane = np.linalg.qr(B.T)[0].T
    Q, _ = np.linalg.qr(np.concatenate([prose_bases[l], plane], axis=0).T)
    Xc_perp = Xc - (Xc @ Q) @ Q.T
    w_dir, *_ = np.linalg.lstsq(Xc_perp, t - t.mean(), rcond=None)
    w_dir /= np.linalg.norm(w_dir)
    xyz = np.stack([Xc @ plane[0], Xc @ w_dir, Xc @ plane[1]], axis=1)
    xyz[:, [0, 2]] /= np.abs(xyz[:, [0, 2]]).max()
    xyz[:, 1] /= np.abs(xyz[:, 1]).max()
    hex_xyz[l] = xyz


def draw_joint(ax, l, elev, azim, zoom):
    p = joint_proj[l]
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_zlim(Z_SHADOW, 1.05)
    ax.set_box_aspect((1, 1, 0.9), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.scatter(p[:, 0], p[:, 1], np.full(len(p), Z_SHADOW), s=2, c="0.45",
               alpha=0.16, linewidths=0, depthshade=False)
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=2, c=joint_colors, alpha=0.65,
               linewidths=0, depthshade=False)


def draw_hex(ax, l, zoom):
    p = hex_xyz[l]
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_zlim(Z_SHADOW, 1.05)
    ax.set_box_aspect((1, 1, 0.9), zoom=zoom)
    ax.view_init(elev=8, azim=-90)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    ax.scatter(p[:, 0], p[:, 1], np.full(len(p), Z_SHADOW), s=24, c="0.45",
               alpha=0.3, linewidths=0, depthshade=False)
    ax.plot(p[:, 0], p[:, 1], p[:, 2], c="0.75", lw=1.0, zorder=1)
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=26, c=side_colors, alpha=0.9,
               linewidths=0, depthshade=False)


def save_tight(fig, path, aspect):
    """Save, then auto-crop to the content bounding box (+4% margin) and pad
    with white to the requested aspect ratio, so shadows are never clipped and
    the composition is tight regardless of view angle."""
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=DPI)
    im = plt.imread(tmp)[:, :, :3]
    tmp.unlink()
    mask = (im < 0.98).any(axis=2)
    ys, xs = np.where(mask)
    m = round(0.04 * max(xs.max() - xs.min(), ys.max() - ys.min()))
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m, im.shape[1])
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m, im.shape[0])
    crop = im[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    W, H = (round(h * aspect), h) if w / h < aspect else (w, round(w / aspect))
    out = np.ones((H, W, 3), dtype=crop.dtype)
    oy, ox = (H - h) // 2, (W - w) // 2
    out[oy:oy + h, ox:ox + w] = crop
    plt.imsave(path, out)


# ---- squares: one tight cloud each ----
SQUARES = [("sq_joint_L11_e30a-60", ("joint", 11, 30, -60))]
for name, spec in tqdm(SQUARES, desc="Squares"):
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_position([0, 0, 1, 1])
    if spec[0] == "joint":
        draw_joint(ax, spec[1], spec[2], spec[3], zoom=1.2)
    else:
        draw_hex(ax, spec[1], zoom=1.2)
    save_tight(fig, FIGURES / f"{name}.png", aspect=1.0)
    plt.close(fig)

# ---- landscapes (16:9) ----
LANDSCAPES = [
    ("ls_joint_L11_hex_L14", [("joint", 11, 18, -20), ("hex", 14)]),
]
# Landscapes are composed from per-panel renders: each panel is cropped to its
# own content, panels are joined with a small gutter (so they sit close
# together), and the result is padded with white to exactly 16:9, the aspect
# ratio of the box in which the blog index shows the image.
import io
from PIL import Image

def panel_image(spec):
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_position([0, 0, 1, 1])
    if spec[0] == "joint":
        draw_joint(ax, spec[1], spec[2], spec[3], zoom=1.2)
    else:
        draw_hex(ax, spec[1], zoom=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI)
    plt.close(fig)
    buf.seek(0)
    im = np.asarray(Image.open(buf).convert("RGB"))
    mask = (im < 250).any(axis=2)
    ys, xs = np.where(mask)
    m = round(0.02 * max(xs.max() - xs.min(), ys.max() - ys.min()))
    return Image.fromarray(im[max(ys.min() - m, 0):ys.max() + m,
                              max(xs.min() - m, 0):xs.max() + m])

for name, panels in tqdm(LANDSCAPES, desc="Landscapes"):
    ims = [panel_image(spec) for spec in panels]
    h = min(im.height for im in ims)
    ims = [im.resize((round(im.width * h / im.height), h), Image.LANCZOS) for im in ims]
    gap = round(0.05 * h)
    w = sum(im.width for im in ims) + gap * (len(ims) - 1)
    W, H = (round(h * 16 / 9), h) if w / h < 16 / 9 else (w, round(w * 9 / 16))
    sheet = Image.new("RGB", (W, H), "white")
    x = (W - w) // 2
    for im in ims:
        sheet.paste(im, (x, (H - im.height) // 2))
        x += im.width + gap
    sheet.save(FIGURES / f"{name}.png")

print(f"wrote {len(SQUARES)} squares + {len(LANDSCAPES)} landscapes into {FIGURES}")
