# Hero video: the joint (character count x document width) centroids of gemma-2-9b in their
# top three principal components, swept over the 42 layers at a fixed camera angle
# (elevation 18, azimuth -20), with a slider along the bottom that marks the current layer.
#
# Blog figure: figures/joint_width_char_sweep_e18_a-20_slider.mp4
#
# Per layer: PCA(3) (randomized solver, random_state 0) fit on the 11,366 centroids, each PC
# sign-flipped where needed to correlate positively with the same PC of the previous layer,
# then the whole layer divided by its largest absolute coordinate. Scale is therefore not
# comparable between layers. Colours: hue = (1 - min(c / W, 1)) x 240 degrees (blue at the
# start of the line, red at the end), lightness 0.75 -> 0.30 with increasing width,
# saturation 0.8. A grey copy of the cloud is drawn flattened onto a floor below it.
#
# Frames: each layer is held for a number of frames (10 for layers 9-15, 1 for the other
# layers, 6 for the first layer and 15 for the last). The frames between two layers are
# linear interpolations of the two layers' projections with a smoothstep weight (15 frames
# between the layers 9-15, 2 elsewhere); they are not data. 284 frames at 30 fps, 9.5 s,
# encoded by ffmpeg as H.264 at CRF 28.
#
# Inputs:
#   data/centroids_gemma-2-9b.npz    from harvest_width_count.py
#   fonts/STIXTwoText.ttf            font of the "Layer N" label
#   the ffmpeg binary on PATH
# Output:
#   figures/joint_width_char_sweep_e18_a-20_slider.mp4
#
# Usage (from the repo root): uv run joint_centroids/make_hero_video.py
# CPU only. Loads the 6.8 GB centroid array into memory; about 2 minutes.

import colorsys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.animation import FFMpegWriter
from sklearn.decomposition import PCA
from tqdm import tqdm

STEM = "gemma-2-9b"
HERE = Path(__file__).resolve().parent
FPS = 30
ELEV, AZIM = 18, -20
FOCUS_LO, FOCUS_HI = 9, 15    # dwell on these layers
HOLD_FOCUS, INTERP_FOCUS = 10, 15
HOLD_FAST, INTERP_FAST = 1, 2
HOLD_FIRST, HOLD_LAST = 6, 15
SLIDER_X0, SLIDER_X1, SLIDER_Y = 0.08, 0.92, 0.055

font_manager.fontManager.addfont(HERE / "fonts" / "STIXTwoText.ttf")
plt.rcParams["font.family"] = "STIX Two Text"

d = np.load(HERE / "data" / f"centroids_{STEM}.npz")
centroids = d["centroids"]          # (n_layers, n_cells, d_model)
counts = d["cell_counts"]
widths = d["cell_widths"]
n_layers = centroids.shape[0]

# c/W hue x W lightness colormap
w_min, w_max = widths.min(), widths.max()
colors = np.empty((len(counts), 3))
for i, (c, w) in enumerate(zip(counts, widths)):
    hue = (1 - min(c / w, 1.0)) * 240 / 360
    light = 0.75 - 0.45 * (w - w_min) / (w_max - w_min)
    colors[i] = colorsys.hls_to_rgb(hue, light, 0.80)

# per-layer PCA(3), sign-aligned across layers, normalized to max |coord| = 1
projections = []
prev = None
for l in tqdm(range(n_layers), desc="PCA per layer"):
    pca = PCA(n_components=3, svd_solver="randomized", random_state=0)
    proj = pca.fit_transform(centroids[l].astype(np.float64))
    if prev is not None:
        proj *= np.where((proj * prev).sum(axis=0) < 0, -1.0, 1.0)
    prev = proj
    projections.append(proj / np.abs(proj).max())

# frame schedule: (proj, label, fractional layer position for the slider)
frames = []
for l in range(n_layers):
    in_focus = FOCUS_LO <= l <= FOCUS_HI
    hold = HOLD_FIRST if l == 0 else HOLD_LAST if l == n_layers - 1 else \
        HOLD_FOCUS if in_focus else HOLD_FAST
    frames += [(projections[l], f"Layer {l}", float(l))] * hold
    if l < n_layers - 1:
        interp = INTERP_FOCUS if (FOCUS_LO <= l < FOCUS_HI) else INTERP_FAST
        for k in range(1, interp + 1):
            t = k / (interp + 1)
            t = t * t * (3 - 2 * t)  # smoothstep
            frames.append(((1 - t) * projections[l] + t * projections[l + 1],
                           f"Layer {l if t < 0.5 else l + 1}", l + t))

# ---- figure: 3D axes raised to clear the slider strip along the bottom ----
Z_SHADOW = -1.3
fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(111, projection="3d")
ax.set_position([0, 0.09, 1, 0.91])
ax.set_xlim(-1.05, 1.05)
ax.set_ylim(-1.05, 1.05)
ax.set_zlim(Z_SHADOW, 1.05)
ax.set_box_aspect((1, 1, 0.9), zoom=1.3)
ax.view_init(elev=ELEV, azim=AZIM)
ax.set_axis_off()

p0 = projections[0]
shadow = ax.scatter(p0[:, 0], p0[:, 1], np.full(len(p0), Z_SHADOW), s=2, c="0.45",
                    alpha=0.16, linewidths=0, depthshade=False)
cloud = ax.scatter(p0[:, 0], p0[:, 1], p0[:, 2], s=2, c=colors, alpha=0.65,
                   linewidths=0, depthshade=False)

# slider: track + one tick per layer + moving circle with the label above it
layer_x = SLIDER_X0 + (SLIDER_X1 - SLIDER_X0) * np.arange(n_layers) / (n_layers - 1)
fig.add_artist(plt.Line2D([SLIDER_X0, SLIDER_X1], [SLIDER_Y, SLIDER_Y],
                          transform=fig.transFigure, color="0.6", lw=1))
for x in layer_x:
    fig.add_artist(plt.Line2D([x, x], [SLIDER_Y - 0.007, SLIDER_Y + 0.007],
                              transform=fig.transFigure, color="0.7", lw=0.8))
knob = plt.Line2D([layer_x[0]], [SLIDER_Y], transform=fig.transFigure,
                  marker="o", markersize=8, markerfacecolor="white",
                  markeredgecolor="black", markeredgewidth=1.2, lw=0)
fig.add_artist(knob)
label = fig.text(layer_x[0], SLIDER_Y + 0.022, "Layer 0", ha="center", fontsize=11)

out_path = HERE / "figures" / "joint_width_char_sweep_e18_a-20_slider.mp4"
writer = FFMpegWriter(fps=FPS, extra_args=["-crf", "28", "-preset", "slow",
                                           "-pix_fmt", "yuv420p"])
with writer.saving(fig, out_path, dpi=220):
    for proj, text, frac in tqdm(frames, desc="Rendering frames"):
        shadow._offsets3d = (proj[:, 0], proj[:, 1], np.full(len(proj), Z_SHADOW))
        cloud._offsets3d = (proj[:, 0], proj[:, 1], proj[:, 2])
        x = SLIDER_X0 + (SLIDER_X1 - SLIDER_X0) * frac / (n_layers - 1)
        knob.set_xdata([x])
        label.set_position((x, SLIDER_Y + 0.022))
        label.set_text(text)
        writer.grab_frame()
plt.close(fig)
print(f"wrote {out_path.name} ({len(frames)} frames, {len(frames)/FPS:.1f} s)")
