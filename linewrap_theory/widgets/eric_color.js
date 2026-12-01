// eric_color.js — the 2-D progress × width colormap used by every line-wrap
// widget (hue = progress along the line, lightness = width). This file is the
// ONE JavaScript source; builders inject it with widget_common.eric_color_js()
// and test_eric_color.py checks it against the Python reference
// mss_core.eric_colors string-for-string (floor parity included).
function hlsToRgb(h, l, s) {
  if (s === 0) return [l, l, l];
  const m2 = l <= 0.5 ? l * (1 + s) : l + s - l * s;
  const m1 = 2 * l - m2;
  function v(hue) {
    // CPython float mod exactly: fmod keeps positive values untouched at
    // full precision (adding 1 first would drop the last mantissa bit)
    hue = hue % 1;
    if (hue < 0) hue += 1;
    if (hue < 1 / 6) return m1 + (m2 - m1) * hue * 6;
    if (hue < 0.5) return m2;
    if (hue < 2 / 3) return m1 + (m2 - m1) * (2 / 3 - hue) * 6;
    return m1;
  }
  return [v(h + 1 / 3), v(h), v(h - 1 / 3)];
}
function ericColor(frac, wval, w0, w1) {
  const f = Math.min(Math.max(frac, 0), 1);
  const hue = (1 - f) * 240 / 360;
  const wf = Math.min(Math.max((wval - w0) / Math.max(w1 - w0, 1e-9), 0), 1);
  const rgb = hlsToRgb(hue, (75 - 45 * wf) / 100, 0.80);
  // Math.floor, not round: the Python reference colormap (mss_core
  // eric_colors) truncates via int(255*r) — parity must be exact
  return "rgb(" + Math.floor(255 * rgb[0]) + "," + Math.floor(255 * rgb[1]) + "," + Math.floor(255 * rgb[2]) + ")";
}
