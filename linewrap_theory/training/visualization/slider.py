"""Shared slider CSS and utilities for training step visualization.

This module provides the common CSS for sliders used across CEV
and belief regression visualizations.

Slider types:
- DUAL_SLIDER_CSS: Vertical dual-handle range slider (CEV)
- DISPLAY_CONTROLS_CSS: Horizontal controls for marker customization (belief regression)
"""

from __future__ import annotations


# Vertical dual-handle range slider CSS
# Styled with warm archival aesthetic (serif fonts, cream/warm colors)
# Positioned far right (-50px) to avoid colorbar overlap
DUAL_SLIDER_CSS = """
<style>
.step-slider-container {
  position: absolute;
  right: -50px;
  top: 100px;
  height: 65%;
  max-height: 400px;
  width: 70px;
  font-family: Georgia, 'Times New Roman', serif;
  display: flex;
  flex-direction: column;
  align-items: center;
}
.step-slider-title {
  position: absolute;
  right: -18px;
  top: 50%;
  transform: translateY(-50%);
  font-size: 13px;
  color: #333333;
  font-family: Georgia, 'Times New Roman', serif;
  writing-mode: vertical-rl;
  text-orientation: mixed;
  white-space: nowrap;
}
.step-slider-max-label, .step-slider-min-label {
  font-size: 11px;
  color: #666666;
  font-family: Georgia, 'Times New Roman', serif;
  text-align: center;
  min-width: 40px;
}
.step-slider-wrapper {
  position: relative;
  height: 100%;
  width: 34px;
  margin: 5px 0;
}
.step-slider-track {
  position: absolute;
  left: 50%;
  transform: translateX(-50%);
  top: 0;
  bottom: 0;
  width: 24px;
  background: #e8e4de;
  border-radius: 3px;
}
.step-slider-range {
  position: absolute;
  left: 50%;
  transform: translateX(-50%);
  width: 24px;
  background: linear-gradient(to top, #2e3a5f, #2d6a7a, #3a9a8c, #7dbf7d, #d4a84b);
  border-radius: 3px;
}
.step-slider-wrapper input[type="range"] {
  position: absolute;
  left: 0;
  width: 100%;
  height: 100%;
  -webkit-appearance: none;
  appearance: none;
  background: transparent;
  pointer-events: none;
  margin: 0;
  writing-mode: vertical-lr;
  direction: rtl;
}
.step-slider-wrapper input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 34px;
  height: 5px;
  background: #faf8f5;
  border: 1px solid #aaa;
  border-radius: 2px;
  cursor: ns-resize;
  pointer-events: auto;
  box-shadow: 0 1px 2px rgba(0,0,0,0.15);
}
.step-slider-wrapper input[type="range"]::-moz-range-thumb {
  width: 34px;
  height: 5px;
  background: #faf8f5;
  border: 1px solid #aaa;
  border-radius: 2px;
  cursor: ns-resize;
  pointer-events: auto;
  box-shadow: 0 1px 2px rgba(0,0,0,0.15);
}
.step-slider-wrapper input[type="range"]::-webkit-slider-runnable-track {
  width: 100%;
  height: 100%;
  background: transparent;
  border: none;
  cursor: pointer;
}
.step-slider-wrapper input[type="range"]::-moz-range-track {
  width: 2px;
  height: 100%;
  background: transparent;
  border: none;
  cursor: pointer;
}
.step-slider-wrapper input[type="range"]::-ms-track {
  width: 100%;
  height: 100%;
  background: transparent;
  border-color: transparent;
  color: transparent;
}
.step-slider-wrapper input[type="range"]::-ms-fill-lower,
.step-slider-wrapper input[type="range"]::-ms-fill-upper {
  background: transparent;
}
</style>
"""


# Display controls CSS for marker size/opacity sliders (belief regression)
# Positioned below the figure to avoid overlap with plots
DISPLAY_CONTROLS_CSS = """
<style>
.display-controls-container {
  position: relative;
  margin: 10px auto 0 auto;
  width: 320px;
  padding: 12px 16px;
  background: rgba(250, 248, 245, 0.95);
  border: 1px solid #ccc;
  border-radius: 4px;
  font-family: Georgia, 'Times New Roman', serif;
  box-shadow: 0 2px 6px rgba(0,0,0,0.1);
}
.display-controls-title {
  font-size: 13px;
  font-weight: bold;
  color: #333;
  margin-bottom: 10px;
  border-bottom: 1px solid #ddd;
  padding-bottom: 6px;
}
.display-control-row {
  display: flex;
  align-items: center;
  margin-bottom: 8px;
}
.display-control-row:last-child {
  margin-bottom: 0;
}
.display-control-label {
  font-size: 12px;
  color: #555;
  width: 70px;
  flex-shrink: 0;
}
.display-control-slider {
  flex: 1;
  margin: 0 10px;
  -webkit-appearance: none;
  appearance: none;
  height: 6px;
  background: linear-gradient(to right, #e8e4de, #3a9a8c);
  border-radius: 3px;
  outline: none;
}
.display-control-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 14px;
  height: 14px;
  background: #faf8f5;
  border: 2px solid #666;
  border-radius: 50%;
  cursor: pointer;
  box-shadow: 0 1px 3px rgba(0,0,0,0.2);
}
.display-control-slider::-moz-range-thumb {
  width: 14px;
  height: 14px;
  background: #faf8f5;
  border: 2px solid #666;
  border-radius: 50%;
  cursor: pointer;
  box-shadow: 0 1px 3px rgba(0,0,0,0.2);
}
.display-control-value {
  font-size: 11px;
  color: #666;
  width: 40px;
  text-align: right;
}
</style>
"""


def inject_slider_into_html(html_content: str, css: str, js: str) -> str:
    """Inject slider CSS and JS into HTML content.

    Args:
        html_content: Full HTML content from Plotly figure.to_html()
        css: CSS string to inject into <head>
        js: JavaScript string to inject before </body>

    Returns:
        Modified HTML content with slider CSS and JS injected
    """
    html_content = html_content.replace("</head>", css + "</head>")
    html_content = html_content.replace("</body>", js + "</body>")
    return html_content


__all__ = [
    "DUAL_SLIDER_CSS",
    "DISPLAY_CONTROLS_CSS",
    "inject_slider_into_html",
]
