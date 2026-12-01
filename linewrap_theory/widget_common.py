# Shared pieces of the standalone widget builders in this directory.
#
# eric_color_js()   the JavaScript of Eric's 2-D progress × width colormap
#                   (hlsToRgb + ericColor), read from widgets/eric_color.js. Every builder injects it into its page instead of
#                   splicing it out of a previously built widget, so no build
#                   depends on another build's output. The Python reference is
#                   mss_core.eric_colors.
# inject_eric()     insert that JavaScript right after a marker comment inside a
#                   page's <script> (the builders' /*==XX-MATH-END==*/ markers).
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ERIC_COLOR_JS_PATH = os.path.join(HERE, "widgets", "eric_color.js")


def eric_color_js() -> str:
    """The colormap JavaScript, verbatim from eric_color.js (no trailing newline)."""
    with open(ERIC_COLOR_JS_PATH, encoding="utf-8") as f:
        js = f.read().rstrip("\n")
    assert "function ericColor(" in js and "function hlsToRgb(" in js, ERIC_COLOR_JS_PATH
    return js


def inject_eric(html: str, marker: str) -> str:
    """Return html with the colormap JavaScript inserted on the line after `marker`
    (which must occur exactly once)."""
    assert html.count(marker) == 1, f"marker {marker!r} must occur exactly once"
    return html.replace(marker, marker + "\n" + eric_color_js())
