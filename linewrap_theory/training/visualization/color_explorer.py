"""Interactive color scheme explorer for 6-state belief simplex.

Projects the 6D simplex onto a 2D hexagon and colors each point by its
belief-weighted color. Includes interactive color pickers so you can
design new color schemes in the browser.

Usage:
    from visualization.color_explorer import generate_color_explorer_html
    html = generate_color_explorer_html()
    open("color_explorer.html", "w").write(html)
"""

from __future__ import annotations

import math

import numpy as np


# Current color scheme (matches belief_simplex.py / pca_grid.py)
RED_BLUE: dict[int, tuple[int, int, int]] = {
    0: (255, 102, 102),  # light red
    1: (204, 0, 0),      # medium red
    2: (128, 0, 0),      # dark red
    3: (102, 102, 255),  # light blue
    4: (0, 0, 204),      # medium blue
    5: (0, 0, 128),      # dark blue
}


def _hexagon_vertices(n_states: int = 6) -> np.ndarray:
    """Regular polygon vertices for projecting the simplex to 2D.

    Returns array of shape [n_states, 2].
    """
    angles = [i * 2 * math.pi / n_states for i in range(n_states)]
    return np.array([(math.cos(a), math.sin(a)) for a in angles])


def simplex_to_hexagon(beliefs: np.ndarray) -> np.ndarray:
    """Project [n, 6] belief vectors onto 2D hexagon coordinates.

    Each pure state maps to a vertex of a regular hexagon.
    Mixed beliefs map to the interior via weighted average.

    Returns array of shape [n, 2].
    """
    vertices = _hexagon_vertices(beliefs.shape[1])
    return beliefs @ vertices


def sample_simplex(n_states: int = 6, n_samples: int = 20000, seed: int = 42) -> np.ndarray:
    """Sample uniformly from the n-dimensional simplex via Dirichlet(1,...,1).

    Returns array of shape [n_samples, n_states].
    """
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(n_states), size=n_samples)


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02x}{g:02x}{b:02x}"


def generate_color_explorer_html(
    n_samples: int = 5000,
    initial_scheme: dict[int, tuple[int, int, int]] | None = None,
    seed: int = 42,
) -> str:
    """Generate an interactive HTML color scheme explorer.

    Args:
        n_samples: Number of simplex samples to display.
        initial_scheme: Initial color scheme (state → RGB tuple). Defaults to RED_BLUE.
        seed: Random seed for sampling.

    Returns:
        Full HTML string that can be written to a file and opened in a browser.
    """
    if initial_scheme is None:
        initial_scheme = RED_BLUE

    beliefs = sample_simplex(n_states=6, n_samples=n_samples, seed=seed)
    xy = simplex_to_hexagon(beliefs)
    vertices = _hexagon_vertices(6)

    # Flatten beliefs for JS (row-major)
    beliefs_flat = beliefs.ravel().tolist()
    x_coords = xy[:, 0].tolist()
    y_coords = xy[:, 1].tolist()

    # Hexagon outline (close the polygon)
    hex_x = [float(vertices[i, 0]) for i in range(6)] + [float(vertices[0, 0])]
    hex_y = [float(vertices[i, 1]) for i in range(6)] + [float(vertices[0, 1])]

    # Vertex label positions (slightly outside the hexagon)
    label_scale = 1.15
    label_x = [float(vertices[i, 0] * label_scale) for i in range(6)]
    label_y = [float(vertices[i, 1] * label_scale) for i in range(6)]

    initial_hex_colors = [_rgb_to_hex(*initial_scheme[i]) for i in range(6)]
    initial_rgb = [list(initial_scheme[i]) for i in range(6)]

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Simplex Color Scheme Explorer</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
body {{
    font-family: Georgia, 'Times New Roman', serif;
    background: #faf8f5;
    margin: 0;
    padding: 20px;
    color: #333;
}}
h1 {{
    text-align: center;
    font-size: 22px;
    margin-bottom: 5px;
}}
.subtitle {{
    text-align: center;
    font-size: 13px;
    color: #666;
    margin-bottom: 20px;
}}
#plot {{
    width: 800px;
    height: 700px;
    margin: 0 auto;
}}
.controls {{
    display: flex;
    justify-content: center;
    gap: 20px;
    margin: 20px auto;
    flex-wrap: wrap;
    max-width: 800px;
}}
.color-picker-group {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
}}
.color-picker-group label {{
    font-size: 12px;
    color: #555;
}}
.color-picker-group input[type="color"] {{
    width: 50px;
    height: 35px;
    border: 1px solid #ccc;
    border-radius: 4px;
    cursor: pointer;
    padding: 2px;
}}
.actions {{
    display: flex;
    justify-content: center;
    gap: 12px;
    margin-top: 15px;
}}
.actions button {{
    font-family: Georgia, 'Times New Roman', serif;
    font-size: 13px;
    padding: 8px 16px;
    border: 1px solid #999;
    border-radius: 4px;
    background: #faf8f5;
    cursor: pointer;
    color: #333;
}}
.actions button:hover {{
    background: #eee;
}}
#output {{
    text-align: center;
    font-size: 12px;
    color: #666;
    margin-top: 10px;
    min-height: 18px;
}}
</style>
</head>
<body>

<h1>Simplex Color Scheme Explorer</h1>
<div class="subtitle">6D belief simplex projected onto a hexagon. Pick colors for each pure state.</div>

<div id="plot"></div>

<div class="controls">
    <div class="color-picker-group">
        <label>State 0</label>
        <input type="color" id="color0" value="{initial_hex_colors[0]}">
    </div>
    <div class="color-picker-group">
        <label>State 1</label>
        <input type="color" id="color1" value="{initial_hex_colors[1]}">
    </div>
    <div class="color-picker-group">
        <label>State 2</label>
        <input type="color" id="color2" value="{initial_hex_colors[2]}">
    </div>
    <div class="color-picker-group">
        <label>State 3</label>
        <input type="color" id="color3" value="{initial_hex_colors[3]}">
    </div>
    <div class="color-picker-group">
        <label>State 4</label>
        <input type="color" id="color4" value="{initial_hex_colors[4]}">
    </div>
    <div class="color-picker-group">
        <label>State 5</label>
        <input type="color" id="color5" value="{initial_hex_colors[5]}">
    </div>
</div>

<div class="actions">
    <button id="copyBtn">Copy as Python dict</button>
    <button id="resetBtn">Reset to default</button>
</div>
<div id="output"></div>

<script>
(function() {{
    var N = {n_samples};
    var beliefs = {beliefs_flat};
    var xCoords = {x_coords};
    var yCoords = {y_coords};
    var hexX = {hex_x};
    var hexY = {hex_y};
    var labelX = {label_x};
    var labelY = {label_y};
    var defaultColors = {initial_rgb};

    var stateColors = defaultColors.map(function(c) {{ return c.slice(); }});

    function hexToRgb(hex) {{
        var r = parseInt(hex.slice(1, 3), 16);
        var g = parseInt(hex.slice(3, 5), 16);
        var b = parseInt(hex.slice(5, 7), 16);
        return [r, g, b];
    }}

    function rgbToHex(r, g, b) {{
        return '#' + [r, g, b].map(function(c) {{
            return ('0' + Math.round(c).toString(16)).slice(-2);
        }}).join('');
    }}

    function computeColors() {{
        var colors = new Array(N);
        for (var i = 0; i < N; i++) {{
            var r = 0, g = 0, b = 0;
            var base = i * 6;
            for (var j = 0; j < 6; j++) {{
                var w = beliefs[base + j];
                r += w * stateColors[j][0];
                g += w * stateColors[j][1];
                b += w * stateColors[j][2];
            }}
            colors[i] = 'rgb(' + Math.round(r) + ',' + Math.round(g) + ',' + Math.round(b) + ')';
        }}
        return colors;
    }}

    var initialColors = computeColors();

    // Scatter trace for simplex samples
    var scatterTrace = {{
        x: xCoords,
        y: yCoords,
        mode: 'markers',
        type: 'scatter',
        marker: {{
            size: 3,
            color: initialColors,
            opacity: 0.8,
        }},
        hoverinfo: 'skip',
        showlegend: false,
    }};

    // Hexagon outline
    var hexTrace = {{
        x: hexX,
        y: hexY,
        mode: 'lines',
        type: 'scatter',
        line: {{ color: '#999', width: 1.5, dash: 'dot' }},
        hoverinfo: 'skip',
        showlegend: false,
    }};

    // Vertex labels
    var labelTrace = {{
        x: labelX,
        y: labelY,
        mode: 'text',
        type: 'scatter',
        text: ['State 0', 'State 1', 'State 2', 'State 3', 'State 4', 'State 5'],
        textfont: {{ family: 'Georgia, serif', size: 12, color: '#333' }},
        hoverinfo: 'skip',
        showlegend: false,
    }};

    // Vertex marker dots (colored by current scheme)
    var vertexColors = stateColors.map(function(c) {{
        return 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
    }});
    var vertexTrace = {{
        x: labelX,
        y: labelY,
        mode: 'markers',
        type: 'scatter',
        marker: {{
            size: 14,
            color: vertexColors,
            line: {{ color: '#333', width: 1 }},
        }},
        hoverinfo: 'skip',
        showlegend: false,
    }};

    var layout = {{
        xaxis: {{
            range: [-1.4, 1.4],
            showgrid: false,
            zeroline: false,
            showticklabels: false,
            scaleanchor: 'y',
        }},
        yaxis: {{
            range: [-1.4, 1.4],
            showgrid: false,
            zeroline: false,
            showticklabels: false,
        }},
        plot_bgcolor: '#faf8f5',
        paper_bgcolor: '#faf8f5',
        margin: {{ l: 20, r: 20, t: 20, b: 20 }},
        hovermode: false,
    }};

    var plotEl = document.getElementById('plot');
    Plotly.newPlot(plotEl, [scatterTrace, hexTrace, vertexTrace, labelTrace], layout, {{
        displayModeBar: false,
        staticPlot: false,
    }});

    var pendingUpdate = false;
    function scheduleUpdate() {{
        if (!pendingUpdate) {{
            pendingUpdate = true;
            requestAnimationFrame(function() {{
                var colors = computeColors();
                var vertexColors = stateColors.map(function(c) {{
                    return 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
                }});
                Plotly.restyle(plotEl, {{'marker.color': [colors, null, vertexColors]}}, [0, 1, 2]);
                pendingUpdate = false;
            }});
        }}
    }}

    // Wire up color pickers
    for (var i = 0; i < 6; i++) {{
        (function(idx) {{
            var picker = document.getElementById('color' + idx);
            picker.addEventListener('input', function() {{
                stateColors[idx] = hexToRgb(this.value);
                scheduleUpdate();
            }});
        }})(i);
    }}

    // Copy button
    document.getElementById('copyBtn').addEventListener('click', function() {{
        var lines = ['{{'];
        for (var i = 0; i < 6; i++) {{
            var c = stateColors[i];
            lines.push('    ' + i + ': (' + c[0] + ', ' + c[1] + ', ' + c[2] + '),' + (i < 5 ? '' : ''));
        }}
        lines.push('}}');
        var text = lines.join('\\n');
        navigator.clipboard.writeText(text).then(function() {{
            document.getElementById('output').textContent = 'Copied to clipboard!';
            setTimeout(function() {{ document.getElementById('output').textContent = ''; }}, 2000);
        }}, function() {{
            document.getElementById('output').textContent = text;
        }});
    }});

    // Reset button
    document.getElementById('resetBtn').addEventListener('click', function() {{
        for (var i = 0; i < 6; i++) {{
            stateColors[i] = defaultColors[i].slice();
            document.getElementById('color' + i).value = rgbToHex(
                defaultColors[i][0], defaultColors[i][1], defaultColors[i][2]
            );
        }}
        scheduleUpdate();
    }});
}})();
</script>
</body>
</html>"""


__all__ = [
    "RED_BLUE",
    "simplex_to_hexagon",
    "sample_simplex",
    "generate_color_explorer_html",
]
