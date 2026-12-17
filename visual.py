"""Format tampilan, ikon, kartu, serta grafik RFM."""
import math
import base64
import re
import numpy as np
import plotly.graph_objects as go
from segmentation import FEATURES

BLUE, TEAL, ORANGE, PINK = "#3764EC", "#0BAA97", "#F39F32", "#E75074"
PALETTE = [BLUE, ORANGE, TEAL, "#9166df", "#1c97ce", "#ac693f", "#879e42", "#ae52b8"]
PATHS = {
    "users": '<circle cx="9" cy="7" r="3.5"/><path d="M2 20v-2a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v2M16 4a3.5 3.5 0 0 1 0 6.5M18 13.5c3 1 4 2.5 4 6"/>',
    "bag": '<path d="M4 7h16l1 14H3L4 7ZM8 9V6a4 4 0 0 1 8 0v3"/>',
    "score": '<path d="M4 17 10 11l4 4 7-8M15 7h6v6"/>',
    "layers": '<path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4m10-4v4M3 10h18M8 14h1m3 0h1m3 0h1m-9 3h1m3 0h1"/>',
    "database": '<ellipse cx="12" cy="5.5" rx="8.5" ry="3.5"/><path d="M3.5 5.5v13a8.5 3.5 0 0 0 17 0v-13M3.5 12a8.5 3.5 0 0 0 17 0"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.5v.1"/>',
    "bulb": '<path d="M9 18c0-5-4-4-4-9a7 7 0 0 1 14 0c0 5-4 4-4 9H9ZM10 21h4"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "tree": '<rect x="9" y="2" width="6" height="5" rx="1"/><path d="M12 7v4M5 16v-5h14v5"/><rect x="2" y="16" width="6" height="5" rx="1"/><rect x="16" y="16" width="6" height="5" rx="1"/>',
    "dots": ''.join(f'<circle cx="{x}" cy="{y}" r="1.3"/>' for x, y in [(5,8),(9,4),(11,10),(6,14),(14,16),(18,10),(19,19)]),
}
LOGO = """<div class="logo"><svg width="36" height="36" viewBox="0 0 38 38" fill="none" aria-hidden="true">
<rect width="38" height="38" rx="11" fill="#305AEA"/>
<g fill="#fff"><circle cx="12" cy="25" r="3.3"/><circle cx="12" cy="15.8" r="3.3"/>
<circle cx="20.2" cy="20.4" r="3.3"/><circle cx="20.2" cy="11.2" r="3.3"/><circle cx="28" cy="16" r="2.6" fill="#98F2DB"/></g></svg>Ritel</div>"""


def svg_image(svg, alt=""):
    # Streamlit membersihkan SVG inline. Gambar lokal tidak memerlukan CDN.
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ')
    data = base64.b64encode(svg.encode()).decode()
    return f'<img alt="{alt}" src="data:image/svg+xml;base64,{data}">'


LOGO = re.sub(r"<svg.*?</svg>", lambda m: svg_image(m[0]), LOGO, flags=re.S)


def icon(name, size=20):
    ink = {"users": BLUE, "bag": "#009880", "score": "#8054dc", "layers": "#df8513",
           "dots": BLUE, "target": "#009880", "tree": "#8054dc", "bulb": BLUE}.get(name, "#667896")
    return svg_image(f'<svg aria-hidden="true" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{ink}" stroke-width="1.85" stroke-linecap="round" '
            f'stroke-linejoin="round">{PATHS[name]}</svg>')


def num(value, decimals=0):
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:,.{decimals}f}".translate(str.maketrans(".,", ",."))


def pct(count, total):
    return num(100 * count / total, 2) + "%"


def color(label):
    if label == -1:
        return PINK
    if label >= len(PALETTE):
        return f"hsl({label * 137 % 360},55%,38%)"
    return PALETTE[label]


def cluster(label):
    return "Noise (−1)" if label == -1 else f"Cluster {label}"


def dot(label):
    return f'<i class="dot" style="background:{color(label)}"></i>'


def metric(name, value, detail, symbol, tone):
    return f"""<div class="metric card"><div class="k-label">
      <span class="ico {tone}">{icon(symbol, 19)}</span>{name}</div>
      <div class="k-val">{value}</div><div class="k-detail">{detail}</div></div>"""


def ring(segments, n, name):
    # Jarak antarbusur mengecil untuk segmen yang sangat kecil.
    arcs, rows = [], []
    offset = 0
    for label, seg in segments.items():
        share = seg["n"] / n * 100
        gap = min(.47, share * .15) if len(segments) > 1 else 0
        arcs.append(f'<circle cx="100" cy="100" r="86" fill="none" stroke="{color(label)}" '
                    f'stroke-width="25" pathLength="100" stroke-dasharray="{share-gap} {100-share+gap}" '
                    f'stroke-dashoffset="{-offset-gap/2}" />')
        offset += share
        rows.append(f"""<div class="share-row"><span>{dot(label)}{cluster(label)}</span>
          <b>{num(seg['n'])}</b><span>{pct(seg['n'], n)}</span></div>""")
    graph = svg_image(f'<svg viewBox="0 0 200 200"><g transform="rotate(-90 100 100)">{"".join(arcs)}</g></svg>',
                      "Komposisi pelanggan per cluster")
    return f"""<div class="card composition"><div class="line-title"><h3>Komposisi segmen</h3>
        <span class="tag soft">{name}</span></div>
        <div class="ring">{graph}        <div><b>{num(n)}</b><span>Pelanggan</span></div></div>
        <div class="share-list">{''.join(rows)}</div></div>"""


AXIS = {"Recency": "Recency (hari)", "Frequency": "Frequency (transaksi)", "Monetary": "Monetary (£)"}
TICKS = {"Recency": [1, 2, 5, 10, 20, 50, 100, 200, 400], "Frequency": [1, 2, 5, 10, 20, 50, 100, 200],
         "Monetary": [5, 20, 100, 500, 2000, 10000, 50000, 250000]}


def axis(field, log):
    options = dict(title=dict(text=AXIS[field], font=dict(size=12, color="#435372")),
                   type="log" if log else "linear", gridcolor="#e8edf6", zeroline=False,
                   tickfont=dict(size=11, color="#60718e"), showline=False)
    if log:
        ticks = TICKS[field]
        options.update(tickvals=ticks, ticktext=[num(v) if v < 1000 else f"{v//1000}k" for v in ticks])
    return options


def scatter(raw, labels, segments, dim, axes, log):
    fig = go.Figure()
    three = dim == "3D"
    x, y = axes
    for label, seg in segments.items():
        sub = raw.loc[labels == label]
        marker = dict(color=color(label), size=3.1 if three else 6, opacity=.64 if label != -1 else .90,
                      line=dict(width=0), symbol="circle" if label != -1 else "x")
        if label == -1 and not three:
            marker["size"] = 7
        opts = dict(mode="markers", marker=marker, name=cluster(label),
                    customdata=np.column_stack([sub.index, sub.values]),
                    hovertemplate=("<b>Pelanggan #%{customdata[0]:.0f}</b> · "+cluster(label)
                                   +"<br>Recency · %{customdata[1]} hari"
                                   +"<br>Frequency · %{customdata[2]} transaksi"
                                   +"<br>Monetary · £%{customdata[3]:,.2f}<extra></extra>"))
        if three:
            fig.add_trace(go.Scatter3d(x=sub.Recency, y=sub.Frequency, z=sub.Monetary, **opts))
        else:
            fig.add_trace(go.Scatter(x=sub[x], y=sub[y], **opts))
    fig.update_layout(template="none", height=341 if not three else 440,
                      margin=dict(l=8, r=15, t=10, b=4), paper_bgcolor="white", plot_bgcolor="white",
                      separators=",.", font=dict(family="Arial, sans-serif", color="#4c5b78", size=12),
                      hoverlabel=dict(bgcolor="#152443", font_color="white", bordercolor="#152443"),
                      showlegend=True, legend=dict(orientation="h", x=.5, xanchor="center",
                                                  y=-.21 if not three else -.04, yanchor="top",
                                                  itemsizing="constant", font_size=12))
    if three:
        fig.update_layout(scene_aspectmode="cube", scene_camera_eye=dict(x=1.55, y=1.55, z=1.18))
        fig.update_layout(scene={k: dict(**axis(f, log), backgroundcolor="#f6f8fc", showbackground=True)
                                 for k, f in zip(["xaxis", "yaxis", "zaxis"], FEATURES)})
    else:
        fig.update_layout(xaxis=dict(**axis(x, log), automargin=True, title_standoff=10),
                          yaxis=dict(**axis(y, log), automargin=True, title_standoff=10))
    return fig
