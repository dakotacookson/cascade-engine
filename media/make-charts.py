#!/usr/bin/env python3
"""Writes the README charts (light and dark SVG) from the measured results in docs/RESULTS.md.
Run from the repository root: python3 media/make-charts.py"""
import os

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6",
                  cascade="#257de0", stock="#f47230"),
    "dark":  dict(surface="#0d1117", text="#efefef", text2="#9c9c9c", grid="#2a2f36",
                  cascade="#338ced", stock="#e76624"),
}
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# decode tokens/s, 128 tokens, temperature 1, top-p 0.95, top-k 20; None = stock did not finish
CHARTS = {
    "chart-one-box": dict(
        title="One machine: 3080 Ti + 2x 3060 (36 GB)",
        sub="Decode speed, tokens/s, higher is better",
        rows=[
            ("Qwen4 35B-A3B", "~250K context", 49.2, 92.4),
            ("Qwen4 35B-A3B", "32K context", 74.7, 96.5),
            ("Qwen3.8 27B dense", "32K context", 37.5, 34.9),
            ("Qwen3.5 4B", "32K context", 75.9, 150.2),
            ("LFM3 2B", "32K context", 171.3, 318.8),
        ]),
    "chart-two-box": dict(
        title="Two machines over 1 GbE: aibox1 + aibox3 (72 GB)",
        sub="Decode speed, tokens/s, higher is better. Stock = llama.cpp RPC",
        rows=[
            ("Qwen4 35B-A3B", "512K context", None, 57.9),
            ("Qwen4 35B-A3B", "128K context", 26.2, 75.2),
            ("Qwen4 35B-A3B", "32K context", 37.7, 78.7),
            ("Qwen3.8 27B dense", "32K context", 21.7, 29.5),
            ("Qwen3.5 4B", "32K context", 47.4, 132.8),
            ("LFM3 2B", "32K context", 79.0, 242.3),
        ]),
}

W, LEFT, RIGHT, TOP = 860, 200, 70, 92
BAR, GAP, GROUP = 16, 2, 22


def bar(x0, y, w, h, r=4):
    """bar from the baseline x0, square there, rounded at the data end"""
    if w <= 0:
        return ""
    r = min(r, w, h / 2)
    x1 = x0 + w
    return (f'M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z')


def nice_max(v):
    for step in (25, 50, 100):
        top = step * -(-v // step)
        if top / step <= 8:
            return top, step
    return v, v / 4


def render(c, t):
    rows = c["rows"]
    vmax, step = nice_max(max(max(s or 0, k) for _, _, s, k in rows) * 1.08)
    plot_w = W - LEFT - RIGHT
    sx = lambda v: plot_w * v / vmax
    H = TOP + len(rows) * (2 * BAR + GAP + GROUP) + 34
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="{FONT}" role="img" aria-label="{c["title"]}: {c["sub"]}">',
         f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
         f'<text x="24" y="34" font-size="17" font-weight="600" fill="{t["text"]}">{c["title"]}</text>',
         f'<text x="24" y="56" font-size="13" fill="{t["text2"]}">{c["sub"]}</text>']
    # legend
    lx = 24
    for name, col in (("Cascade", t["cascade"]), ("stock llama.cpp", t["stock"])):
        o.append(f'<rect x="{lx}" y="68" width="12" height="12" rx="3" fill="{col}"/>')
        o.append(f'<text x="{lx + 18}" y="78.5" font-size="13" fill="{t["text"]}">{name}</text>')
        lx += 18 + 8 * len(name) + 24
    # gridlines and ticks
    y_end = H - 30
    v = 0
    while v <= vmax + 1e-9:
        x = LEFT + sx(v)
        o.append(f'<line x1="{x:.1f}" y1="{TOP - 4}" x2="{x:.1f}" y2="{y_end}" stroke="{t["grid"]}" stroke-width="1"/>')
        o.append(f'<text x="{x:.1f}" y="{y_end + 16}" font-size="11" text-anchor="middle" fill="{t["text2"]}">{v:g}</text>')
        v += step
    y = TOP
    for model, ctx, s, k in rows:
        mid = y + BAR + GAP / 2
        o.append(f'<text x="{LEFT - 12}" y="{mid - 3}" font-size="13" font-weight="600" text-anchor="end" fill="{t["text"]}">{model}</text>')
        o.append(f'<text x="{LEFT - 12}" y="{mid + 13}" font-size="12" text-anchor="end" fill="{t["text2"]}">{ctx}</text>')
        o.append(f'<path d="{bar(LEFT, y, sx(k), BAR)}" fill="{t["cascade"]}"/>')
        gain = f"  ({k / s:.1f}x)" if s else ""
        o.append(f'<text x="{LEFT + sx(k) + 6:.1f}" y="{y + 12.5}" font-size="12" font-weight="600" fill="{t["text"]}">{k:g}{gain}</text>')
        ys = y + BAR + GAP
        if s:
            o.append(f'<path d="{bar(LEFT, ys, sx(s), BAR)}" fill="{t["stock"]}"/>')
            o.append(f'<text x="{LEFT + sx(s) + 6:.1f}" y="{ys + 12.5}" font-size="12" fill="{t["text2"]}">{s:g}</text>')
        else:
            o.append(f'<text x="{LEFT + 6}" y="{ys + 12.5}" font-size="12" fill="{t["text2"]}">stock: no reply within 10 minutes at 256K</text>')
        y += 2 * BAR + GAP + GROUP
    o.append(f'<line x1="{LEFT}" y1="{TOP - 4}" x2="{LEFT}" y2="{y_end}" stroke="{t["text2"]}" stroke-width="1"/>')
    o.append('</svg>')
    return "\n".join(o) + "\n"


here = os.path.dirname(os.path.abspath(__file__))
for name, c in CHARTS.items():
    for theme, t in THEMES.items():
        with open(os.path.join(here, f"{name}-{theme}.svg"), "w") as f:
            f.write(render(c, t))
print("wrote", ", ".join(f"{n}-{th}.svg" for n in CHARTS for th in THEMES))
