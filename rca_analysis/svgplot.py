"""Dependency-free SVG charts (matplotlib is not installed on Ruche and nothing may be installed into p14).

line_chart(path, series, ...) and bar_chart(path, categories, groups, ...) write standalone SVG files that GitHub
renders inline in Markdown.
"""

import math
from html import escape

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#64748b", "#ca8a04"]


def _ticks(lo, hi, n=5):
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    out, v = [], start
    while v <= hi + 1e-9 * step:
        out.append(round(v, 10))
        v += step
    return out


def _fmt(v):
    if abs(v) >= 1000:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.0f}" if v == int(v) else f"{v:.1f}"
    return f"{v:.2g}"


class _Canvas:
    def __init__(self, w, h, title, xlabel, ylabel, x_range, y_range, margin=(60, 20, 40, 55)):
        self.w, self.h = w, h
        self.l, self.r, self.t, self.b = margin
        self.xt = _ticks(*x_range) if x_range else []
        self.yt = _ticks(*y_range)
        self.x0, self.x1 = (self.xt[0], self.xt[-1]) if self.xt else (0, 1)
        self.y0, self.y1 = self.yt[0], self.yt[-1]
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                      f'font-family="Helvetica,Arial,sans-serif" font-size="11">',
                      f'<rect width="{w}" height="{h}" fill="white"/>',
                      f'<text x="{w / 2}" y="16" text-anchor="middle" font-size="13" font-weight="bold">'
                      f'{escape(title)}</text>',
                      f'<text x="{w / 2}" y="{h - 6}" text-anchor="middle">{escape(xlabel)}</text>',
                      f'<text x="14" y="{h / 2}" text-anchor="middle" transform="rotate(-90 14 {h / 2})">'
                      f'{escape(ylabel)}</text>']
        for v in self.yt:
            y = self.Y(v)
            self.parts.append(f'<line x1="{self.l}" x2="{w - self.r}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e7eb"/>'
                              f'<text x="{self.l - 4}" y="{y + 4:.1f}" text-anchor="end">{_fmt(v)}</text>')
        for v in self.xt:
            x = self.X(v)
            self.parts.append(f'<text x="{x:.1f}" y="{h - self.b + 14}" text-anchor="middle">{_fmt(v)}</text>')
        self.parts.append(f'<rect x="{self.l}" y="{self.t}" width="{w - self.l - self.r}" '
                          f'height="{h - self.t - self.b}" fill="none" stroke="#9ca3af"/>')

    def X(self, v):
        return self.l + (v - self.x0) / (self.x1 - self.x0 or 1) * (self.w - self.l - self.r)

    def Y(self, v):
        return self.h - self.b - (v - self.y0) / (self.y1 - self.y0 or 1) * (self.h - self.t - self.b)

    def legend(self, items, x=None, y=None):
        x = self.l + 8 if x is None else x
        y = self.t + 12 if y is None else y
        for i, (name, color, dash) in enumerate(items):
            yy = y + 14 * i
            d = ' stroke-dasharray="5,3"' if dash else ""
            self.parts.append(f'<line x1="{x}" x2="{x + 18}" y1="{yy - 4}" y2="{yy - 4}" stroke="{color}" '
                              f'stroke-width="2"{d}/><text x="{x + 22}" y="{yy}">{escape(name)}</text>')

    def save(self, path):
        self.parts.append("</svg>")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts))


def line_chart(path, series, title="", xlabel="", ylabel="", w=640, h=380, bands=(), hlines=(), legend=True):
    """series: list of dict(name, x, y, color?, dash?, marker?); bands: dict(x, lo, hi, color); hlines: (y, label)."""
    xs = [v for s in series for v in s["x"]] + [v for b in bands for v in b["x"]]
    ys = [v for s in series for v in s["y"]] + [v for b in bands for v in list(b["lo"]) + list(b["hi"])]
    ys += [hl[0] for hl in hlines]
    ys = [v for v in ys if v is not None and math.isfinite(v)]
    c = _Canvas(w, h, title, xlabel, ylabel, (min(xs), max(xs)), (min(ys), max(ys)))
    for b in bands:
        pts = [(c.X(x), c.Y(v)) for x, v in zip(b["x"], b["hi"])] + \
              [(c.X(x), c.Y(v)) for x, v in reversed(list(zip(b["x"], b["lo"])))]
        c.parts.append(f'<polygon points="{" ".join(f"{a:.1f},{b_:.1f}" for a, b_ in pts)}" '
                       f'fill="{b.get("color", "#93c5fd")}" fill-opacity="0.35" stroke="none"/>')
    for yv, label in hlines:
        y = c.Y(yv)
        c.parts.append(f'<line x1="{c.l}" x2="{w - c.r}" y1="{y:.1f}" y2="{y:.1f}" stroke="#6b7280" '
                       f'stroke-dasharray="2,3"/><text x="{w - c.r - 4}" y="{y - 3:.1f}" text-anchor="end" '
                       f'fill="#6b7280">{escape(label)}</text>')
    items = []
    for i, s in enumerate(series):
        color = s.get("color", PALETTE[i % len(PALETTE)])
        pts = [(c.X(x), c.Y(y)) for x, y in zip(s["x"], s["y"]) if y is not None and math.isfinite(y)]
        d = ' stroke-dasharray="5,3"' if s.get("dash") else ""
        if s.get("marker"):
            c.parts += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="{color}"/>' for a, b in pts]
        if not s.get("marker_only"):
            c.parts.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" '
                           f'stroke="{color}" stroke-width="1.8"{d}/>')
        items.append((s["name"], color, s.get("dash")))
    if legend:
        c.legend(items)
    c.save(path)


def bar_chart(path, categories, groups, title="", ylabel="", w=680, h=380, hlines=(), errors=None, rotate=False):
    """categories: x labels; groups: list of (name, values) bars side by side; errors: list of (lo, hi) per group."""
    vals = [v for _, vs in groups for v in vs if v is not None] + [hl[0] for hl in hlines] + [0]
    if errors:
        vals += [v for e in errors if e for lo, hi in e for v in (lo, hi) if v is not None]
    bottom = 80 if rotate else 40
    c = _Canvas(w, h, title, "", ylabel, None, (min(vals), max(vals)), margin=(60, 20, 40, bottom))
    n, k = len(categories), len(groups)
    slot = (w - c.l - c.r) / max(n, 1)
    bw = slot * 0.8 / max(k, 1)
    for j, (name, vs) in enumerate(groups):
        color = PALETTE[j % len(PALETTE)]
        for i, v in enumerate(vs):
            if v is None:
                continue
            x = c.l + slot * i + slot * 0.1 + bw * j
            y0, y1 = c.Y(0), c.Y(v)
            c.parts.append(f'<rect x="{x:.1f}" y="{min(y0, y1):.1f}" width="{bw:.1f}" height="{abs(y1 - y0):.1f}" '
                           f'fill="{color}"><title>{escape(name)} {escape(categories[i])}: {v:.3g}</title></rect>')
            if errors and errors[j] and errors[j][i]:
                lo, hi = errors[j][i]
                xm = x + bw / 2
                c.parts.append(f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{c.Y(lo):.1f}" y2="{c.Y(hi):.1f}" '
                               f'stroke="black"/>')
    for i, cat in enumerate(categories):
        x = c.l + slot * (i + 0.5)
        if rotate:
            c.parts.append(f'<text x="{x:.1f}" y="{h - bottom + 12}" text-anchor="end" '
                           f'transform="rotate(-40 {x:.1f} {h - bottom + 12})">{escape(cat)}</text>')
        else:
            c.parts.append(f'<text x="{x:.1f}" y="{h - bottom + 14}" text-anchor="middle">{escape(cat)}</text>')
    for yv, label in hlines:
        y = c.Y(yv)
        c.parts.append(f'<line x1="{c.l}" x2="{w - c.r}" y1="{y:.1f}" y2="{y:.1f}" stroke="#111827" '
                       f'stroke-dasharray="4,3"/><text x="{w - c.r - 4}" y="{y - 3:.1f}" text-anchor="end">'
                       f'{escape(label)}</text>')
    if k > 1:
        c.legend([(name, PALETTE[j % len(PALETTE)], False) for j, (name, _) in enumerate(groups)],
                 x=w - c.r - 170)
    c.save(path)
