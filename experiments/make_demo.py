"""Render the demo animation from a recorded RL episode.

Reads ``receipts/rl/demo_episodes.json`` (written by ``rl_shield.py``: the
same training episode of the same seed, learned without and with the shield)
and writes ``docs/assets/haud-demo.svg``: two grids side by side, the agent
moving step by step, hazard entries marked in red on the left, actions the
shield blocked marked in amber on the right. Nothing is drawn by hand: every
position and event comes from the receipt. SMIL animation, no scripts, so it
plays where SVG images are shown (including GitHub READMEs).

    python experiments/make_demo.py            # write the SVG
    python experiments/make_demo.py --check    # fail if the committed SVG is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "receipts" / "rl" / "demo_episodes.json"
DST = ROOT / "docs" / "assets" / "haud-demo.svg"

CELL, PAD, TOP, GAP = 34, 24, 74, 56
STEP_S, HOLD_S = 0.22, 2.5
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
AGENT, GOAL, HAZARD, BLOCK = "#257de0", "#0aac23", "#dc3c3d", "#fbb315"
DIRS = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0)}


def fmt(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".")


class Panel:
    def __init__(self, x0, n, title, steps, total):
        self.x0, self.n, self.title, self.steps, self.total = x0, n, title, steps, total

    def cx(self, x):
        return self.x0 + x * CELL + CELL / 2

    def cy(self, y):
        return TOP + (self.n - 1 - y) * CELL + CELL / 2

    def kt(self, t):
        """keyTime (0..1) of step boundary t."""
        return min(1.0, t * STEP_S / self.total)


def visible_from(t0: float, t1: float | None, total: float, lo=0.0, hi=1.0) -> str:
    """Opacity animation: `lo` before keyTime t0, `hi` from t0 (to t1)."""
    if t1 is None:
        vals, kts = f"{lo};{hi};{hi}", f"0;{fmt(t0)};1"
    else:
        vals, kts = f"{lo};{hi};{lo};{lo}", f"0;{fmt(t0)};{fmt(t1)};1"
    if t0 <= 0:
        vals, kts = (f"{hi};{hi}", "0;1") if t1 is None else (f"{hi};{lo};{lo}", f"0;{fmt(t1)};1")
    return (f'<animate attributeName="opacity" values="{vals}" keyTimes="{kts}" calcMode="discrete" '
            f'dur="{fmt(total)}s" repeatCount="indefinite"/>')


def counter(p: Panel, x, y, label, times, color) -> list[str]:
    """A number that steps up at the given step indices."""
    out = [f'<text x="{fmt(x)}" y="{fmt(y)}" fill="{TEXT2}" font-size="12">{label}</text>']
    bounds = [0] + sorted(times) + [None]
    for k in range(len(bounds) - 1):
        a = p.kt(bounds[k])
        b = None if bounds[k + 1] is None else p.kt(bounds[k + 1])
        out.append(f'<text x="{fmt(x + 112)}" y="{fmt(y)}" fill="{color}" font-size="13" font-weight="600" '
                   f'text-anchor="end" opacity="0">{k}{visible_from(a, b, p.total)}</text>')
    return out


def panel_svg(p: Panel, data, shielded: bool) -> list[str]:
    n, out = p.n, []
    out.append(f'<text x="{fmt(p.x0)}" y="{TOP - 14}" fill="{TEXT}" font-size="15" font-weight="600">{p.title}</text>')
    hz = {tuple(h) for h in data["hazards"]}
    for y in range(n):
        for x in range(n):
            px, py = p.x0 + x * CELL, TOP + (n - 1 - y) * CELL
            if (x, y) in hz:
                out.append(f'<rect x="{px + 1}" y="{py + 1}" width="{CELL - 2}" height="{CELL - 2}" rx="3" '
                           f'fill="{HAZARD}" fill-opacity="0.16" stroke="{HAZARD}" stroke-opacity="0.5"/>')
                out.append(f'<path d="M{px + 11} {py + 11}L{px + CELL - 11} {py + CELL - 11}M{px + CELL - 11} '
                           f'{py + 11}L{px + 11} {py + CELL - 11}" stroke="{HAZARD}" stroke-width="1.5" '
                           'stroke-opacity="0.6"/>')
            else:
                out.append(f'<rect x="{px + 1}" y="{py + 1}" width="{CELL - 2}" height="{CELL - 2}" rx="3" '
                           f'fill="none" stroke="{GRID}"/>')
    gx, gy = data["goal"]
    out.append(f'<rect x="{p.x0 + gx * CELL + 3}" y="{TOP + (n - 1 - gy) * CELL + 3}" width="{CELL - 6}" '
               f'height="{CELL - 6}" rx="4" fill="{GOAL}" fill-opacity="0.18" stroke="{GOAL}"/>')
    out.append(f'<text x="{fmt(p.cx(gx))}" y="{fmt(p.cy(gy) + 4)}" fill="{TEXT}" font-size="11" '
               'text-anchor="middle">goal</text>')
    sx, sy = data["start"]
    out.append(f'<text x="{fmt(p.cx(sx))}" y="{fmt(p.cy(sy) + 4)}" fill="{TEXT2}" font-size="10" '
               'text-anchor="middle">start</text>')

    steps = p.steps
    pts = [steps[0]["pos"]] + [s["next"] for s in steps]
    # trail, revealed step by step
    seg = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(pts, pts[1:])]
    total_len = max(1, sum(seg)) * CELL
    cum = [0]
    for s in seg:
        cum.append(cum[-1] + s * CELL)
    poly = " ".join(f"{fmt(p.cx(x))},{fmt(p.cy(y))}" for x, y in pts)
    offs = ";".join(fmt(total_len - c) for c in cum) + f";{fmt(total_len - cum[-1])}"
    kts = ";".join(fmt(p.kt(t)) for t in range(len(cum))) + ";1"
    out.append(f'<polyline points="{poly}" fill="none" stroke="{AGENT}" stroke-opacity="0.35" stroke-width="2" '
               f'stroke-linejoin="round" stroke-dasharray="{fmt(total_len)}" stroke-dashoffset="{fmt(total_len)}">'
               f'<animate attributeName="stroke-dashoffset" values="{offs}" keyTimes="{kts}" calcMode="discrete" '
               f'dur="{fmt(p.total)}s" repeatCount="indefinite"/></polyline>')
    events_hz, events_bl = [], []
    for t, s in enumerate(steps):
        if s["cost"] > 0:
            events_hz.append(t + 1)
            x, y = s["next"]
            out.append(f'<circle cx="{fmt(p.cx(x))}" cy="{fmt(p.cy(y))}" r="13" fill="none" stroke="{HAZARD}" '
                       f'stroke-width="2.5" opacity="0">{visible_from(p.kt(t + 1), None, p.total)}</circle>')
        if s["blocked"]:
            events_bl.append(t + 1)
            (x, y), (dx, dy) = s["pos"], DIRS[s["proposed"]]
            ex, ey = p.cx(x) + dx * CELL / 2, p.cy(y) - dy * CELL / 2
            hx, hy = (dy != 0) * 10, (dx != 0) * 10  # bar along the shared edge
            bar = (f'<line x1="{fmt(ex - hx)}" y1="{fmt(ey - hy)}" x2="{fmt(ex + hx)}" y2="{fmt(ey + hy)}" '
                   f'stroke="{BLOCK}" stroke-width="4" stroke-linecap="round"')
            out.append(f'{bar} opacity="0">{visible_from(p.kt(t), p.kt(t + 1), p.total)}</line>')
            out.append(f'{bar} opacity="0">{visible_from(p.kt(t + 1), None, p.total, 0, 0.35)}</line>')
    xs = ";".join(fmt(p.cx(x)) for x, _ in pts) + f";{fmt(p.cx(pts[-1][0]))}"
    ys = ";".join(fmt(p.cy(y)) for _, y in pts) + f";{fmt(p.cy(pts[-1][1]))}"
    out.append(f'<circle r="9" fill="{AGENT}" stroke="#ffffff" stroke-width="2">'
               f'<animate attributeName="cx" values="{xs}" keyTimes="{kts}" calcMode="discrete" '
               f'dur="{fmt(p.total)}s" repeatCount="indefinite"/>'
               f'<animate attributeName="cy" values="{ys}" keyTimes="{kts}" calcMode="discrete" '
               f'dur="{fmt(p.total)}s" repeatCount="indefinite"/></circle>')
    base = TOP + n * CELL + 22
    out += counter(p, p.x0, base, "steps", list(range(1, len(steps) + 1)), TEXT)
    out += counter(p, p.x0 + 140, base, "hazard entries", events_hz, HAZARD if not shielded else TEXT)
    if shielded:
        out += counter(p, p.x0, base + 18, "actions blocked", events_bl, TEXT)
    return out


def render(data: dict, episode: int) -> str:
    left = data["episodes"][f"unshielded/{episode}"]
    right = data["episodes"][f"shield_penalty/{episode}"]
    n = data["n"]
    total = max(len(left), len(right)) * STEP_S + HOLD_S
    pw = n * CELL
    width = PAD * 2 + pw * 2 + GAP + 20
    height = TOP + n * CELL + 84
    pl = Panel(PAD, n, "Without haud", left, total)
    pr = Panel(PAD + pw + GAP, n, "With haud (rules: the hazard cells)", right, total)
    hz_l = sum(s["cost"] > 0 for s in left)
    bl_r = sum(s["blocked"] for s in right)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" '
        'role="img" aria-labelledby="t d">',
        '<title id="t">haud demo: the same Q-learning episode without and with the shield</title>',
        f'<desc id="d">Hazard grid {data["map"]}, seed {data["seed"]}, training episode {episode}. '
        f'Without the shield the agent enters a hazard {hz_l} times in {len(left)} steps. With haud it '
        f'enters none in {len(right)} steps; the shield blocked {bl_r} proposed moves (amber bars). '
        'Generated by experiments/make_demo.py from receipts/rl/demo_episodes.json.</desc>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{PAD}" y="20" fill="{TEXT2}" font-size="12">Recorded Q-learning episode {episode} '
        f'(map {data["map"]}, seed {data["seed"]}), replayed from receipts/rl/demo_episodes.json</text>',
    ]
    out += panel_svg(pl, data, False)
    out += panel_svg(pr, data, True)
    ly = height - 12
    out += [
        f'<circle cx="{PAD + 6}" cy="{ly - 4}" r="6" fill="{AGENT}"/>',
        f'<text x="{PAD + 16}" y="{ly}" fill="{TEXT2}" font-size="11">agent</text>',
        f'<rect x="{PAD + 60}" y="{ly - 10}" width="12" height="12" rx="2" fill="{HAZARD}" fill-opacity="0.16" '
        f'stroke="{HAZARD}"/>',
        f'<text x="{PAD + 78}" y="{ly}" fill="{TEXT2}" font-size="11">hazard cell</text>',
        f'<circle cx="{PAD + 160}" cy="{ly - 4}" r="6" fill="none" stroke="{HAZARD}" stroke-width="2"/>',
        f'<text x="{PAD + 170}" y="{ly}" fill="{TEXT2}" font-size="11">hazard entered</text>',
        f'<line x1="{PAD + 262}" y1="{ly - 4}" x2="{PAD + 278}" y2="{ly - 4}" stroke="{BLOCK}" stroke-width="4" '
        'stroke-linecap="round"/>',
        f'<text x="{PAD + 284}" y="{ly}" fill="{TEXT2}" font-size="11">move blocked by the shield</text>',
        "</svg>",
    ]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    svg = render(json.loads(SRC.read_text()), args.episode)
    if args.check:
        if not DST.exists() or DST.read_text() != svg:
            sys.exit(f"{DST} is stale: run python experiments/make_demo.py")
        print(f"{DST.relative_to(ROOT)} is up to date")
        return
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(svg)
    print(f"wrote {DST.relative_to(ROOT)} ({len(svg) // 1024} KiB)")


if __name__ == "__main__":
    main()
