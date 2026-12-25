"""Draw the pictures in the README from the results committed in this repository.

Nothing here needs a GPU, the models or the dataset. The example scene re-runs the
shipped rules on its cached geometry, and the charts read the same JSON files the
dissertation's tables come from, so the pictures cannot drift from the results.

    python scripts/make_readme_figures.py

Writes light and dark versions of each picture to assets/readme/. GitHub shows the
one that matches the reader's theme. `scene.jpg` is a crop of frame group_7/000790
of the source dataset (Wang et al., 2025, CC BY 4.0); it contains no people.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import annotate_objects, load_config  # noqa: E402
from src.predicates import Obj  # noqa: E402

OUT = ROOT / "assets" / "readme"
DPI = 200

FRAME = "group_7/000790"        # group 7 is held out: no threshold was fitted on it
FRAME_SIZE = (640, 480)
CROP = (323, 206, 640, 444)     # the part of the frame saved as scene.jpg

THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#59636e", grid="#e7e7e7", line="#c2c2c2",
                  card="#ffffff", muted="#a9b1ba", accent="#257de0",
                  zone_a="#eaf3fe", zone_b="#e5f8f4", zone_c="#f4f5f7",
                  edge_a="#b6d5f8", edge_b="#a5e3d6", edge_c="#d9dde2",
                  box="#257de0", bottle="#f47230", cube="#00b894", book="#f2a600", remote="#ee7fac"),
    "dark": dict(bg="#0d1117", ink="#efefef", soft="#9ca5b0", grid="#262c36", line="#474f5a",
                 card="#161b22", muted="#5b6470", accent="#338ced",
                 zone_a="#0e2238", zone_b="#0b2824", zone_c="#141a22",
                 edge_a="#1f4570", edge_b="#17544a", edge_c="#2b333d",
                 box="#338ced", bottle="#e76624", cube="#00a888", book="#d28e05", remote="#e24d8b"),
}

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]


def canvas(width: float, height: float, t: dict):
    """A figure whose data units are inches, so sizes below read as inches."""
    fig = plt.figure(figsize=(width, height), dpi=DPI, facecolor=t["bg"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, face, edge=None, r=0.08, lw=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r,
                                boxstyle=f"round,pad={r}", facecolor=face,
                                edgecolor=edge or "none", linewidth=lw, zorder=z))


def arrow(ax, a, b, t, lw=1.6, style="-|>", rad=0.0, z=4):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, linewidth=lw,
                                 color=t["soft"], shrinkA=0, shrinkB=0, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}"))


def save(fig, name: str, theme: str, t: dict):
    path = OUT / f"{name}-{theme}.png"
    fig.savefig(path, dpi=DPI, facecolor=t["bg"])
    plt.close(fig)
    print(f"{path.relative_to(ROOT)}  {path.stat().st_size // 1024} KB")


# --- the example scene ------------------------------------------------------
def scene():
    """Objects, computed relations and human labels for the example frame."""
    geo = json.loads((ROOT / f"outputs/geometry/{FRAME}.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / f"outputs/geometry/{FRAME}.contact.json").read_text(encoding="utf-8"))
    contact = {tuple(map(int, k.split("-"))): v for k, v in raw.items()}
    objs = [Obj(o["idx"], o["label"], tuple(o["box"]), o["cx"], o["cy"], o["depth"],
                np.array(o["pos3d"])) for o in geo]
    cfg = load_config(str(ROOT / "configs/default.yaml"))
    found = {(p.subject, k, p.object) for p in annotate_objects(objs, cfg, contact)
             for k in p.predicates}
    human = set()
    with open(ROOT / "outputs/pairs.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["image_id"] == FRAME:
                human |= {(int(r["subj"]), k, int(r["obj"])) for k in r["gold"].split(";") if k}
    return objs, found, human


# object tag positions on the photo, chosen by hand so that no two tags collide
TAGS = {0: "above", 1: "above", 2: "left", 3: "below-right", 4: "below", 5: "right", 6: "above",
        7: "low-left", 8: "below", 9: "below-left", 10: "above"}
# label offsets on the map, in inches from the dot's edge: (dx, dy, horizontal alignment)
MAP = {0: (0, .13, "center"), 1: (0, .17, "center"), 2: (-.13, .03, "right"),
       3: (.04, -.17, "center"), 4: (-.13, -.07, "right"), 5: (.11, .02, "left"),
       6: (0, .17, "center"), 7: (0, -.17, "center"), 8: (0, -.27, "center"),
       9: (0, -.15, "center"), 10: (.10, .05, "left")}
# one example of each relationship
EXAMPLES = [(5, "on", 4), (2, "under", 10), (7, "to the left of", 4), (1, "to the right of", 4),
            (3, "in front of", 1), (7, "behind", 8), (9, "near", 3)]
SHORT = {"to the left of": "left of", "to the right of": "right of"}


def fig_scene(theme: str, t: dict):
    objs, found, human = scene()
    by = {o.idx: o for o in objs}
    name = {o.idx: f"{o.label} {o.idx}" for o in objs}
    missing = [e for e in EXAMPLES if e not in found]
    assert not missing, f"the rules no longer give {missing}; choose other examples"

    H = 4.18
    fig, ax = canvas(10, H, t)

    def head(x, n, title, sub):
        ax.add_patch(Circle((x + .13, H - .27), .13, facecolor=t["accent"], edgecolor="none"))
        ax.text(x + .13, H - .275, str(n), color="#ffffff", fontsize=10, weight="bold",
                ha="center", va="center_baseline")
        ax.text(x + .35, H - .275, title, color=t["ink"], fontsize=12.5, weight="semibold",
                va="center_baseline")
        ax.text(x, H - .62, sub, color=t["soft"], fontsize=9.5, va="center_baseline")

    # 1. the photo, with what was found in it
    px, py, pw = .1, .42, 3.95
    ph = pw * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
    head(px, 1, "Find the objects", "A photo from a robot's camera")
    ax.imshow(np.asarray(Image.open(OUT / "scene.jpg").convert("L")), cmap="gray", vmin=0, vmax=255,
              extent=(px, px + pw, py, py + ph), interpolation="lanczos", zorder=2, aspect="auto")

    def to_photo(x, y):
        u = (x * FRAME_SIZE[0] - CROP[0]) / (CROP[2] - CROP[0])
        v = (y * FRAME_SIZE[1] - CROP[1]) / (CROP[3] - CROP[1])
        return px + u * pw, py + (1 - v) * ph

    tones = THEMES["dark"]      # the photo is dark in both themes
    for o in objs:
        x1, y1 = to_photo(o.box[0], o.box[1])
        x2, y2 = to_photo(o.box[2], o.box[3])
        ax.add_patch(plt.Rectangle((x1, y2), x2 - x1, y1 - y2, fill=False, linewidth=1.7,
                                   edgecolor=tones[o.label], zorder=3))
        w, h = .075 * len(name[o.idx]) * .86 + .06, .155
        side = TAGS[o.idx]
        tx = {"right": x2 + .03, "left": x1 - w - .03, "low-left": x1 - w - .03, "below-left": x2 - w,
              "below-right": x2 - w + .26}.get(side, x1 - .01)
        ty = (y1 + .02 if side == "above" else y2 - h - .02 if side.startswith("below")
              else y2 if side == "low-left" else y1 - h)
        ax.add_patch(plt.Rectangle((tx, ty), w, h, facecolor=tones[o.label], zorder=5))
        ax.text(tx + w / 2, ty + h / 2 - .003, name[o.idx], color="#0b0b0b", fontsize=7.6,
                weight="semibold", ha="center", va="center_baseline", zorder=6)

    # 2. the same objects seen from above
    mx, mw = 4.62, 2.3
    head(mx - .1, 2, "Place them in 3D", "The same scene from above")
    box(ax, mx - .1, py, mw + .2, ph, t["zone_c"], t["edge_c"], r=.06)
    for f in (.25, .5, .75):
        ax.plot([mx, mx + mw], [py + f * ph] * 2, color=t["grid"], lw=.8, zorder=1.5)
        ax.plot([mx + f * mw] * 2, [py + .08, py + ph - .08], color=t["grid"], lw=.8, zorder=1.5)
    lo, hi = .245, .735                         # range of depth shown, near to far

    def to_map(o):
        return mx + (o.cx - .5) / .5 * mw, py + (o.depth - lo) / (hi - lo) * ph

    for o in sorted(objs, key=lambda o: -(o.box[2] - o.box[0]) * (o.box[3] - o.box[1])):
        x, y = to_map(o)
        r = .045 + .75 * ((o.box[2] - o.box[0]) * (o.box[3] - o.box[1])) ** .5
        ax.add_patch(Circle((x, y), r, facecolor=t[o.label], edgecolor=t["zone_c"], linewidth=1.6,
                            zorder=3))
        dx, dy, ha = MAP[o.idx]
        ax.text(x + dx, y + dy, name[o.idx], color=t["ink"], fontsize=8, ha=ha,
                va="center_baseline", zorder=6)
    ax.text(mx, py + .1, "nearer the camera", color=t["soft"], fontsize=8, va="center_baseline")
    ax.text(mx, py + ph - .1, "farther away", color=t["soft"], fontsize=8, va="center_baseline")

    # 3. what the rules conclude
    lx = 7.45
    head(lx, 3, "Work out how they relate", "Decided by fixed rules")
    step = ph / len(EXAMPLES)
    for i, (a, k, b) in enumerate(EXAMPLES):
        y = py + ph - (i + .5) * step
        if i:
            ax.plot([lx, 9.9], [y + step / 2] * 2, color=t["grid"], lw=.8)
        for x, idx in ((lx + .07, a), (lx + 1.62, b)):
            ax.add_patch(Circle((x, y), .055, facecolor=t[by[idx].label], edgecolor="none"))
            ax.text(x + .12, y - .005, name[idx], color=t["ink"], fontsize=10, va="center_baseline")
        ax.text(lx + 1.17, y - .005, SHORT.get(k, k), color=t["accent"], fontsize=10,
                weight="bold", ha="center", va="center_baseline")
        if (a, k, b) in human:
            ax.plot([2.33 + lx, 2.37 + lx, 2.45 + lx], [y - .005, y - .05, y + .055],
                    color=t["soft"], lw=1.8, solid_capstyle="round", solid_joinstyle="round")

    for x in (px + pw + .1, mx + mw + .15):
        arrow(ax, (x, py + ph / 2), (x + .26, py + ph / 2), t, lw=2)
    ax.text(px, .17, "Frame from the Spatial Relationship Aware Dataset (CC BY 4.0), cropped.",
            color=t["soft"], fontsize=8, va="center_baseline")
    hits = len(found & human)
    share = f"all {hits}" if hits == len(human) else f"{hits} of the {len(human)}"
    ax.text(9.9, .17, f"✓ also marked by a person.  The full output: {len(found)} relationships, "
            f"including {share} a person marked.", color=t["soft"], fontsize=8,
            ha="right", va="center_baseline")
    save(fig, "scene-to-relationships", theme, t)
    return len(objs), len(found), hits, len(human)


# --- the architecture -------------------------------------------------------
def fig_architecture(theme: str, t: dict):
    H = 4.75
    fig, ax = canvas(10, H, t)

    def card(x, y, w, h, title, lines, edge, face=None, size=10.5):
        box(ax, x, y, w, h, face or t["card"], edge, r=.07, z=2)
        n = len(lines)
        top = y + h / 2 + (n * .19) / 2
        ax.text(x + w / 2, top - .005, title, color=t["ink"], fontsize=size, weight="semibold",
                ha="center", va="center_baseline", zorder=5)
        for i, s in enumerate(lines):
            ax.text(x + w / 2, top - .215 - .19 * i, s, color=t["soft"], fontsize=9.2,
                    ha="center", va="center_baseline", zorder=5)

    def zone(x, y, w, h, title, sub, face, edge):
        box(ax, x, y, w, h, face, edge, r=.1, z=0)
        ax.text(x + .16, y + h - .24, title, color=t["ink"], fontsize=11.5, weight="bold",
                va="center_baseline")
        ax.text(x + w - .16, y + h - .24, sub, color=t["soft"], fontsize=9.2, ha="right",
                va="center_baseline")

    y0, zh = 1.83, 2.82
    zone(1.62, y0, 3.42, zh, "Neural networks measure", "GPU", t["zone_a"], t["edge_a"])
    zone(5.28, y0, 3.0, zh, "Fixed rules decide", "NumPy, no GPU", t["zone_b"], t["edge_b"])

    top, low, ch = y0 + 1.36, y0 + .2, .92
    mid = y0 + .2 + (1.36 + ch - .2) / 2
    # input photo
    box(ax, .1, mid - .62, 1.25, 1.24, t["card"], t["edge_c"], r=.07, z=2)
    ax.imshow(np.asarray(Image.open(OUT / "scene.jpg").convert("L")), cmap="gray", vmin=0, vmax=255,
              extent=(.18, 1.27, mid - .32, mid + .5), interpolation="lanczos", zorder=3,
              aspect="auto")
    ax.text(.725, mid - .47, "Any photo", color=t["ink"], fontsize=10.5, weight="semibold",
            ha="center", va="center_baseline", zorder=5)
    # networks
    card(1.78, top, 1.43, ch, "Find objects", ["YOLOv10m or", "Grounding DINO"], t["edge_a"])
    card(3.45, top, 1.43, ch, "Outline each one", ["SAM 2"], t["edge_a"])
    card(1.78, low, 3.1, ch, "Estimate depth", ["Depth Anything v2, from a single photo"],
         t["edge_a"])
    # rules
    card(5.44, low, 1.2, 2.08, "Place in 3D", ["centre of the", "outline, plus", "its depth"],
         t["edge_b"])
    card(6.88, top, 1.24, ch, "Seven rules", ["on, left of, near,", "in front of, …"], t["edge_b"])
    card(6.88, low, 1.24, ch, "Self-check", ["drop impossible,", "flag unsure"], t["edge_b"])
    # output
    card(8.52, mid - .62, 1.38, 1.24, "Scene graph", ["Visual Genome", "JSON, YOLO,", "HDF5"],
         t["edge_c"])

    arrow(ax, (1.36, mid + .22), (1.77, top + ch / 2), t)
    arrow(ax, (1.36, mid - .22), (1.77, low + ch / 2), t)
    arrow(ax, (3.22, top + ch / 2), (3.44, top + ch / 2), t)
    arrow(ax, (4.89, top + ch / 2), (5.43, top + ch / 2), t)
    arrow(ax, (4.89, low + ch / 2), (5.43, low + ch / 2), t)
    arrow(ax, (6.65, top + ch / 2), (6.87, top + ch / 2), t)
    arrow(ax, (7.5, top - .01), (7.5, low + ch + .01), t)
    arrow(ax, (8.13, low + ch / 2), (8.51, mid - .22), t)

    # how it was tested
    zone(.1, .1, 9.8, 1.5, "Checked five ways", "thresholds fitted on six annotators' labels, "
         "then tested on three others'", t["zone_c"], t["edge_c"])
    checks = [("Human labels", ["8,926 relationships", "marked by nine people"]),
              ("Blind review", ["191 claims mixed", "with decoys"]),
              ("Gemini models", ["same 30 photos,", "same object pairs"]),
              ("Model training", ["REACT++ benchmark,", "three seeds per arm"]),
              ("Robot planning", ["25 unseen scenes,", "two planners"])]
    w, gap = 1.784, .14
    for i, (a, b) in enumerate(checks):
        card(.26 + i * (w + gap), .24, w, .9, a, b, t["edge_c"])
    save(fig, "architecture", theme, t)


# --- the results ------------------------------------------------------------
ORDER = ["near", "to the right of", "to the left of", "on", "under", "behind", "in front of"]


def bars(ax, x0, y, value, full, width, colour, h):
    """A bar with a square base and a rounded end."""
    w = width * value / full
    if w <= 0:
        return x0
    r = min(.03, w / 2)
    ax.add_patch(FancyBboxPatch((x0 + r, y - h / 2 + r), w - 2 * r, h - 2 * r,
                                boxstyle=f"round,pad={r}", facecolor=colour, edgecolor="none",
                                zorder=3))
    ax.add_patch(plt.Rectangle((x0, y - h / 2), min(w / 2, .06), h, facecolor=colour, zorder=3))
    return x0 + w


def fig_recall(theme: str, t: dict):
    pro = json.loads((ROOT / "outputs/vlm_pilot/scores_pro.json").read_text(encoding="utf-8"))
    ours, theirs = pro["pipeline_recall"], pro["vlm_recall"]
    H, row = 4.15, .43
    fig, ax = canvas(10, H, t)
    ax.text(.1, H - .22, "Share of the relationships people marked that each one found",
            color=t["ink"], fontsize=12.5, weight="semibold", va="center_baseline")
    x = .1
    for label, colour in ((f"This pipeline ({pro['pipeline_mean']:.0%} on average)", t["accent"]),
                          (f"Gemini 3.1 Pro ({pro['vlm_mean']:.0%} on average)", t["muted"])):
        ax.add_patch(plt.Rectangle((x, H - .64), .16, .16, facecolor=colour))
        txt = ax.text(x + .24, H - .565, label, color=t["soft"], fontsize=10, va="center_baseline")
        fig.canvas.draw()
        x = ax.transData.inverted().transform(txt.get_window_extent().get_points())[1][0] + .35
    ax.text(9.9, H - .565, f"{pro['images']} photos, {pro['judged_pairs']} object pairs", color=t["soft"],
            fontsize=10, ha="right", va="center_baseline")
    x0, width, top = 1.35, 7.9, H - 1.02
    base = top - (len(ORDER) - 1) * row - .26
    for f in (0, .25, .5, .75, 1):
        ax.plot([x0 + f * width] * 2, [base, top + .22], color=t["line"] if f == 0 else t["grid"],
                lw=1, zorder=1)
        ax.text(x0 + f * width, base - .13, f"{f:.0%}", color=t["soft"], fontsize=9, ha="center",
                va="center_baseline")
    for i, k in enumerate(ORDER):
        y = top - i * row
        ax.text(x0 - .12, y, SHORT.get(k, k), color=t["ink"], fontsize=10.5, ha="right",
                va="center_baseline")
        for value, colour, dy in ((ours[k], t["accent"], .083), (theirs[k], t["muted"], -.083)):
            end = bars(ax, x0, y + dy, value, 1, width, colour, .145)
            ax.text(end + .07, y + dy - .004, f"{value:.0%}", color=t["ink"], fontsize=9,
                    va="center_baseline", zorder=5,
                    bbox=dict(facecolor=t["bg"], edgecolor="none", pad=.8))
    save(fig, "recall-by-relationship", theme, t)


def fig_planner(theme: str, t: dict):
    s = json.loads((ROOT / "outputs/planner_scores_abcde.json").read_text(encoding="utf-8"))["summary"]
    rows = [("Object names only", "A", t["muted"]), ("+ Gemini's relationships", "D", t["muted"]),
            ("+ this pipeline's relationships", "C", t["accent"]),
            ("+ both automatic sources", "E", t["accent"]),
            ("+ human relationships", "B", t["muted"])]
    H, row = 2.55, .37
    fig, ax = canvas(10, H, t)
    ax.text(.1, H - .22, "Scenes where the robot's plan was safe, by what the planner was told",
            color=t["ink"], fontsize=12.5, weight="semibold", va="center_baseline")
    x0, width, top = 2.65, 6.6, H - .66
    base = top - (len(rows) - 1) * row - .22
    ax.plot([x0, x0], [base, top + .2], color=t["line"], lw=1, zorder=1)
    for i, (label, key, colour) in enumerate(rows):
        y, v = top - i * row, s[key]["clears_first_count"]
        ax.text(x0 - .12, y, label, color=t["ink"], fontsize=10.5, ha="right", va="center_baseline")
        end = bars(ax, x0, y, v, 25, width, colour, .2)
        ax.text(end + .08, y - .004, f"{v} of 25", color=t["ink"], fontsize=9.5,
                va="center_baseline")
    save(fig, "robot-planning", theme, t)


def main() -> int:
    for theme, t in THEMES.items():
        facts = fig_scene(theme, t)
        fig_architecture(theme, t)
        fig_recall(theme, t)
        fig_planner(theme, t)
    print("example scene: {} objects, {} relationships, {} of {} human labels found".format(*facts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
