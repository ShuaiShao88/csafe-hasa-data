#!/usr/bin/env python3
"""
Fig. 11 (Results 4.4): two clips drawn as line drawings, with the codes given
by both annotators and by the seven models.

    python paper/example_drawings.py                 # writes paper/figs/manuscript/fig11_examples.{pdf,png}
    python paper/example_drawings.py --check <dir>   # overlays the drawings on frames saved in <dir>

The drawings are traced by hand from one frame of each clip (coordinates in a
600-px-wide frame, y downwards). No video pixels are used in the figure.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs" / "manuscript" / "fig11_examples"
INK, INK2, MUTED, LTGREY = "#1a1a1a", "#4d4c48", "#8a8983", "#e1e0d9"
ORANGE = "#eb6834"
BODY = "#5f5e59"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "savefig.dpi": 300})


def line(ax, pts, c=INK2, lw=1.2, **kw):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="round", solid_joinstyle="round", **kw)


def limb(ax, pts, w, fc=BODY, z=3):
    """Limb of width w in image units: one capsule per segment."""
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        n = (dx * dx + dy * dy) ** 0.5 or 1
        ox, oy = -dy / n * w / 2, dx / n * w / 2
        ax.add_patch(Polygon([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy), (x1 - ox, y1 - oy), (x0 - ox, y0 - oy)],
                             fc=fc, ec=fc, lw=0.5, zorder=z))
    for x, y in pts:
        ax.add_patch(Circle((x, y), w / 2, fc=fc, ec=fc, lw=0.5, zorder=z))


def board(ax, a, b, c, d):
    """Board as two parallel edges a-b and c-d, closed at the ends."""
    ax.add_patch(Polygon([a, b, d, c], closed=True, fc="white", ec=INK2, lw=1.1, zorder=1))


# ------------------------------------------------------------------ clip 046
def draw_framing(ax):
    # far boards and the wall frame lying on the floor
    board(ax, (268, 72), (600, -2), (276, 96), (600, 20))
    board(ax, (258, 160), (420, 533), (292, 155), (468, 533))      # plate
    for a, b, c, d in [((300, 252), (600, 170), (312, 278), (600, 196)),
                       ((352, 330), (600, 246), (362, 354), (600, 270)),
                       ((415, 440), (600, 376), (424, 462), (600, 398))]:
        board(ax, a, b, c, d)
    # air hose
    line(ax, [(238, 346), (190, 372), (120, 380), (40, 420), (0, 450)], c=MUTED, lw=0.9)
    # man, crouching (right)
    limb(ax, [(500, 182), (425, 112)], 92)                              # torso, bent forward
    limb(ax, [(492, 206), (388, 214)], 42)                              # thigh
    limb(ax, [(388, 214), (446, 266)], 34)                              # shin
    limb(ax, [(400, 118), (362, 190), (333, 255)], 24)                 # right arm to the board
    limb(ax, [(500, 120), (526, 210), (502, 270)], 24)                 # left arm
    ax.add_patch(Circle((368, 112), 24, fc=BODY, ec=BODY, zorder=4))   # head
    limb(ax, [(332, 100), (356, 90), (390, 94)], 9)                     # cap brim
    # woman, bending over (left)
    limb(ax, [(112, 176), (200, 82)], 150)                              # torso, bent forward
    limb(ax, [(72, 222), (80, 298), (104, 346)], 44)                    # leg
    limb(ax, [(160, 214), (178, 320), (200, 400)], 48)                  # leg
    limb(ax, [(242, 86), (258, 196), (244, 296)], 26)                  # arm to the nail gun
    ax.add_patch(Circle((256, 46), 28, fc=BODY, ec=BODY, zorder=4))    # head
    # nail gun
    ax.add_patch(Polygon([(224, 288), (262, 278), (278, 326), (256, 350), (234, 342)],
                         fc=ORANGE, ec=INK, lw=0.8, zorder=5))
    ax.annotate("nail gun", (268, 330), (330, 410), color=INK, fontsize=7,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))


# ------------------------------------------------------------------ clip 132
def draw_ladder_scene(ax):
    # ceiling joists, top plate, studs and blocking
    for p in [[(10, 90), (95, 285)], [(85, 0), (178, 285)], [(205, 0), (246, 288)], [(332, 0), (326, 250)],
              [(432, 0), (392, 260)], [(600, 60), (470, 285)], [(600, 180), (525, 290)]]:
        line(ax, p, c=MUTED, lw=1.0)
    line(ax, [(0, 292), (600, 292)], c=INK2); line(ax, [(0, 306), (600, 306)], c=INK2)
    for x in [18, 92, 162, 240, 395, 462, 520, 542]:
        line(ax, [(x, 306), (x, 790)], c=INK2, lw=1.0); line(ax, [(x + 10, 306), (x + 10, 790)], c=INK2, lw=1.0)
    for y, x0, x1 in [(430, 28, 92), (625, 102, 240), (432, 405, 530)]:
        line(ax, [(x0, y), (x1, y)], c=INK2, lw=1.0)
    line(ax, [(0, 792), (600, 792)], c=INK2)
    # conduit
    line(ax, [(410, 0), (398, 120), (385, 230), (376, 300)], c=MUTED, lw=1.6)
    line(ax, [(368, 330), (372, 470), (382, 600), (440, 650)], c=MUTED, lw=1.6)

    # stepladder
    def lx(y):
        return 255 + 30 * (800 - y) / 185

    def rx(y):
        return 392 - 27 * (800 - y) / 185
    line(ax, [(255, 800), (lx(615), 615)], c=ORANGE, lw=3)
    line(ax, [(392, 800), (rx(615), 615)], c=ORANGE, lw=3)
    for y in (700, 775):
        line(ax, [(lx(y), y), (rx(y), y)], c=ORANGE, lw=2.4)
    ax.add_patch(Polygon([(lx(628) - 4, 616), (rx(628) + 4, 616), (rx(640) + 4, 640), (lx(640) - 4, 640)],
                         fc="white", ec=ORANGE, lw=2.2, zorder=2))
    # worker on the top of the ladder, back to the camera, arms raised
    limb(ax, [(306, 392), (300, 500), (297, 610)], 30)
    limb(ax, [(342, 392), (344, 500), (342, 610)], 30)
    ax.add_patch(Polygon([(286, 300), (372, 296), (362, 396), (294, 398)], fc=BODY, ec=BODY, lw=2, zorder=3))
    limb(ax, [(368, 304), (396, 306), (388, 284)], 19)
    limb(ax, [(292, 306), (290, 352), (302, 384)], 19)
    ax.add_patch(Circle((350, 266), 18, fc=BODY, ec=BODY, zorder=4))
    ax.add_patch(Circle((350, 266), 30, fc="none", ec=ORANGE, lw=1.2, ls=(0, (2, 1.5)), zorder=5))
    ax.annotate("no hard hat", (372, 248), (450, 200), color=INK, fontsize=7,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))


# ------------------------------------------------------------------ codes
PANELS = [("a", "Two carpenters frame a wall with a nail gun", draw_framing, (600, 533), (0, 533)),
          ("b", "An electrician works from a stepladder", draw_ladder_scene, (600, 833), (150, 833))]
ROWS = [  # clip, dimension, both annotators, models (number of the seven)
    ("(a)", "Missing PPE", "Hard hat, vest, gloves, boots, eye protection",
     "Eye protection 5, gloves 3, hard hat 3, vest 1, boots 1, none 2"),
    ("(a)", "Behaviour", "Unsafe", "Unsafe 4, safe 3"),
    ("(b)", "Behaviour", "Safe", "Unsafe 6, safe 1"),
    ("(b)", "Hazard", "None", "Every model coded a hazard: falls from height 6, electricity 4"),
]


def codes_table(ax):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    xs = (0.0, 0.05, 0.16, 0.52)
    heads = ("Clip", "Dimension", "Both annotators", "Models (number of the seven)")
    step = 0.86 / (len(ROWS) + 1)
    y = 0.96
    for x, h in zip(xs, heads):
        ax.text(x, y, h, fontsize=7.5, fontweight="bold", va="center", color=INK)
    ax.plot([0, 1], [y - step / 2, y - step / 2], color=INK, lw=0.6)
    ax.plot([0, 1], [y + step / 2, y + step / 2], color=INK, lw=0.6)
    for r in ROWS:
        y -= step
        for x, t in zip(xs, r):
            ax.text(x, y, t, fontsize=7.5, va="center", color=INK)
    ax.plot([0, 1], [y - step / 2, y - step / 2], color=INK, lw=0.6)


def main(check=False):
    ratios = [w / (y1 - y0) for _, _, _, (w, _), (y0, y1) in PANELS]
    fig = plt.figure(figsize=(7.0, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.3, 1.0], width_ratios=ratios, hspace=0.12, wspace=0.06,
                          left=0.02, right=0.98, top=0.95, bottom=0.01)
    frames = {"a": "046_raw_3.0.png", "b": "132_raw.png"}
    for i, (tag, title, draw, (w, h), (y0, y1)) in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, i])
        if check:
            import matplotlib.image as mpimg
            ax.imshow(mpimg.imread(Path(sys.argv[2]) / frames[tag]), extent=(0, w, h, 0), alpha=0.45)
        draw(ax)
        ax.set_xlim(0, w); ax.set_ylim(y1, y0); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(LTGREY)
        ax.set_title(f"({tag}) {title}", loc="left", fontsize=8.5, fontweight="bold", color=INK)
    codes_table(fig.add_subplot(gs[1, :]))
    out = Path(sys.argv[2]) / "check" if check else OUT   # check images hold video pixels: keep them out of the project
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"))
    if not check:
        fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out.with_suffix(".png"))


if __name__ == "__main__":
    main(check="--check" in sys.argv)
