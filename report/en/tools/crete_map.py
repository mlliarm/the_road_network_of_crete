"""Draw Figure 1: the main towns and the main road network of Crete.

Replaces the Lonely Planet map of the 2006 original, which cannot be redistributed.
All map data is from OpenStreetMap (© OpenStreetMap contributors, ODbL); the rendered
figure is a "Produced Work" and may be used under CC BY 4.0 with that attribution.

Get the data (one Overpass API query) and run from the en/ folder:

    curl -A "map-figure-script/1.0" --data-urlencode data@query.txt \
         https://overpass-api.de/api/interpreter -o crete.json
    python3 tools/crete_map.py crete.json

where query.txt holds QUERY below.  Writes figures/crete-main-towns.pdf (ELOT 743 labels,
English legend: the English report) and figures/crete-main-towns-el.pdf (Greek labels and
legend: the Greek original, see ../el/tools/).  Needs matplotlib and XeLaTeX
with the font Linux Libertine O.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from translit import translit_word  # noqa: E402

QUERY = """[out:json][timeout:120];
(
  way["natural"="coastline"](34.75,23.40,35.75,26.45);
  way["highway"~"^(motorway|trunk|primary)$"](34.75,23.40,35.75,26.45);
  node["place"~"^(city|town)$"](34.75,23.40,35.75,26.45);
);
out geom;"""

# Moires is tagged place=village in OSM, so it is not in the query result.
EXTRA = {"Μοίρες": (35.0518168, 24.8727818)}

LON0, LON1, LAT0, LAT1 = 23.47, 26.36, 34.77, 35.72
HALO = [pe.withStroke(linewidth=2.2, foreground="#f7f3ea")]
KX = np.cos(np.radians(35.2))             # equirectangular, true scale at 35.2° N

# (name in the report, name in OSM if different, label offset in points, alignment)
CAPITALS = [
    ("Χανιά", None, (0, 7), "center"),
    ("Ρέθυμνο", None, (0, 7), "center"),
    ("Ηράκλειο", None, (0, 7), "center"),
    ("Άγιος Νικόλαος", None, (5, 7), "left"),
]
TOWNS = [
    ("Κίσσαμος", None, (0, 9), "center"),
    ("Παλαιόχωρα", None, (0, -11), "center"),
    ("Τυμπάκι", None, (-5, -3), "right"),
    ("Μοίρες", None, (4, -10), "left"),
    ("Αρκαλοχώρι", None, (0, -11), "center"),
    ("Χερσόνησος", "Λιμένας Χερσονήσου", (3, 8), "left"),
    ("Νεάπολη", None, (0, -10), "center"),
    ("Ιεράπετρα", None, (0, -11), "center"),
    ("Σητεία", None, (0, -10), "center"),
]


def xy(pts):
    a = np.asarray(pts, dtype=float)          # rows of (lon, lat)
    return np.column_stack(((a[:, 0] - LON0) * KX, a[:, 1]))


def simplify(p, tol):
    """Ramer-Douglas-Peucker, iterative."""
    if len(p) < 3:
        return p
    keep = np.zeros(len(p), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = p[i], p[j]
        ab = b - a
        n = np.hypot(*ab)
        seg = p[i + 1:j] - a
        d = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / n if n else np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return p[keep]


def rings(ways):
    """Join coastline ways that share end points into closed rings."""
    key = lambda c: (round(c[0], 7), round(c[1], 7))
    starts = {key(w[0]): w for w in ways}
    used, out = set(), []
    for w in ways:
        if id(w) in used:
            continue
        used.add(id(w))
        ring = list(w)
        while key(ring[-1]) != key(ring[0]):
            nxt = starts.get(key(ring[-1]))
            if nxt is None or id(nxt) in used:
                break
            used.add(id(nxt))
            ring += nxt[1:]
        out.append((ring, key(ring[-1]) == key(ring[0])))
    return out


LEGEND = {
    "en": ("Motorway / trunk road", "Primary road", "50 km"),
    "el": ("Αυτοκινητόδρομος / κύρια αρτηρία", "Πρωτεύουσα οδός", "50 χλμ."),
}


def draw(data, latin, outfile, lang="en"):
    major_txt, primary_txt, scale_txt = LEGEND[lang]
    name = (lambda s: " ".join(translit_word(w) for w in s.split())) if latin else (lambda s: s)
    els = data["elements"]
    coast = [[(g["lon"], g["lat"]) for g in e["geometry"]] for e in els
             if e["type"] == "way" and e["tags"].get("natural") == "coastline"]
    roads = {"major": [], "primary": []}
    for e in els:
        hw = e.get("tags", {}).get("highway")
        if e["type"] == "way" and hw:
            pts = [(g["lon"], g["lat"]) for g in e["geometry"]]
            roads["primary" if hw == "primary" else "major"].append(pts)
    places = {e["tags"]["name"]: (e["lat"], e["lon"]) for e in els if e["type"] == "node"}
    places.update(EXTRA)

    w = (LON1 - LON0) * KX
    h = LAT1 - LAT0
    fig = plt.figure(figsize=(6.3, 6.3 * h / w))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(LAT0, LAT1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, LAT0), w, h, fc="#eaf1f6", ec="none", zorder=0))

    gavdos = None
    for ring, closed in rings(coast):
        p = simplify(xy(ring), 0.0006)
        if closed and p[:, 1].max() < 34.9 and (gavdos is None or len(p) > len(gavdos)):
            gavdos = p
        if closed:
            ax.fill(p[:, 0], p[:, 1], fc="#f7f3ea", ec="#7d8d99", lw=0.45, zorder=1)
        else:
            ax.plot(p[:, 0], p[:, 1], color="#7d8d99", lw=0.45, zorder=1)
    for kind, color, lw, z in (("primary", "#e3a04f", 0.75, 2), ("major", "#b8322a", 1.5, 3)):
        for r in roads[kind]:
            p = simplify(xy(r), 0.0003)
            ax.plot(p[:, 0], p[:, 1], color=color, lw=lw, solid_capstyle="round",
                    solid_joinstyle="round", zorder=z)

    for group, size, weight, fs in ((CAPITALS, 4.2, "bold", 9), (TOWNS, 2.8, "normal", 8)):
        for label, osm, off, ha in group:
            lat, lon = places[osm or label]
            x, y = xy([(lon, lat)])[0]
            ax.plot(x, y, "o", ms=size, mfc="#222222", mec="white", mew=0.6, zorder=5)
            ax.annotate(name(label), (x, y), xytext=off, textcoords="offset points",
                        ha=ha, va="center", fontsize=fs, fontweight=weight, zorder=6,
                        color="#222222", path_effects=HALO)

    if gavdos is not None:
        ax.annotate(name("Γαύδος"), (gavdos[:, 0].max(), gavdos[:, 1].mean()), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=7.5,
                    style="italic", color="#444444", zorder=6)

    # legend (open sea north-east of Crete), scale bar, attribution
    lx, ly = w - (0.92 if lang == "el" else 0.62), 35.58
    ax.plot([lx, lx + 0.12], [ly + 0.075, ly + 0.075], color="#b8322a", lw=1.8)
    ax.text(lx + 0.14, ly + 0.075, major_txt, va="center", fontsize=7)
    ax.plot([lx, lx + 0.12], [ly + 0.025, ly + 0.025], color="#e3a04f", lw=1.1)
    ax.text(lx + 0.14, ly + 0.025, primary_txt, va="center", fontsize=7)
    km = 1 / 111.2                                   # degrees of latitude per km
    sx, sy = w - 0.05 - 50 * km, 34.84
    ax.plot([sx, sx + 50 * km], [sy, sy], color="#222222", lw=1.2, solid_capstyle="butt")
    for t in (sx, sx + 25 * km, sx + 50 * km):
        ax.plot([t, t], [sy, sy + 0.012], color="#222222", lw=0.6)
    ax.text(sx + 25 * km, sy + 0.022, scale_txt, ha="center", va="bottom", fontsize=7)
    ax.text(w - 0.02, LAT0 + 0.012, "© OpenStreetMap contributors (ODbL)",
            ha="right", va="bottom", fontsize=5.5, color="#555555")

    fig.savefig(outfile)
    plt.close(fig)


def main():
    plt.rcParams.update({
        "pgf.texsystem": "xelatex",
        "pgf.rcfonts": False,
        "pgf.preamble": "\\usepackage{fontspec}\\setmainfont{Linux Libertine O}\\pagestyle{empty}",
        "font.family": "serif",
        "font.serif": ["Linux Libertine O"],   # labels with a halo are drawn as outlines
    })
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    figs = Path(__file__).resolve().parent.parent / "figures"
    draw(data, True, figs / "crete-main-towns.pdf")
    draw(data, False, figs / "crete-main-towns-el.pdf", lang="el")
    print("wrote crete-main-towns.pdf, crete-main-towns-el.pdf")


if __name__ == "__main__":
    main()
