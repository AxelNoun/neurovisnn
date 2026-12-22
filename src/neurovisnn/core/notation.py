"""Graphical notation of network diagrams.

The notation follows the proposal of Senk et al. (2022), "Connectivity concepts
in neuronal network modeling", PLoS Comput Biol 18(9): e1010086, Fig 8:

* node type = shape: square (generic), triangle (excitatory), circle
  (inhibitory), hexagon (stimulating device), parallelogram (recording device);
* node class = frame: thin for an individual unit, thick for a population (the
  article also allows a double frame; only the thick one is drawn here);
* determinism = line: solid (deterministic rule) or dashed (probabilistic rule);
* edge type = tip: classical arrowhead (generic), filled triangle (excitatory),
  filled circle (inhibitory);
* directionality = one tip at the target, or a tip at both ends for a
  bidirectional connection. The data model has no bidirectional projection yet:
  the legend shows the sign, the diagrams never produce it;
* annotations along an edge: concept and constraint above, parameterization
  below. They are written as given in ``Projection.concept`` and
  ``Projection.parameterization``; the bundled font has no overline and no
  strike-out, so a constant parameter and a prohibited constraint cannot be
  typeset the way the article does.

Senk et al. allow additional elements as long as the figure legend defines
them. Neurovisnn adds four, always drawn in colour so that they cannot be
mistaken for the standard:

* the *modulatory* projection, ending in an open diamond on the projection it
  scales (NIR and the standard notation have no such element);
* the *region*, a pale frame under the nodes that declare it;
* the *named entry*, a short line that arrives on its target and carries, at its
  free end, the name of its source in the colour of that source: a projection
  from another region, drawn without a line across the picture;
* activity: the fill level of a node is its firing rate, and beads travelling
  along an edge show its drive. Dashes are never animated, because a dashed
  line already means "probabilistic".

Colour repeats what the shape and the tip say and never informs alone: blue
for excitatory, orange-red for inhibitory, grey for the rest (D052).

This module is the single source of the notation: the legend is generated from
the same functions that draw the diagrams, so the two cannot diverge.

Every element was compared with Fig 8 of the article on 4 December 2026 (see
docs/notation.md for the table).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from xml.sax.saxutils import escape

from neurovisnn.core.vocab import Nature, PopulationKind, Sign

__all__ = [
    "FONT_FAMILY",
    "MARKER_LENGTH",
    "REGION_SIZE",
    "THEME",
    "NodeShape",
    "edge_colour",
    "fill_colour",
    "frame_width",
    "halo",
    "legend_svg",
    "marker_defs",
    "marker_id",
    "node_shape",
    "region_svg",
    "text",
]

FONT_FAMILY = "DejaVu Sans"

THEME = {
    "background": "#ffffff",
    "stroke": "#1c1c1c",
    "text": "#1c1c1c",
    "muted": "#5f5f5f",
    "panel": "#e6e6e6",
    "panel_alt": "#d6d6d6",
    "region": "#f4efe4",
    "excitatory": "#2f6fd0",
    "inhibitory": "#d0552f",
    "generic": "#7a7a7a",
    "device": "#7a7a7a",
    "modulatory": "#7a3fc0",
}

#: Length of an edge tip, in user units. Edges stop this far from their target.
MARKER_LENGTH = 24.0

#: Font size of the name of a region, in the corner of its frame.
REGION_SIZE = 22.0


@dataclass(frozen=True)
class NodeShape:
    """Outline of a node: SVG path data and the polygon it follows.

    ``outline`` lists the corners of the shape (a circle is given as a polygon
    with many sides). It is used to find where an edge meets the frame.
    """

    d: str
    outline: tuple[tuple[float, float], ...]

    @property
    def y_min(self) -> float:
        return min(y for _, y in self.outline)

    @property
    def y_max(self) -> float:
        return max(y for _, y in self.outline)

    @property
    def x_min(self) -> float:
        return min(x for x, _ in self.outline)

    @property
    def x_max(self) -> float:
        return max(x for x, _ in self.outline)

    def boundary(self, origin: tuple[float, float], towards: tuple[float, float]) -> float:
        """Distance from ``origin`` (inside the shape) to the frame, towards a point."""
        ox, oy = origin
        dx, dy = towards[0] - ox, towards[1] - oy
        norm = math.hypot(dx, dy)
        if norm == 0:
            return 0.0
        dx, dy = dx / norm, dy / norm
        best = 0.0
        corners = self.outline
        for (ax, ay), (bx, by) in zip(corners, (*corners[1:], corners[0]), strict=True):
            ex, ey = bx - ax, by - ay
            denom = dx * ey - dy * ex
            if abs(denom) < 1e-12:
                continue
            t = ((ax - ox) * ey - (ay - oy) * ex) / denom
            u = ((ax - ox) * dy - (ay - oy) * dx) / denom
            if t > 0 and -1e-9 <= u <= 1 + 1e-9:
                best = max(best, t)
        return best


def _polygon(points: list[tuple[float, float]]) -> str:
    head, *tail = points
    return f"M{head[0]:.2f} {head[1]:.2f}" + "".join(f"L{x:.2f} {y:.2f}" for x, y in tail) + "Z"


def node_shape(kind: PopulationKind, cx: float, cy: float, r: float) -> NodeShape:
    """Outline of a node of the given kind, centred on (cx, cy)."""
    if kind == "excitatory":
        shift = 0.14 * r  # an equilateral triangle looks centred a little lower
        pts = [
            (cx, cy - r + shift),
            (cx + 0.866 * r, cy + 0.5 * r + shift),
            (cx - 0.866 * r, cy + 0.5 * r + shift),
        ]
    elif kind == "inhibitory":
        q = 0.88 * r
        d = (
            f"M{cx - q:.2f} {cy:.2f}"
            f"A{q:.2f} {q:.2f} 0 1 0 {cx + q:.2f} {cy:.2f}"
            f"A{q:.2f} {q:.2f} 0 1 0 {cx - q:.2f} {cy:.2f}Z"
        )
        ring = tuple(
            (cx + q * math.cos(2 * math.pi * k / 72), cy + q * math.sin(2 * math.pi * k / 72))
            for k in range(72)
        )
        return NodeShape(d, ring)
    elif kind == "stimulator":
        q = 0.95 * r
        pts = [
            (cx + q * math.cos(math.radians(a)), cy + q * math.sin(math.radians(a)))
            for a in (0, 60, 120, 180, 240, 300)
        ]
    elif kind == "recorder":
        pts = [
            (cx - 0.70 * r, cy - 0.60 * r),
            (cx + 1.00 * r, cy - 0.60 * r),
            (cx + 0.70 * r, cy + 0.60 * r),
            (cx - 1.00 * r, cy + 0.60 * r),
        ]
    else:
        h = 0.80 * r
        pts = [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]
    return NodeShape(_polygon(pts), tuple(pts))


def frame_width(is_population: bool) -> float:
    """Stroke width of a node frame: thick for a population, thin for one unit."""
    return 7.0 if is_population else 2.5


def fill_colour(kind: PopulationKind) -> str:
    if kind in ("excitatory", "inhibitory"):
        return THEME[kind]
    return THEME["device"] if kind in ("stimulator", "recorder") else THEME["generic"]


def edge_colour(sign: Sign, nature: Nature) -> str:
    """Standard edges are drawn in the neutral stroke colour; extensions in colour."""
    del sign  # the tip, not the colour, tells the sign
    return THEME["modulatory"] if nature == "modulatory" else THEME["stroke"]


def marker_id(sign: Sign, nature: Nature) -> str:
    if nature == "modulatory":
        return "nv-tip-modulatory"
    return f"nv-tip-{sign}"


def marker_defs() -> str:
    """The four edge tips. Each starts at the end of its path and points forward."""
    s, m, bg = THEME["stroke"], THEME["modulatory"], THEME["background"]
    common = 'markerUnits="userSpaceOnUse" orient="auto" refY="12"'
    return (
        f'<marker id="nv-tip-generic" {common} markerWidth="28" markerHeight="24" '
        f'viewBox="0 0 28 24" refX="2"><path d="M2 2L26 12L2 22" fill="none" stroke="{s}" '
        f'stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/></marker>'
        f'<marker id="nv-tip-excitatory" {common} markerWidth="24" markerHeight="24" '
        f'viewBox="0 0 24 24" refX="0"><path d="M0 1L24 12L0 23Z" fill="{s}"/></marker>'
        f'<marker id="nv-tip-inhibitory" {common} markerWidth="24" markerHeight="24" '
        f'viewBox="0 0 24 24" refX="0"><circle cx="12" cy="12" r="11" fill="{s}"/></marker>'
        f'<marker id="nv-tip-modulatory" {common} markerWidth="26" markerHeight="24" '
        f'viewBox="0 0 26 24" refX="1"><path d="M1 12L13 2L25 12L13 22Z" fill="{bg}" '
        f'stroke="{m}" stroke-width="3"/></marker>'
    )


def text(
    x: float,
    y: float,
    content: str,
    size: float,
    *,
    weight: str = "normal",
    fill: str | None = None,
    anchor: str = "start",
) -> str:
    """One line of text in the bundled font."""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT_FAMILY}" font-size="{size:.2f}" '
        f'font-weight="{weight}" text-anchor="{anchor}" fill="{fill or THEME["text"]}">'
        f"{escape(content)}</text>"
    )


def halo(text_svg: str, colour: str) -> str:
    """The wide outline of a text, drawn before it: legible where an edge crosses it."""
    outline = f'<text stroke="{colour}" stroke-width="7" stroke-linejoin="round" '
    return text_svg.replace("<text ", outline, 1)


def region_svg(left: float, top: float, width: float, height: float, name: str) -> tuple[str, str]:
    """The frame of a region, in two elements: the frame, then its name in the corner.

    The frame goes under the edges and the name over them, on a halo of the
    colour of the frame: an edge that comes in from the side stays legible.
    """
    name_svg = text(left + 16, top + 1.35 * REGION_SIZE, name, REGION_SIZE, fill=THEME["muted"])
    return (
        f'<rect x="{left:.2f}" y="{top:.2f}" width="{width:.2f}" height="{height:.2f}" rx="10" '
        f'fill="{THEME["region"]}"/>',
        halo(name_svg, THEME["region"]) + name_svg,
    )


def _legend_node(kind: PopulationKind, cx: float, cy: float, label: str, thick: bool) -> str:
    shape = node_shape(kind, cx, cy, 46)
    return (
        f'<path d="{shape.d}" fill="none" stroke="{THEME["stroke"]}" '
        f'stroke-width="{frame_width(thick):.2f}" stroke-linejoin="round"/>'
        + text(cx, cy + 92, label, 22, fill=THEME["muted"], anchor="middle")
    )


def _legend_edge(x: float, y: float, label: str, *, dashed: bool = False, tip: str = "") -> str:
    colour = THEME["modulatory"] if tip == "nv-tip-modulatory" else THEME["stroke"]
    dash = ' stroke-dasharray="14 10"' if dashed else ""
    marker = f' marker-end="url(#{tip})"' if tip else ""
    end = x + 170 - (MARKER_LENGTH if tip else 0)
    return (
        f'<path d="M{x:.2f} {y:.2f}L{end:.2f} {y:.2f}" fill="none" stroke="{colour}" '
        f'stroke-width="4"{dash}{marker}/>'
        + text(x + 85, y + 50, label, 22, fill=THEME["muted"], anchor="middle")
    )


def _legend_edge_bidirectional(x: float, y: float, label: str) -> str:
    """An edge with a generic tip at both ends, drawn as two halves from its middle."""
    mid = x + 85
    halves = "".join(
        f'<path d="M{mid:.2f} {y:.2f}L{end:.2f} {y:.2f}" fill="none" '
        f'stroke="{THEME["stroke"]}" stroke-width="4" marker-end="url(#nv-tip-generic)"/>'
        for end in (x + MARKER_LENGTH, x + 170 - MARKER_LENGTH)
    )
    return halves + text(mid, y + 50, label, 22, fill=THEME["muted"], anchor="middle")


def _legend_edge_annotated(x: float, y: float) -> str:
    """A probabilistic edge with its two annotations, placed as on a diagram."""
    # Imported here: draw.py holds the geometry and itself imports this module.
    from neurovisnn.core.draw import annotation_svg

    end = x + 170 - MARKER_LENGTH
    line = (
        f'<path d="M{x:.2f} {y:.2f}L{end:.2f} {y:.2f}" fill="none" stroke="{THEME["stroke"]}" '
        f'stroke-width="4" stroke-dasharray="14 10" marker-end="url(#nv-tip-generic)"/>'
    )
    annotations, _ = annotation_svg([(x, y), (end, y)], "p", "w ~ D")
    label = "concept above, parameterization below"
    return (
        line
        + "".join(annotations)
        + text(x + 85, y + 78, label, 22, fill=THEME["muted"], anchor="middle")
    )


def legend_svg() -> str:
    """The standard legend, drawn with the same functions as the diagrams."""
    width, height = 1520, 1676
    xs = [152 + 304 * i for i in range(5)]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f"<defs>{marker_defs()}</defs>",
        f'<rect width="{width}" height="{height}" fill="{THEME["background"]}"/>',
        text(32, 60, "How to read a Neurovisnn diagram", 34, weight="bold"),
        text(32, 126, "Node type: the shape", 26, weight="bold"),
    ]
    kinds: list[tuple[PopulationKind, str]] = [
        ("generic", "generic node"),
        ("excitatory", "excitatory neural node"),
        ("inhibitory", "inhibitory neural node"),
        ("stimulator", "stimulating device node"),
        ("recorder", "recording device node"),
    ]
    out += [_legend_node(k, x, 206, lab, False) for (k, lab), x in zip(kinds, xs, strict=True)]

    out.append(text(32, 388, "Node class: the frame, thin or thick", 26, weight="bold"))
    out.append(_legend_node("generic", xs[0], 468, "individual unit", False))
    out.append(_legend_node("generic", xs[1], 468, "population", True))

    out.append(text(32, 650, "Determinism: the line. Edge type: the tip", 26, weight="bold"))
    edges = [
        ("deterministic", False, ""),
        ("probabilistic", True, ""),
        ("generic edge", False, "nv-tip-generic"),
        ("excitatory edge", False, "nv-tip-excitatory"),
        ("inhibitory edge", False, "nv-tip-inhibitory"),
    ]
    out += [
        _legend_edge(x - 85, 706, lab, dashed=dash, tip=tip)
        for (lab, dash, tip), x in zip(edges, xs, strict=True)
    ]

    out.append(
        text(
            32,
            846,
            "Directionality: where the tips are. Annotations: along the edge",
            26,
            weight="bold",
        )
    )
    out.append(_legend_edge(xs[0] - 85, 902, "unidirectional", tip="nv-tip-generic"))
    out.append(_legend_edge_bidirectional(xs[1] - 85, 902, "bidirectional"))
    out.append(_legend_edge_annotated(xs[3] - 85, 902))

    out.append(text(32, 1042, "Neurovisnn extensions, always in colour", 26, weight="bold"))
    out.append(_legend_edge(xs[0] - 85, 1098, "modulatory projection", tip="nv-tip-modulatory"))

    # Activity: fill level and beads.
    cx, cy = xs[1], 1098
    shape = node_shape("excitatory", cx, cy, 46)
    level_top = shape.y_max - 0.55 * (shape.y_max - shape.y_min)
    out.append(
        f'<clipPath id="nv-legend-clip"><path d="{shape.d}"/></clipPath>'
        f'<rect x="{cx - 60:.2f}" y="{level_top:.2f}" width="120" '
        f'height="{shape.y_max - level_top:.2f}" fill="{THEME["excitatory"]}" '
        f'fill-opacity="0.38" clip-path="url(#nv-legend-clip)"/>'
        f'<path d="{shape.d}" fill="none" stroke="{THEME["stroke"]}" stroke-width="7" '
        f'stroke-linejoin="round"/>'
    )
    out.append(
        text(cx, cy + 92, "fill level: firing rate", 22, fill=THEME["muted"], anchor="middle")
    )
    bx = xs[2] - 85
    out.append(
        f'<path d="M{bx:.2f} {cy:.2f}L{bx + 146:.2f} {cy:.2f}" fill="none" '
        f'stroke="{THEME["stroke"]}" stroke-width="4" marker-end="url(#nv-tip-excitatory)"/>'
    )
    out += [
        f'<circle cx="{bx + dx:.2f}" cy="{cy:.2f}" r="9" fill="{THEME["excitatory"]}"/>'
        for dx in (26, 72, 118)
    ]
    out.append(
        text(
            xs[2], cy + 92, "beads: drive along the edge", 22, fill=THEME["muted"], anchor="middle"
        )
    )

    out += region_svg(xs[3] - 85, cy - 46, 170, 92, "L4")
    out.append(
        text(xs[3], cy + 92, "frame: declared region", 22, fill=THEME["muted"], anchor="middle")
    )

    # A named entry, as on a diagram: the name of the source, then the line and its tip.
    ex = xs[4] - 30
    out.append(
        text(ex - 8, cy + 7.2, "L4e", 20, weight="bold", fill=THEME["excitatory"], anchor="end")
    )
    out.append(
        f'<path d="M{ex:.2f} {cy:.2f}L{ex + 91:.2f} {cy:.2f}" fill="none" '
        f'stroke="{THEME["stroke"]}" stroke-width="4" marker-end="url(#nv-tip-excitatory)"/>'
    )
    out.append(
        text(xs[4], cy + 92, "named entry: from L4e", 22, fill=THEME["muted"], anchor="middle")
    )

    out.append(text(32, 1250, "Colour: repeats the shape and the tip", 26, weight="bold"))
    coloured: list[tuple[PopulationKind, str]] = [
        ("excitatory", "blue: excitatory"),
        ("inhibitory", "red: inhibitory"),
        ("stimulator", "grey: everything else"),
    ]
    for (kind, label), x in zip(coloured, xs, strict=False):
        filled = node_shape(kind, x, 1330, 46)
        out.append(f'<path d="{filled.d}" fill="{fill_colour(kind)}" fill-opacity="0.38"/>')
        out.append(_legend_node(kind, x, 1330, label, True))

    # The annotations of Fig 8, in words: the bundled font has no overline or strike-out.
    notes = [
        "Notation after Senk et al. (2022), PLoS Comput Biol 18(9): e1010086, Fig 8.",
        "Annotations along an edge. Above: concept (δ, Ω, X, p, N_syn, K_in, K_out) and "
        "constraint (A, M; struck out if prohibited).",
        "Below: parameterization (w with an overline: constant; w ~ D: distributed). "
        "Functional dependence: f(·), for instance p(r) or w(t).",
        "On a loop and on the two edges of a reciprocal pair, both annotations are on the "
        "outer side: concept first, parameterization under it.",
        "Neurovisnn does not draw bidirectional edges yet.",
    ]
    out += [text(32, 1490 + 34 * i, line, 20, fill=THEME["muted"]) for i, line in enumerate(notes)]
    out.append("</svg>")
    return "".join(out)
