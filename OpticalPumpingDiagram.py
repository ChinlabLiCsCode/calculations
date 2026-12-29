"""
Matplotlib helpers for drawing optical-pumping level diagrams.

Builds on :mod:`AlkaliBFieldShifts` for the actual atomic structure.  A diagram
is laid out like this (the left column is dropped entirely at B = 0)::

      energies vs B          level sticks
    +-----------------+  +-------------------+
    |                 |  |  excited state    |   <- 6P_3/2 (D2)
    |     (curves)    |  |  --- --- --- ---  |
    +-----------------+  +-------------------+
            }{                    }{              <- broken-axis marks
    +-----------------+  +-------------------+
    |     (curves)    |  |  ground state     |   <- 6S_1/2
    |                 |  |  --- --- --- ---  |
    +-----------------+  +-------------------+
              B                  m_F

Each row's two panels share a y-axis, so a level's height on the right lines up
exactly with its Breit-Rabi curve on the left.  The two level panels share an
x-axis (m_F), so a vertical arrow is exactly Delta m_F = 0 and the slope of an
arrow tells you its polarisation at a glance.

Levels are drawn as horizontal sticks centred on x = m_F, annotated with
|F, m_F> on the left and |m_I, m_J> on the right (either side can be replaced
with custom text).

Arrows are drawn on a transparent overlay spanning the whole figure, so they
can cross the axis break, and every label goes on a second overlay above that,
so text is never crossed by a line.  Arrow text can sit above the shaft, below
it, or `on` it -- masking the line, which reads better once a diagram is busy.  They can be straight, dashed or squiggly, can stop
short of the target level to indicate detuning, and can carry text above and/or
below the shaft, rotated to match the shaft angle.

`virtual_level` adds a dashed level a fixed number of MHz above or below a real
one -- the intermediate state of a Raman or two-photon leg -- and arrows can
start or end on it exactly as they do on a real sublevel.

An arrow endpoint written as ``(row, F, mF)`` names its own row, so arrows can
also run between two ground sublevels or between two excited ones, for microwave
and RF transitions.

Typical use::

    from AlkaliBFieldShifts import HyperfineStructure
    from OpticalPumpingDiagram import OpticalPumpingDiagram, manifold

    d = OpticalPumpingDiagram("Cs133", B=0.0,
                              ground_states=manifold(4),
                              excited_states=manifold(5))
    d.arrow((4, 3), (5, 4), color="C3", above=r"$\\sigma^+$")
    d.fig.savefig("pumping.pdf")

    # a Raman pair through a virtual level 700 MHz below F' = 4
    v = d.virtual_level("excited", (5, 4), -700, link=True, label=r"$\\Delta$")
    d.arrow((4, 3), v, color="C0")
    d.arrow((4, 4), v, color="C3", reverse=True)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import offset_copy

from AlkaliBFieldShifts import (ATOMS, HyperfineStructure, StateLabel,
                                _F_COLORS, _UNITS, _fmt)

__all__ = ["OpticalPumpingDiagram", "manifold", "select",
           "ArrowSpec", "VirtualLevel"]


# A state can be named by index, or by its zero-field (F, mF).  Anywhere an
# arrow takes an endpoint, a VirtualLevel handle works too.
StateSpec = Union[int, Tuple[float, float]]
# An arrow endpoint: a state in the row implied by its position, a
# (row, F, mF) triple that names the row itself, or a virtual level.
AnchorSpec = Union[int, Tuple[float, float], Tuple[str, float, float],
                   "VirtualLevel"]


# --------------------------------------------------------------------------
# State selection helpers
# --------------------------------------------------------------------------

Selector = Callable[[HyperfineStructure], List[int]]


def _as_set(value):
    """None, a single quantum number, or an iterable of them -> set or None."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return {float(value)}
    return {float(v) for v in value}


def select(F=None, mF=None, *, mF_min: Optional[float] = None,
           mF_max: Optional[float] = None, mI=None, mJ=None,
           where: Optional[Callable[[StateLabel], bool]] = None) -> Selector:
    """Build a sublevel selector from simple criteria.

    Returns a callable that :class:`OpticalPumpingDiagram` resolves against
    whichever level it is applied to, so the same selector works for the
    ground and excited structures.  Everything given is required at once::

        select(mF_min=2)                  # only m_F >= 2
        select(F=4, mF_min=0, mF_max=3)   # F = 4, and 0 <= m_F <= 3
        select(mJ=0.5)                    # the high-field m_J = +1/2 fan
        select(where=lambda l: l.mF % 2 == 0)

    Parameters
    ----------
    F, mF, mI, mJ : number or iterable of numbers, optional
        Keep only states whose quantum number is one of these.  ``F`` and
        ``mF`` are the zero-field labels, ``mI``/``mJ`` the Paschen-Back ones.
    mF_min, mF_max : float, optional
        Inclusive bounds on m_F, for the common "only the stretched end of the
        manifold" case.
    where : callable, optional
        Any further test, taking a
        :class:`~AlkaliBFieldShifts.StateLabel` and returning a bool.
    """
    wanted = {"F": _as_set(F), "mF": _as_set(mF),
              "mI": _as_set(mI), "mJ": _as_set(mJ)}

    def _select(struct: HyperfineStructure) -> List[int]:
        keep = []
        for i, lab in enumerate(struct.labels):
            # the quantum numbers are exact half-integers, so == is safe
            if any(v is not None and getattr(lab, name) not in v
                   for name, v in wanted.items()):
                continue
            if mF_min is not None and lab.mF < mF_min - 1e-9:
                continue
            if mF_max is not None and lab.mF > mF_max + 1e-9:
                continue
            if where is not None and not where(lab):
                continue
            keep.append(i)
        return keep

    bits = [f"{k}={sorted(v)}" for k, v in wanted.items() if v is not None]
    bits += [f"{k}={v}" for k, v in (("mF_min", mF_min), ("mF_max", mF_max))
             if v is not None]
    _select.__doc__ = "select " + (", ".join(bits) if bits else "everything")
    return _select


def manifold(*F_values: float) -> Selector:
    """Select whole F manifolds, e.g. ``manifold(3, 4)``.

    Shorthand for ``select(F=F_values)``; see :func:`select` for narrower cuts.
    """
    if not F_values:
        raise ValueError("manifold() needs at least one F value")
    return select(F=F_values)


ROWS = ("ground", "excited")


def _per_row(value, default):
    """Split a label option into ``{"ground": ..., "excited": ...}``.

    Any of the label options may be given either as a single value, which
    applies to both rows, or as a dict keyed by row name to set the ground and
    excited states independently::

        show_right_labels={"ground": False, "excited": True}

    A row left out of such a dict keeps the option's own default.  This stays
    unambiguous even for ``left_labels``/``right_labels``, whose per-state
    dicts are keyed by state index or by an ``(F, mF)`` pair and so never
    consist solely of the row names.
    """
    if isinstance(value, dict) and value and set(value) <= set(ROWS):
        return {row: value.get(row, default) for row in ROWS}
    return {row: value for row in ROWS}


def _resolve_one(struct: HyperfineStructure, spec: StateSpec) -> int:
    """Turn a single state specifier into an index into ``struct.labels``."""
    if isinstance(spec, (int, np.integer)):
        return int(spec)
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        return struct.state_index(float(spec[0]), float(spec[1]))
    raise TypeError(f"cannot interpret {spec!r} as a state; use an index or "
                    f"an (F, mF) pair")


def _resolve_many(struct: HyperfineStructure, spec) -> List[int]:
    """Turn a selection specifier into a sorted list of state indices.

    ``spec`` may be None (everything), a callable selector (see
    :func:`manifold`), or an iterable of index / (F, mF) specifiers.
    """
    if spec is None:
        return list(range(struct.dim))
    if callable(spec):
        return sorted(spec(struct))
    return sorted({_resolve_one(struct, s) for s in spec})


# --------------------------------------------------------------------------
# Virtual levels
# --------------------------------------------------------------------------

@dataclass
class VirtualLevel:
    """A dashed level drawn at a fixed energy offset from a real one.

    The thing you draw for a Raman or two-photon leg: a state that is not an
    eigenstate of the atom, sitting (say) 800 MHz below the D2 excited state,
    which arrows can start from or end on exactly like a real sublevel.

    Create these with :meth:`OpticalPumpingDiagram.virtual_level`; pass the
    returned handle straight to :meth:`OpticalPumpingDiagram.arrow` in place
    of an ``(F, mF)`` pair.

    Attributes
    ----------
    row : {"ground", "excited"}
        Which panel it lives in.  This decides which side of the axis break
        an arrow endpoint lands on, so put the level in the row it is
        physically closest to.
    mF : float
        Horizontal position, in m_F units.
    energy : float
        Absolute energy in MHz, in that row's frame (the same frame as
        ``E_gs``/``E_es``, i.e. measured from the row's hyperfine centroid).
    reference, offset : optional
        What it was defined relative to, kept for reference and for
        :meth:`OpticalPumpingDiagram.refresh`.
    """

    row: str
    mF: float
    energy: float
    reference: Optional[int] = None
    offset: float = 0.0
    artists: List = None

    def __post_init__(self):
        if self.artists is None:
            self.artists = []

    def __repr__(self) -> str:
        return (f"<VirtualLevel {self.row} m_F={_fmt(self.mF)} "
                f"at {self.energy:+.1f} MHz>")


# --------------------------------------------------------------------------
# Arrow bookkeeping
# --------------------------------------------------------------------------

@dataclass
class ArrowSpec:
    """Everything needed to (re)draw one transition arrow.

    Kept around so the arrows can be recomputed whenever the figure is
    re-laid-out (resize, ``tight_layout``, ``savefig(bbox_inches="tight")``),
    since they live in figure coordinates rather than in either axes.
    """

    # (F, mF), (row, F, mF), a state index, or a VirtualLevel.  The names are
    # the usual case; a (row, F, mF) endpoint may put either end in either row.
    ground: AnchorSpec
    excited: AnchorSpec
    reverse: bool = False           # True -> head on the ground state (decay)
    color: str = "0.15"
    lw: float = 1.4
    style: str = "straight"         # straight | dashed | dotted | squiggly
    alpha: float = 1.0
    head: bool = True
    head_size: float = 11.0         # points
    detuning: float = 0.0           # MHz; + = stop above the excited anchor
    frequency: Optional[float] = None   # absolute laser frequency, or None
    frequency_unit: str = "THz"         # the unit `frequency` is given in
    ground_offset: float = 0.0      # MHz; + = start above the ground anchor
    dx_source: float = 0.0          # m_F units, on the first endpoint
    dx_target: float = 0.0          # m_F units, on the second endpoint
    above: Optional[str] = None
    on: Optional[str] = None        # sits on the shaft, masking it
    below: Optional[str] = None
    text_fontsize: float = 8.0
    text_pad: float = 3.0           # points, perpendicular to the shaft
    text_align: Union[str, float] = "center"   # along the shaft
    text_align_pad: Optional[float] = None     # points; None -> four spaces
    text_ha: Optional[str] = None   # override the derived horizontal anchor
    text_backdrop: Optional[float] = None      # None -> the diagram's setting
    text_color: Optional[str] = None
    rotate_text: bool = True
    squiggle_amp: float = 3.0       # points
    squiggle_period: float = 11.0   # points
    zorder: float = 5.0
    shorten_start: float = 0.0      # points, pull the tail off the level
    shorten_end: float = 0.0        # points, pull the head off the level


def _truncate(pts: np.ndarray, cut: float) -> np.ndarray:
    """Trim ``cut`` units of arclength off the end of a polyline.

    Interpolates to land exactly ``cut`` from the tip, so it works for a plain
    two-point shaft as well as for a many-point squiggle.
    """
    if cut <= 0 or len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    target = s[-1] - cut
    if target <= 0:
        return pts[:1]
    k = int(np.searchsorted(s, target))
    if k == 0 or s[k] == s[k - 1]:
        return pts[:max(k, 1) + 1]
    t = (target - s[k - 1]) / (s[k] - s[k - 1])
    end = pts[k - 1] + t * (pts[k] - pts[k - 1])
    return np.vstack([pts[:k], end])


def _measure_widest(strings: Iterable[Optional[str]],
                    fontsize: float) -> float:
    """Rendered width in inches of the widest of ``strings``.

    Measured on a throwaway Agg canvas rather than estimated, because the
    labels vary a lot between isotopes -- "4,-3" for Cs against "11/2,-11/2"
    for K-40, which is more than twice as wide -- and custom labels can be
    anything at all.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    strings = [t for t in strings if t]
    if not strings:
        return 0.0
    fig = Figure(figsize=(1, 1), dpi=100)
    FigureCanvasAgg(fig)
    renderer = fig.canvas.get_renderer()
    widest = 0.0
    for text in strings:
        artist = fig.text(0, 0, text, fontsize=fontsize)
        widest = max(widest, artist.get_window_extent(renderer=renderer).width)
    return widest / 100.0


@lru_cache(maxsize=None)
def _four_space_width(fontsize: float) -> float:
    """Width of four spaces, in points, at ``fontsize``.

    The default inset that keeps end-aligned arrow text off the very tip or
    tail of the shaft.  Cached because it is wanted on every redraw.
    """
    return _measure_widest(["    "], fontsize) * 72.0


_TEXT_ALIGN_FRACTIONS = {"center": 0.5, "middle": 0.5,
                         "start": 0.0, "left": 0.0, "tail": 0.0,
                         "end": 1.0, "right": 1.0, "tip": 1.0}


def _point_at(pts: np.ndarray, frac: float) -> np.ndarray:
    """The point a given fraction of the way along a polyline, by arclength.

    Going by arclength rather than by vertex index means a squiggly shaft is
    measured along the wave, so its label sits where you would expect.
    """
    if len(pts) < 2:
        return pts[0]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return pts[0]
    target = float(np.clip(frac, 0.0, 1.0)) * s[-1]
    k = int(np.clip(np.searchsorted(s, target), 1, len(pts) - 1))
    if s[k] == s[k - 1]:
        return pts[k]
    t = (target - s[k - 1]) / (s[k] - s[k - 1])
    return pts[k - 1] + t * (pts[k] - pts[k - 1])


# --------------------------------------------------------------------------
# The diagram
# --------------------------------------------------------------------------

class OpticalPumpingDiagram:
    """An optical-pumping level diagram for one alkali isotope.

    Parameters
    ----------
    atom : str or Alkali
        Key into :data:`AlkaliBFieldShifts.ATOMS` ("Cs133", ...) or an
        :class:`~AlkaliBFieldShifts.Alkali`.
    B : float
        Magnetic field in Gauss at which the level sticks are drawn.  If this
        is zero the energy-vs-field column is omitted entirely.
    excited : str
        Which excited level to show, "D2" (default) or "D1".
    B_range : (float, float), optional
        Field range for the left column.  Defaults to (0, 1.15 * B).
    ground_states, excited_states : selector, optional
        Which sublevels to draw.  None (default) means all; otherwise a
        :func:`select` or :func:`manifold` selector, or an iterable of
        indices / (F, mF) pairs.  ``select`` covers the usual cuts --
        ``select(mF_min=2)`` for one end of a manifold,
        ``select(F=4, mF_min=0)`` to combine both -- and takes a ``where=``
        callable for anything else.
    ground_unit, excited_unit : {"MHz", "GHz", "auto"}
        Display unit for each row.  "auto" picks GHz when the level spread
        exceeds 2 GHz.
    level_width : float
        Length of each level stick, in m_F units.
    left_labels, right_labels : dict or callable, optional
        Override the default |F, mF> / |m_I, m_J> annotations.  A dict is keyed
        by state index or by (F, mF); a callable receives the
        :class:`~AlkaliBFieldShifts.StateLabel` and returns a string.  Return
        or map to ``None``/``""`` to suppress a single label.
    show_left_labels, show_right_labels : bool
        Turn either annotation column off wholesale.

    Per-row options
    ---------------
    ``left_labels``, ``right_labels``, ``show_left_labels``,
    ``show_right_labels`` and ``label_placement`` each accept either a single
    value, applied to both rows, or a dict keyed by row name so the ground and
    excited states are annotated independently::

        OpticalPumpingDiagram(
            "Cs133",
            # |mI,mJ> only where it is the meaningful label
            show_right_labels={"ground": False, "excited": True},
            # the crowded row gets the compact placement
            label_placement={"ground": "outward", "excited": "sides"},
            left_labels={"excited": lambda l: f"F'={_fmt(l.F)}"},
        )

    A row you leave out of such a dict keeps that option's default.  The two
    rows share one stick length and one figure width, so those are taken from
    whichever row needs the most room.
    label_placement : {"sides", "stacked", "outward", "away"}, or per-row dict
        "sides" (default) puts the two annotations at the left and right ends
        of each level stick.  That reads best for a handful of sublevels, but
        a full manifold leaves almost no gap between neighbouring m_F columns,
        so the figure has to grow very wide.  "stacked" instead puts the first
        annotation above the stick and the second below it, which gives each
        one a whole m_F column of room and keeps the figure compact.  Note
        that neither placement can help when two levels in the same m_F
        column are close in energy -- their labels then overlap vertically,
        and the fix is to select fewer sublevels.  "outward" also stacks the
        two annotations, but puts both of them on the side of each row that
        faces away from the transition -- above the excited levels, below the
        ground levels -- so that a dense fan of arrows never runs across
        them.  That is usually the right choice once a diagram has more than
        a couple of arrows.  Its one oddity is that the two lines swap over
        between the rows, because the first label always sits nearest the
        stick: |m_I, m_J> ends up above |F, m_F> in the excited row and below
        it in the ground row.  "away" is the same idea with that fixed --
        |F, m_F> stays the upper line and |m_I, m_J> the lower one in both
        rows, and only the stack as a whole moves from one side to the
        other.
    figsize : (float, float), optional
        Figure size in inches.  By default the width is worked out from the
        number of m_F columns and the space the labels need, and the height is
        6.5 in.  Pass this to take over completely -- it also overrides the
        16 in cap the automatic width stops at.
    width_ratios : (float, float)
        Relative widths of the energy-vs-field column and the level-stick
        column, default ``(1.0, 1.6)``.  Ignored at zero field, where the
        field column is not drawn.  The automatic figure width grows to suit,
        so the stick column keeps the room its labels need: widening the field
        column makes the whole figure wider rather than squeezing the levels.
    height_ratios : (float, float)
        Relative heights of the excited row and the ground row, default
        ``(1.0, 1.0)``.
    wspace, hspace : float
        Gap between the two columns and between the two rows, as a fraction of
        the average panel size (matplotlib's GridSpec convention).  The row gap
        is where the broken-axis marks sit, so widening ``hspace`` spreads them
        apart.
    optical_offset : {"top", "label", False}
        Each row is drawn relative to its own hyperfine centroid, which hides
        the optical line frequency the excited panel sits on.  "top" (default)
        writes it above that panel's y axis in matplotlib's offset style,
        "label" appends it to the y-axis label, and False leaves it out.  The
        ground row never gets one -- its centroid is the zero of the scheme.
    text_backdrop : float
        Opacity, 0 to 1, of a rounded patch drawn behind every label so that
        lines crossing underneath do not run through the glyphs.  0 (default)
        draws no patch.  Labels are always in front of the lines; this just
        clears the space around them.
    text_backdrop_color : str
        Colour of that patch, "white" by default.
    grid : bool or {"x", "y", "both"}
        Rule a grid on every panel, level sticks included (default True).  The
        horizontal lines sit on the shared y ticks, so they line up across the
        two columns and a level's energy can be traced back to the axis on the
        far left; the vertical ones fall on the m_F columns.  Pass "y" or "x"
        for one direction only, or False for none.
    title : str, False or None
        Figure suptitle.  None (the default) builds one from the isotope, the
        two levels and the field; a string replaces it; ``False`` (or ``""``)
        leaves the figure untitled and returns that space to the panels.  The
        text that ends up being used is kept as ``self.title``.

    Attributes
    ----------
    fig : matplotlib.figure.Figure
        The whole figure.
    ax_excited, ax_ground : Axes
        The level-stick panels (also as the shorter ``ax_e`` / ``ax_g``).
    ax_excited_field, ax_ground_field : Axes or None
        The energy-vs-field panels (``ax_eB`` / ``ax_gB``).  Both are None at
        zero field, where that column is not drawn at all.
    overlay : Axes
        Transparent full-figure axes, in figure-fraction coordinates, that the
        arrows are drawn on so they can cross the axis break.
    text_overlay : Axes
        A second such axes, above ``overlay``, holding every label the diagram
        draws -- level annotations, arrow text and virtual-level labels.  They
        live here rather than in the level panels because matplotlib draws an
        axes as a unit, so text inside a panel could never come out in front
        of an arrow crossing it.
    axes : dict
        All of the above by name, skipping any this diagram does not have.
    arrows, virtual_levels : list
        The live :class:`ArrowSpec` / :class:`VirtualLevel` objects; edit them
        and call :meth:`refresh`.
    """

    def __init__(self, atom, B: float = 0.0, excited: str = "D2", *,
                 B_range: Optional[Tuple[float, float]] = None,
                 ground_states=None, excited_states=None,
                 ground_unit: str = "auto", excited_unit: str = "auto",
                 level_width: Optional[float] = None,
                 level_lw: float = 1.8,
                 colors: Optional[Sequence[str]] = None,
                 left_labels=None, right_labels=None,
                 show_left_labels: bool = True,
                 show_right_labels: bool = True,
                 label_placement: str = "sides",
                 label_fontsize: float = 6.5,
                 label_pad: float = 2.5,
                 annotate_columns: bool = True,
                 figsize: Optional[Tuple[float, float]] = None,
                 height_ratios: Sequence[float] = (1.0, 1.0),
                 width_ratios: Sequence[float] = (1.0, 1.6),
                 wspace: float = 0.06,
                 hspace: float = 0.10,
                 optical_offset: Union[str, bool] = "top",
                 grid: Union[bool, str] = True,
                 text_backdrop: float = 0.0,
                 text_backdrop_color: str = "white",
                 n_field_points: int = 401,
                 title: Optional[Union[str, bool]] = None):
        self.atom = ATOMS[atom] if isinstance(atom, str) else atom
        self.B = float(B)
        self.gs = HyperfineStructure(self.atom, "ground")
        self.es = HyperfineStructure(self.atom, excited)
        self._excited_key = str(excited).strip().lower().replace(" ", "")

        # Each of these may be a single value, or a dict keyed by row name to
        # treat the ground and excited states differently.
        self.show_left_labels = _per_row(show_left_labels, True)
        self.show_right_labels = _per_row(show_right_labels, True)
        self.label_placement = _per_row(label_placement, "sides")
        for row, place in self.label_placement.items():
            if place not in ("sides", "stacked", "outward", "away"):
                raise ValueError(
                    f"label_placement for the {row} row must be 'sides', "
                    f"'stacked', 'outward' or 'away', got {place!r}")
        self._left_labels = _per_row(left_labels, None)
        self._right_labels = _per_row(right_labels, None)

        self.i_gs = _resolve_many(self.gs, ground_states)
        self.i_es = _resolve_many(self.es, excited_states)
        if not self.i_gs or not self.i_es:
            raise ValueError("state selection is empty")

        # Sticks have to leave room for whatever labels flank them: with
        # |F,mF> on the left and |mI,mJ> on the right there is very little
        # gap left between neighbouring m_F columns.
        if level_width is None:
            # the sticks share a length, so the hungrier row wins
            level_width = min(self._auto_level_width(row) for row in ROWS)
        self.level_width = float(level_width)
        self.level_lw = float(level_lw)
        self._palette = list(colors) if colors is not None else _F_COLORS
        self.label_fontsize = label_fontsize
        self.label_pad = label_pad

        if len(width_ratios) != 2 or min(width_ratios) <= 0:
            raise ValueError("width_ratios must be two positive numbers, "
                             "(field column, level column)")
        if len(height_ratios) != 2 or min(height_ratios) <= 0:
            raise ValueError("height_ratios must be two positive numbers, "
                             "(excited row, ground row)")
        self._wspace = float(wspace)
        self._hspace = float(hspace)
        if optical_offset not in ("top", "label", False, None):
            raise ValueError("optical_offset must be 'top', 'label' or False")
        self._optical_offset = optical_offset
        self._offset_on_ax_e = False
        if grid not in (True, False, "x", "y", "both"):
            raise ValueError("grid must be True, False, 'x', 'y' or 'both'")
        self.grid = grid
        if not 0.0 <= float(text_backdrop) <= 1.0:
            raise ValueError("text_backdrop must be an opacity in [0, 1]")
        self.text_backdrop = float(text_backdrop)
        self.text_backdrop_color = text_backdrop_color
        self._label_specs: List[Dict] = []
        self._label_artists: List = []

        self.has_field_panel = self.B != 0.0
        if B_range is None:
            B_range = (0.0, 1.15 * self.B) if self.has_field_panel else (0.0, 1.0)
        self.B_range = (float(B_range[0]), float(B_range[1]))

        # Energies (MHz) of the drawn states at the working field.
        self.E_gs = self.gs.energies(self.B)
        self.E_es = self.es.energies(self.B)

        # Display units per row.
        self._sg, self._ug = self._pick_unit(ground_unit, self.E_gs[self.i_gs])
        self._se, self._ue = self._pick_unit(excited_unit, self.E_es[self.i_es])

        self._build_figure(figsize, height_ratios, width_ratios, n_field_points,
                           title)
        self._draw_levels(annotate_columns)
        self._render_labels()

        self.virtual_levels: List[VirtualLevel] = []
        self.arrows: List[ArrowSpec] = []
        self._arrow_artists: List = []
        self._redrawing = False
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)

    # ------------------------------------------------------------- plumbing

    @staticmethod
    def _pick_unit(unit: str, energies_MHz: np.ndarray) -> Tuple[float, str]:
        """Return (scale factor from MHz, unit label)."""
        u = unit.lower()
        if u == "auto":
            span = float(np.ptp(energies_MHz)) if len(energies_MHz) > 1 else 0.0
            u = "ghz" if span > 2000.0 else "mhz"
        if u == "ghz":
            return 1e-3, "GHz"
        if u == "mhz":
            return 1.0, "MHz"
        raise ValueError(f"unknown unit {unit!r}; use 'MHz', 'GHz' or 'auto'")

    def _mF_columns(self) -> List[float]:
        """The m_F values that get a level stick in either panel."""
        return sorted({self.es.labels[i].mF for i in self.i_es} |
                      {self.gs.labels[i].mF for i in self.i_gs})

    _MARGIN_IN = 0.9          # horizontal room for the outermost labels
    _MAX_WIDTH_IN = 16.0
    _SLACK_IN = 0.07          # clear space demanded between adjacent labels
    _MIN_PER_UNIT = 0.34      # inches per m_F column with no labels at all

    def _auto_level_width(self, row: str) -> float:
        """Default stick length for one row, given what flanks it there."""
        n_side = (int(bool(self.show_left_labels[row])) +
                  int(bool(self.show_right_labels[row])))
        return ({2: 0.26, 1: 0.44, 0: 0.70}[n_side]
                if self.label_placement[row] == "sides" else 0.70)

    @staticmethod
    def _widest_inches(strings: Iterable[Optional[str]],
                       fontsize: float) -> float:
        """Rendered width in inches of the widest of ``strings``."""
        return _measure_widest(strings, fontsize)

    def _row_label_widths(self, row: str) -> Tuple[float, float]:
        """(left, right) label widths in inches for one row, as drawn."""
        # not _row_data(): this runs before the axes exist
        struct = self.gs if row == "ground" else self.es
        idx = self.i_gs if row == "ground" else self.i_es
        left, right = [], []
        for i in idx:
            lab = struct.labels[i]
            if self.show_left_labels[row]:
                left.append(self._label_for(
                    self._left_labels[row], i, lab,
                    lambda l: f"{_fmt(l.F)},{_fmt(l.mF)}"))
            if self.show_right_labels[row]:
                right.append(self._label_for(
                    self._right_labels[row], i, lab,
                    lambda l: f"{_fmt(l.mI)},{_fmt(l.mJ)}"))
        fs = self.label_fontsize
        return (self._widest_inches(left, fs), self._widest_inches(right, fs))

    def _per_unit(self, row: str) -> float:
        """Inches of figure width one m_F column needs, for one row."""
        w_left, w_right = self._row_label_widths(row)
        if self.label_placement[row] in ("stacked", "outward", "away"):
            # the labels sit over/under the stick, so a column only has to be
            # as wide as the wider of the two
            need = max(w_left, w_right)
            if need:
                need += self._SLACK_IN
            return max(self._MIN_PER_UNIT, need)
        # "sides": both labels plus the gaps holding them off the stick ends
        # have to fit in the (1 - level_width) space between neighbouring
        # sticks.  Counting label_pad here matters -- it is most of the
        # budget for a short label, and leaving it out puts adjacent labels
        # flush against each other.
        need = w_left + w_right
        if need:
            need += 2 * self.label_pad / 72.0 + self._SLACK_IN
        return max(self._MIN_PER_UNIT,
                   need / max(1.0 - self.level_width, 0.15))

    def _auto_width(self, n_mF: int, ncols: int, width_ratios) -> float:
        """Pick a figure width that gives the state labels room to breathe.

        Work backwards from the space one m_F column needs.  With ``sides``
        placement a column holds the stick *plus* both annotations, so the
        annotations have to fit in the gap left over between neighbouring
        sticks; with ``stacked`` placement they sit over and under the stick
        and only need to be as wide as the column itself.
        """
        # the two rows share the panel, so the hungrier one sets the width
        per_unit = max(self._per_unit(row) for row in ROWS)

        # x range actually spanned by the stick panel, in m_F units
        span = (n_mF - 1) + 2 * (0.5 + self.level_width)
        stick_inches = max(2.6, span * per_unit)
        if ncols == 2:
            stick_inches *= (width_ratios[0] + width_ratios[1]) / width_ratios[1]
        # _build_figure reserves 0.075*W + 2 * _MARGIN_IN of horizontal margin
        width = (stick_inches + 2 * self._MARGIN_IN) / 0.925
        if width > self._MAX_WIDTH_IN:
            # Whatever caused it -- many m_F columns, side labels, or a
            # width_ratios that leaves the stick column starved -- the labels
            # are about to crowd, so say so and name the ways out.
            hints = []
            if "sides" in self.label_placement.values():
                hints.append("use label_placement='stacked' or 'outward'")
                hints.append("drop one of show_left_labels/show_right_labels")
            if ncols == 2 and width_ratios[1] / sum(width_ratios) < 0.6:
                hints.append("give the level column more of width_ratios")
            hints.append("select fewer sublevels")
            hints.append(f"or pass figsize=({width:.0f}, 6.5) to allow it")
            warnings.warn(
                f"{n_mF} m_F columns want a {width:.1f} inch wide figure; "
                f"clipping to {self._MAX_WIDTH_IN:g} in, so the labels will "
                f"crowd.  You can " + ", ".join(hints) + ".", stacklevel=3)
        return float(np.clip(width, 5.0, self._MAX_WIDTH_IN))

    def _color(self, struct: HyperfineStructure, lab: StateLabel) -> str:
        F_values = list(struct.zero_field_F_values())
        return self._palette[F_values.index(lab.F) % len(self._palette)]

    def _build_figure(self, figsize, height_ratios, width_ratios,
                      n_field_points, title):
        ncols = 2 if self.has_field_panel else 1
        n_mF = len(self._mF_columns())
        if figsize is None:
            figsize = (self._auto_width(n_mF, ncols, width_ratios), 6.5)

        # None -> build one; a string -> use it; False or "" -> untitled, and
        # the space the suptitle would have taken goes back to the panels.
        if title is None:
            field = f"{self.B:g} G" if self.has_field_panel else "zero field"
            title = (f"{self.atom.name}  {self.gs.level.name} "
                     f"$\\rightarrow$ {self.es.level.name}   ({field})")
        self.title = title or ""

        # Reserve horizontal margin for the outermost state labels, which hang
        # off the ends of the first and last level sticks.
        margin = self._MARGIN_IN / figsize[0]
        self.fig = plt.figure(figsize=figsize)
        gs_kw = dict(height_ratios=list(height_ratios), hspace=self._hspace,
                     left=0.075 + margin, right=1.0 - margin,
                     top=0.90 if self.title else 0.955, bottom=0.09)
        if ncols == 2:
            gs_kw.update(width_ratios=list(width_ratios), wspace=self._wspace)
        grid = self.fig.add_gridspec(2, ncols, **gs_kw)

        col = ncols - 1                       # level sticks always last column
        self.ax_e = self.fig.add_subplot(grid[0, col])          # excited
        self.ax_g = self.fig.add_subplot(grid[1, col], sharex=self.ax_e)

        if self.has_field_panel:
            self.ax_eB = self.fig.add_subplot(grid[0, 0], sharey=self.ax_e)
            self.ax_gB = self.fig.add_subplot(grid[1, 0], sharey=self.ax_g)
            self._draw_field_panels(n_field_points)
            # y ticks belong to the field column; keep the stick column clean
            for ax in (self.ax_e, self.ax_g):
                ax.tick_params(labelleft=False, left=False)
        else:
            self.ax_eB = self.ax_gB = None
            self.ax_e.set_ylabel(f"$E/h$ ({self._ue})")
            self.ax_g.set_ylabel(f"$E/h$ ({self._ug})")

        # --- y limits: pad around the drawn levels ---
        # With a field column, take the range over the whole plotted field
        # sweep, not just at the working field -- otherwise selecting a few
        # sublevels leaves their Breit-Rabi curves running off the panel.
        if self.has_field_panel:
            Bs = np.linspace(*self.B_range, n_field_points)
            span_e = self.es.energies(Bs)[:, self.i_es] * self._se
            span_g = self.gs.energies(Bs)[:, self.i_gs] * self._sg
        else:
            span_e = self.E_es[self.i_es] * self._se
            span_g = self.E_gs[self.i_gs] * self._sg
        self._set_row_ylim(self.ax_e, span_e, float(np.ptp(self.E_es)) * self._se)
        self._set_row_ylim(self.ax_g, span_g, float(np.ptp(self.E_gs)) * self._sg)

        # --- x limits: common m_F range for both stick panels ---
        mFs = [self.es.labels[i].mF for i in self.i_es] + \
              [self.gs.labels[i].mF for i in self.i_gs]
        pad = 0.5 + self.level_width
        self.ax_e.set_xlim(min(mFs) - pad, max(mFs) + pad)
        self.ax_g.set_xticks(sorted({m for m in mFs}))
        self.ax_g.set_xticklabels([_fmt(m) for m in sorted({m for m in mFs})])
        self.ax_g.set_xlabel("$m_F$")

        for ax in (self.ax_e, self.ax_g):
            ax.tick_params(axis="x", length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)

        self._apply_grid()
        self._add_axis_break()

        # Two transparent full-figure overlays in figure coordinates: the
        # arrows on the lower one, every label on the upper one.  Matplotlib
        # draws an axes as a unit, so text living in the level panels could
        # never come out in front of arrows crossing them -- putting all the
        # text in its own axes above the arrows is what makes it readable.
        self.overlay = self._make_overlay(20)
        self.text_overlay = self._make_overlay(30)

        self._annotate_optical_offset()

        if self.title:
            self.fig.suptitle(self.title, fontsize=11, y=0.98)

    @staticmethod
    def _format_offset(centroid_MHz: float) -> str:
        """A hyperfine centroid in MHz, written as THz to kHz resolution."""
        thz = f"{centroid_MHz * 1e-6:.6f}".rstrip("0").rstrip(".")
        return f"+{thz} THz"

    def _annotate_optical_offset(self):
        """Say what a row's energy zero actually is.

        Each row is plotted relative to its own hyperfine centroid, so the
        excited panel silently drops the optical line frequency -- hundreds of
        THz.  Write it next to the axis that carries that row's y ticks, so
        the numbers on the excited panel can be read as absolute frequencies.
        """
        if not self._optical_offset:
            return
        for row in ROWS:
            struct = self.gs if row == "ground" else self.es
            centroid = struct.level.centroid
            if not centroid:            # the ground row is the zero itself
                continue
            field_ax = self.ax_gB if row == "ground" else self.ax_eB
            stick_ax = self.ax_g if row == "ground" else self.ax_e
            ax = field_ax if field_ax is not None else stick_ax
            text = self._format_offset(centroid)
            if self._optical_offset == "label":
                ax.set_ylabel(f"{ax.get_ylabel()}\n{text}")
            else:
                ax.text(0.0, 1.015, text, transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=8, color="0.35")
                if ax is self.ax_e:
                    # the column key shares this corner; push it to the right
                    self._offset_on_ax_e = True

    def _make_overlay(self, zorder: float):
        """A transparent axes covering the figure, in figure-fraction coords."""
        ax = self.fig.add_axes([0, 0, 1, 1], zorder=zorder)
        ax.set_axis_off()
        ax.patch.set_visible(False)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        return ax

    def _backdrop(self, alpha: Optional[float] = None) -> Dict:
        """`bbox=` kwargs putting a translucent pad behind a label, or {}."""
        a = self.text_backdrop if alpha is None else alpha
        if not a:
            return {}
        return dict(bbox=dict(facecolor=self.text_backdrop_color,
                              edgecolor="none", alpha=float(a),
                              boxstyle="round,pad=0.18"))

    def _set_row_ylim(self, ax, values_display: np.ndarray,
                      ref_span: float = 0.0):
        """Pad the y range around the drawn levels.

        Selecting a single F manifold at zero field leaves every level exactly
        degenerate, so the naive "pad by a fraction of the span" gives a
        zero-width axis whose transform then blows up.  Fall back to a
        fraction of the whole level's spread (``ref_span``) in that case.
        """
        lo, hi = float(np.min(values_display)), float(np.max(values_display))
        span = hi - lo
        degenerate = span <= 1e-9 * max(abs(lo), abs(hi), 1.0)
        if degenerate:
            lo = hi = 0.5 * (lo + hi)
            pad = 0.10 * ref_span if ref_span > 0 else max(abs(hi) * 0.2, 1.0)
        else:
            pad = 0.18 * span
        ax.set_ylim(lo - pad, hi + pad)

    def _draw_field_panels(self, n_field_points):
        """Breit-Rabi curves for the drawn states, with a marker at B."""
        Bs = np.linspace(*self.B_range, n_field_points)
        for ax, struct, idx, scale in ((self.ax_eB, self.es, self.i_es, self._se),
                                       (self.ax_gB, self.gs, self.i_gs, self._sg)):
            E = struct.energies(Bs) * scale
            for i in idx:
                ax.plot(Bs, E[:, i], lw=1.0, alpha=0.85,
                        color=self._color(struct, struct.labels[i]))
            # vertical cut at the working field + a dot on each level
            ax.axvline(self.B, color="0.4", lw=0.8, ls=":", zorder=1)
            here = struct.energies(self.B) * scale
            ax.plot(np.full(len(idx), self.B), here[idx], ".", ms=3.5,
                    color="0.2", zorder=3)
            ax.set_xlim(*self.B_range)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        self.ax_eB.set_ylabel(f"$E/h$ ({self._ue})")
        self.ax_gB.set_ylabel(f"$E/h$ ({self._ug})")
        self.ax_gB.set_xlabel("Magnetic field (G)")

    def _apply_grid(self):
        """Rule the same grid across every panel the diagram has.

        The level panels share their y ticks with the field panels, so the
        horizontal lines run straight across the figure and a level's energy
        can be read off the axis on the far left.  The vertical lines fall on
        the m_F columns.
        """
        if not self.grid:
            return
        axis = self.grid if isinstance(self.grid, str) else "both"
        for ax in (self.ax_e, self.ax_g, self.ax_eB, self.ax_gB):
            if ax is None:
                continue
            ax.set_axisbelow(True)      # under the levels and curves
            ax.grid(True, axis=axis, alpha=0.2, lw=0.5)

    def _add_axis_break(self):
        """Draw the '//' marks that stand in for the optical frequency gap."""
        pairs = [(self.ax_e, self.ax_g)]
        if self.has_field_panel:
            pairs.append((self.ax_eB, self.ax_gB))
        kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=9, linestyle="none",
                  color="k", mec="k", mew=1.0, clip_on=False, zorder=10)
        for top, bot in pairs:
            top.spines["bottom"].set_visible(False)
            bot.spines["top"].set_visible(False)
            top.tick_params(labelbottom=False, bottom=False)
            top.plot([0, 1], [0, 0], transform=top.transAxes, **kw)
            bot.plot([0, 1], [1, 1], transform=bot.transAxes, **kw)

    # --------------------------------------------------------------- levels

    def _label_for(self, spec, i: int, lab: StateLabel,
                   default: Callable[[StateLabel], str]) -> Optional[str]:
        """Resolve one annotation, honouring dict / callable overrides."""
        if spec is None:
            return default(lab)
        if callable(spec):
            return spec(lab)
        if i in spec:
            return spec[i]
        key = (lab.F, lab.mF)
        if key in spec:
            return spec[key]
        return default(lab)

    def _label_offsets(self, row: str):
        """Point offsets and alignments for one row's two annotations.

        Returns ``(first_dxdy, second_dxdy, first_kw, second_kw)`` with the
        offsets in points, applied later relative to whatever position the
        label ends up at on the text overlay.
        """
        pad = self.label_pad
        placement = self.label_placement[row]
        if placement == "sides":
            return ((-pad, 0.0), (pad, 0.0),
                    dict(ha="right", va="center"),
                    dict(ha="left", va="center"))
        if placement == "stacked":
            return ((0.0, pad), (0.0, -pad),
                    dict(ha="center", va="bottom"),
                    dict(ha="center", va="top"))
        # "outward" and "away" both stack the pair on the side of the row
        # facing away from the transition: above the excited levels, below the
        # ground ones.  They differ in what happens inside that stack.
        out = 1 if row == "excited" else -1
        line = self.label_fontsize * 1.25
        if self.show_left_labels[row] and self.show_right_labels[row]:
            near, far = pad, pad + line
            if placement == "away" and out > 0:
                # Keep F,mF the upper line and mI,mJ the lower one whichever
                # side the stack is on.  Above the stick that means the first
                # label is the outer one; "outward" instead always puts it
                # nearest the stick, so its two lines swap over between rows.
                near, far = far, near
        else:
            # Only one line is actually drawn, so let it sit against the stick
            # instead of hovering where the second line would have pushed it.
            near = far = pad
        va = "bottom" if out > 0 else "top"
        return ((0.0, out * near), (0.0, out * far),
                dict(ha="center", va=va),
                dict(ha="center", va=va))

    def _draw_levels(self, annotate_columns):
        """Draw the level sticks, and note where each label belongs.

        The sticks go in their own panel; the labels are only recorded here
        and are drawn later onto the text overlay by :meth:`_render_labels`,
        so that they end up in front of the arrows.
        """
        half = self.level_width / 2.0
        for row in ("excited", "ground"):
            struct, _E, scale, ax = self._row_data(row)
            idx = self.i_es if row == "excited" else self.i_gs
            E = struct.energies(self.B) * scale
            show_left = self.show_left_labels[row]
            show_right = self.show_right_labels[row]
            first_off, second_off, first_kw, second_kw = \
                self._label_offsets(row)
            sides = self.label_placement[row] == "sides"
            for i in idx:
                lab = struct.labels[i]
                y, x = float(E[i]), float(lab.mF)
                ax.plot([x - half, x + half], [y, y], lw=self.level_lw,
                        color=self._color(struct, lab), solid_capstyle="round",
                        zorder=3)
                anchor = (x - half, x + half) if sides else (x, x)
                if show_left:
                    txt = self._label_for(self._left_labels[row], i, lab,
                                          lambda l: f"{_fmt(l.F)},{_fmt(l.mF)}")
                    if txt:
                        self._add_label(ax, anchor[0], y, txt, first_off,
                                        first_kw)
                if show_right:
                    txt = self._label_for(self._right_labels[row], i, lab,
                                          lambda l: f"{_fmt(l.mI)},{_fmt(l.mJ)}")
                    if txt:
                        self._add_label(ax, anchor[1], y, txt, second_off,
                                        second_kw)

        if annotate_columns:
            self._annotate_columns()

    def _add_label(self, ax, x, y, text, offset, align, *, kind="level",
                   fontsize=None, color="0.25", backdrop=None):
        """Record a label to be drawn on the text overlay.

        ``x``/``y`` are data coordinates in ``ax``; ``offset`` is (dx, dy) in
        points.  Nothing is drawn until :meth:`_render_labels` runs, so the
        positions are always recomputed against the current layout.
        """
        self._label_specs.append(dict(
            ax=ax, x=float(x), y=float(y), text=text, offset=offset,
            align=dict(align), kind=kind, color=color, backdrop=backdrop,
            fontsize=self.label_fontsize if fontsize is None else fontsize))

    def _render_labels_incremental(self):
        """Draw only the labels recorded since the last render."""
        pending = self._label_specs[len(self._label_artists):]
        self._render_labels(pending)

    def _render_labels(self, specs=None):
        """Place every recorded label on the text overlay, in front."""
        for spec in (self._label_specs if specs is None else specs):
            px = spec["ax"].transData.transform((spec["x"], spec["y"]))
            xy = self.fig.transFigure.inverted().transform(px)
            dx, dy = spec["offset"]
            tf = offset_copy(self.text_overlay.transData, self.fig,
                             x=dx / 72.0, y=dy / 72.0, units="inches")
            artist = self.text_overlay.text(
                float(xy[0]), float(xy[1]), spec["text"], transform=tf,
                fontsize=spec["fontsize"], color=spec["color"], zorder=10,
                **spec["align"], **self._backdrop(spec["backdrop"]))
            artist.set_gid(spec["kind"])
            self._label_artists.append(artist)

    def _row_key(self, row: str) -> str:
        """The 'left: F,mF   right: mI,mJ' key for one row, or ''.

        Only columns still holding the default labels are described -- once
        the caller overrides one, naming it would be a lie.
        """
        where = {"sides": ("left", "right"),
                 "stacked": ("above", "below"),
                 "outward": ("inner", "outer"),
                 "away": ("upper", "lower")}[self.label_placement[row]]
        head = []
        if self.show_left_labels[row] and self._left_labels[row] is None:
            head.append(f"{where[0]}: $F,m_F$")
        if self.show_right_labels[row] and self._right_labels[row] is None:
            head.append(f"{where[1]}: $m_I,m_J$")
        return "   ".join(head)

    def _annotate_columns(self):
        """Caption the label convention above the top panel.

        One caption when both rows agree; otherwise name the rows, since the
        ground and excited states can now be annotated differently.
        """
        keys = {row: self._row_key(row) for row in ROWS}
        if keys["ground"] == keys["excited"]:
            text = keys["ground"]
        else:
            text = "     ".join(f"{row}  {keys[row]}" for row in
                                ("excited", "ground") if keys[row])
        if text:
            loc = "right" if self._offset_on_ax_e else "left"
            self.ax_e.set_title(text, fontsize=8, color="0.35",
                                loc=loc, pad=4)

    # --------------------------------------------------------------- arrows

    _ROW_ALIASES = {"ground": "ground", "gs": "ground", "g": "ground",
                    "lower": "ground", "excited": "excited", "es": "excited",
                    "e": "excited", "upper": "excited"}

    # Level names that could only ever mean the excited row, so that naming
    # the wrong one is an error rather than a silently misplaced arrow.
    _LEVEL_NAMES = ("d1", "d2", "p1/2", "p3/2", "p12", "p32")

    def _row(self, row: str) -> str:
        key = str(row).strip().lower().replace(" ", "")
        if key in self._ROW_ALIASES:
            return self._ROW_ALIASES[key]
        if key == self._excited_key:
            return "excited"
        if key in self._LEVEL_NAMES:
            raise ValueError(
                f"this diagram's excited level is {self.es.level.name} "
                f"({self._excited_key}), not {row!r}")
        raise ValueError(f"row must be 'ground' or 'excited', got {row!r}")

    def _row_data(self, row: str):
        """(structure, energies in MHz, MHz->display scale, axes) for a row."""
        if self._row(row) == "ground":
            return self.gs, self.E_gs, self._sg, self.ax_g
        return self.es, self.E_es, self._se, self.ax_e

    def _anchor(self, default_row: str, spec: AnchorSpec, dE: float = 0.0,
                dx: float = 0.0):
        """Resolve an arrow endpoint to (axes, x in m_F, y in display units).

        ``spec`` may be a state index, an (F, mF) pair -- both interpreted in
        ``default_row`` -- or a :class:`VirtualLevel`, which carries its own
        row and so overrides ``default_row``.
        """
        row, mF, energy = self._anchor_state(default_row, spec)
        _struct, _E, scale, ax = self._row_data(row)
        return ax, mF + dx, (energy + dE) * scale

    def _anchor_state(self, default_row: str, spec: AnchorSpec):
        """Resolve an endpoint to (row, m_F, energy in MHz).

        The energy is in that row's own frame -- measured from its hyperfine
        centroid -- which is what the panels plot.  Add the row's centroid to
        get an absolute optical frequency.
        """
        if isinstance(spec, VirtualLevel):
            return self._row(spec.row), spec.mF, spec.energy
        row = default_row
        if isinstance(spec, (tuple, list)) and len(spec) == 3:
            # (row, F, mF) -- naming the row explicitly overrides the position
            # the endpoint was passed in, which is how an arrow stays inside
            # one row (a microwave or RF transition).
            row, spec = spec[0], (spec[1], spec[2])
        row = self._row(row)
        struct, E, _scale, _ax = self._row_data(row)
        i = _resolve_one(struct, spec)
        return row, struct.labels[i].mF, float(E[i])

    def _row_centroid(self, row: str) -> float:
        """The row's hyperfine centroid, in MHz above the ground centroid."""
        struct = self.gs if self._row(row) == "ground" else self.es
        return struct.level.centroid

    def transition_frequency(self, spec: ArrowSpec) -> float:
        """Absolute frequency in MHz of the transition an arrow spans.

        Measured between the two anchors as drawn, so it accounts for the
        Zeeman shifts at this diagram's field, for a virtual level's offset,
        and for the optical line frequency when the ends are in different
        levels (it cancels for a same-row microwave or RF arrow).
        """
        row_g, _, e_g = self._anchor_state("ground", spec.ground)
        row_e, _, e_e = self._anchor_state("excited", spec.excited)
        return ((e_e + self._row_centroid(row_e)) -
                (e_g + self._row_centroid(row_g)))

    def detuning(self, spec: ArrowSpec) -> float:
        """Total offset in MHz applied to an arrow's ``excited`` end.

        The manual ``detuning`` plus, when ``frequency`` is set, how far the
        laser sits from the transition.  Positive is above the level.
        """
        offset = spec.detuning
        if spec.frequency is not None:
            unit = spec.frequency_unit
            if unit not in _UNITS:
                raise ValueError(f"unknown frequency_unit {unit!r}; use one "
                                 f"of {', '.join(_UNITS)}")
            laser_MHz = float(spec.frequency) / _UNITS[unit]
            offset += laser_MHz - self.transition_frequency(spec)
        return offset

    def level_xy(self, which: str, spec: AnchorSpec, dx: float = 0.0,
                 dE: float = 0.0) -> Tuple[float, float]:
        """Data coordinates of one level in its own stick panel.

        ``dx`` shifts in m_F units, ``dE`` in MHz (converted to display units).
        Accepts a :class:`VirtualLevel` as well as a real state.
        """
        _ax, x, y = self._anchor(which, spec, dE=dE, dx=dx)
        return x, y

    # ---------------------------------------------------------- virtual levels

    def virtual_level(self, row: str, reference: Optional[StateSpec] = None,
                      offset: float = 0.0, *, mF: Optional[float] = None,
                      width: Optional[float] = None, color: str = "0.45",
                      linestyle=(0, (4, 3)), lw: float = 1.2,
                      label: Optional[str] = None, label_side: str = "right",
                      label_fontsize: Optional[float] = None,
                      backdrop: Optional[float] = None,
                      link: bool = False, zorder: float = 2.0) -> VirtualLevel:
        r"""Draw a dashed "virtual" level offset from a real one.

        Parameters
        ----------
        row : {"ground", "excited"}
            Which panel to draw it in.  Arrow endpoints land on that side of
            the axis break, so choose the row the level is physically near.
        reference : index or (F, mF), optional
            The level to measure from.  ``None`` measures from that row's
            hyperfine centroid (energy zero).
        offset : float
            MHz above (+) or below (-) the reference.
        mF : float, optional
            Horizontal position; defaults to the reference level's m_F.
        width : float, optional
            Stick length in m_F units; defaults to 1.4x a real level, so a
            virtual level reads as something different at a glance.
        label : str, optional
            Text beside the level, e.g. ``r"$\Delta$"``.  ``label_side`` is
            one of "right", "left", "above", "below"; ``backdrop`` overrides
            the diagram's ``text_backdrop`` opacity for this label.
        link : bool
            Draw a faint dotted connector from the reference level up or down
            to the virtual one, which makes the offset obvious.

        Returns a :class:`VirtualLevel` handle to pass to :meth:`arrow`.
        """
        row = self._row(row)
        struct, E, scale, ax = self._row_data(row)

        if reference is None:
            i_ref, base_E, base_mF = None, 0.0, 0.0
        else:
            i_ref = _resolve_one(struct, reference)
            base_E = float(E[i_ref])
            base_mF = float(struct.labels[i_ref].mF)

        energy = base_E + float(offset)
        x = base_mF if mF is None else float(mF)
        half = (self.level_width * 1.4 if width is None else float(width)) / 2.0
        y = energy * scale

        vl = VirtualLevel(row=row, mF=x, energy=energy, reference=i_ref,
                          offset=float(offset))
        vl.artists.extend(ax.plot([x - half, x + half], [y, y],
                                  linestyle=linestyle, lw=lw, color=color,
                                  zorder=zorder, solid_capstyle="butt"))
        if link and i_ref is not None:
            # join the two actual points, so the connector still reads right
            # when the virtual level is placed at a different m_F
            vl.artists.extend(ax.plot([base_mF, x], [base_E * scale, y],
                                      linestyle=(0, (1, 3)), lw=0.8,
                                      color=color, zorder=1))
        if label:
            pad = self.label_pad
            place = {
                "right": ((pad, 0.0), dict(ha="left", va="center"), x + half),
                "left": ((-pad, 0.0), dict(ha="right", va="center"), x - half),
                "above": ((0.0, pad), dict(ha="center", va="bottom"), x),
                "below": ((0.0, -pad), dict(ha="center", va="top"), x),
            }
            if label_side not in place:
                raise ValueError("label_side must be right, left, above or below")
            offset, kw, xa = place[label_side]
            self._add_label(ax, xa, y, label, offset, kw, kind="virtual",
                            color=color, backdrop=backdrop,
                            fontsize=label_fontsize)
            self._render_labels_incremental()

        self.virtual_levels.append(vl)
        self._grow_ylim(ax, y)
        return vl

    def _grow_ylim(self, ax, y: float, frac: float = 0.12):
        """Extend a row's y range so a virtual level is not clipped.

        The padding is a fraction of the range the row will end up with, not
        of the range it started with -- a virtual level far outside the
        existing levels would otherwise land right on the axis edge.
        """
        lo, hi = ax.get_ylim()
        pad = frac * (max(hi, y) - min(lo, y))
        new = (min(lo, y - pad), max(hi, y + pad))
        if new != (lo, hi):
            ax.set_ylim(*new)

    def arrow(self, ground: StateSpec, excited: StateSpec, **kwargs) -> ArrowSpec:
        """Draw a transition arrow between a ground and an excited sublevel.

        Parameters
        ----------
        ground, excited : index, (F, mF), (row, F, mF), or VirtualLevel
            The two endpoints, drawn ground -> excited unless ``reverse=True``
            (spontaneous emission).  A bare index or ``(F, mF)`` is read in
            the row matching the argument's position.

            To keep an arrow inside one row -- a microwave or RF transition --
            name the row in the endpoint itself::

                d.arrow(("ground", 3, 3), ("ground", 4, 4))   # microwave
                d.arrow(("excited", 5, 4), ("excited", 5, 5)) # RF

            The row may be "ground"/"excited" (or "g"/"e", "gs"/"es") or this
            diagram's own excited level name, e.g. ``("D2", 5, 5)``.  Naming a
            level the diagram is not showing is an error rather than a
            silently misplaced arrow.

            A :class:`VirtualLevel` from :meth:`virtual_level` works in either
            position too, and carries its own row.
        color, lw, alpha : matplotlib line properties.
        style : {"straight", "dashed", "dotted", "squiggly"}
            "squiggly" draws a photon-style sine wave; tune it with
            ``squiggle_amp`` and ``squiggle_period`` (both in points).
        head : bool
            Draw the arrowhead.  ``head_size`` is in points.
        detuning : float
            MHz added to the *second* endpoint (the ``excited`` argument), so
            the arrow stops that far above (+) or below (-) it instead of on
            it -- the light being blue or red detuned, in the optical case
            these names are written for.
        frequency : float, optional
            An absolute laser frequency, in ``frequency_unit`` ("THz" by
            default; any of Hz, kHz, MHz, GHz, THz).  The arrow's tip is then
            placed where that frequency actually reaches: it lands above the
            target level if the laser is blue of the transition and below it
            if red, by exactly the detuning.  Landing on the level means the
            laser is resonant.  ``detuning`` is added on top, so leave it at
            0 unless you want a further manual nudge.  Read the numbers back
            with :meth:`transition_frequency` and :meth:`detuning`.
        ground_offset : float
            The same, in MHz, for the *first* endpoint (``ground``).
        dx_source, dx_target : float
            Horizontal offsets of the first and second endpoints, in m_F
            units -- source is the ``ground`` argument, target the ``excited``
            one, whatever rows they actually name.  Useful for fanning several
            arrows out of one level, or for routing a same-row arrow clear of
            the levels between its ends.  Note these follow the argument
            order, which is the drawn tail -> head direction unless
            ``reverse=True`` turns the arrow round.
        on : str
            Text placed *on* the shaft rather than beside it, rotated along
            it and masking the line behind, the way a contour label sits on
            its contour.  Usually the tidier choice once a diagram has enough
            arrows that the space beside them is spoken for.  It gets an
            opaque backdrop by default -- without one the shaft would run
            straight through the glyphs -- so set ``text_backdrop`` on the
            arrow to change or remove that.  Can be combined with ``above``
            and ``below``.
        above, below : str
            Text placed on either side of the shaft, and (unless
            ``rotate_text=False``) rotated to the shaft angle.  ``text_pad``
            is the perpendicular gap in points, measured from the straight
            tail-to-tip axis; a squiggly shaft also clears its own amplitude
            and gets a second ``text_pad`` on top, since its crests come round
            often enough that a straight-line gap reads as touching.
        text_align : str or float
            Where along the shaft the text sits: "center" (default), "start"
            (aliases "left", "tail") or "end" ("right", "tip"), or a float
            fraction of the shaft length -- 0 at the tail, 1 at the tip.
            Measured along the drawn path, so a squiggly shaft is followed
            around its wave.  At the two ends the text is anchored to run back
            along the arrow rather than off it, and inset a little so it does
            not sit flush against the tip or tail.
        text_align_pad : float, optional
            That inset, in points.  Defaults to the width of four spaces at
            the text's font size.  Ignored when the text is centred.
        text_ha : str, optional
            Override the horizontal anchor ("left", "center", "right") that
            ``text_align`` would otherwise pick.  Note this is relative to the
            rotated baseline, i.e. along the arrow, not across the screen.
        text_backdrop : float, optional
            Opacity of the patch behind this arrow's text, overriding the
            diagram-wide ``text_backdrop`` for this arrow alone.
        shorten_start, shorten_end : float
            Points trimmed off each end, so the arrow does not touch the level.

        Returns the :class:`ArrowSpec`, which stays live: edit its fields and
        call :meth:`refresh` to update the drawing.
        """
        for old_name, new_name in (("dx_ground", "dx_source"),
                                   ("dx_excited", "dx_target")):
            if old_name in kwargs:      # the names these had before
                kwargs.setdefault(new_name, kwargs.pop(old_name))
        spec = ArrowSpec(ground=ground, excited=excited, **kwargs)
        self._anchor("ground", ground)      # fail now, not at draw time
        self._anchor("excited", excited)
        self.arrows.append(spec)
        self._render_arrow(spec)
        return spec

    def arrows_from(self, ground: StateSpec, excited_states: Iterable[StateSpec],
                    **kwargs) -> List[ArrowSpec]:
        """Fan several arrows out of one level (e.g. a decay branch)."""
        return [self.arrow(ground, e, **kwargs) for e in excited_states]

    # -- geometry -----------------------------------------------------------

    def _endpoints_px(self, spec: ArrowSpec) -> Tuple[np.ndarray, np.ndarray]:
        """Tail and tip of the shaft, in display (pixel) coordinates.

        Each end is resolved through :meth:`_anchor`, so either may be a real
        sublevel or a virtual one, in either row.
        """
        ax_g, xg, yg = self._anchor("ground", spec.ground,
                                    dE=spec.ground_offset, dx=spec.dx_source)
        ax_e, xe, ye = self._anchor("excited", spec.excited,
                                    dE=self.detuning(spec),
                                    dx=spec.dx_target)
        pg = ax_g.transData.transform((xg, yg))
        pe = ax_e.transData.transform((xe, ye))
        tail, tip = (pe, pg) if spec.reverse else (pg, pe)
        return np.asarray(tail, float), np.asarray(tip, float)

    def _shaft_px(self, spec: ArrowSpec) -> np.ndarray:
        """The full shaft polyline in pixels, after trimming and squiggling."""
        p0, p1 = self._endpoints_px(spec)
        dpi_scale = self.fig.dpi / 72.0          # points -> pixels
        vec = p1 - p0
        length = float(np.hypot(*vec))
        if length < 1e-9:
            return np.array([p0, p1])
        unit = vec / length

        p0 = p0 + unit * spec.shorten_start * dpi_scale
        p1 = p1 - unit * spec.shorten_end * dpi_scale
        vec = p1 - p0
        length = float(np.hypot(*vec))
        if length < 1e-9:
            return np.array([p0, p1])
        unit = vec / length
        normal = np.array([-unit[1], unit[0]])

        if spec.style != "squiggly":
            return np.array([p0, p1])

        # Photon squiggle: an integer number of periods so it starts and ends
        # on the axis, with the last half-period flattened to leave a clean
        # straight run for the arrowhead.
        period = max(spec.squiggle_period * dpi_scale, 4.0)
        n_periods = max(1, int(round(length / period)))
        t = np.linspace(0.0, 1.0, max(64, 24 * n_periods))
        amp = spec.squiggle_amp * dpi_scale
        taper = np.clip(np.sin(np.pi * t) * 1.6, 0.0, 1.0)
        offs = amp * taper * np.sin(2 * np.pi * n_periods * t)
        return p0 + np.outer(t * length, unit) + np.outer(offs, normal)

    def _render_arrow(self, spec: ArrowSpec):
        """Draw one arrow onto the overlay, in figure-fraction coordinates."""
        pts_px = self._shaft_px(spec)
        to_fig = self.fig.transFigure.inverted().transform
        pts = to_fig(pts_px)

        dash = {"straight": "-", "squiggly": "-",
                "dashed": (0, (5, 3)), "dotted": (0, (1, 2))}[spec.style]

        # Reserve room for the head so the shaft does not show through it.
        head_px = (spec.head_size * (self.fig.dpi / 72.0) * 0.62
                   if spec.head else 0.0)
        shaft_px = _truncate(pts_px, head_px)

        line = Line2D(*to_fig(shaft_px).T, color=spec.color, lw=spec.lw,
                      linestyle=dash, alpha=spec.alpha, zorder=spec.zorder,
                      solid_capstyle="round")
        self.overlay.add_line(line)
        self._arrow_artists.append(line)

        if spec.head and len(pts_px) >= 2:
            a, b = to_fig(shaft_px[-1]), to_fig(pts_px[-1])
            patch = FancyArrowPatch(
                posA=a, posB=b, arrowstyle="-|>",
                mutation_scale=spec.head_size, color=spec.color,
                alpha=spec.alpha, lw=spec.lw, shrinkA=0, shrinkB=0,
                zorder=spec.zorder, transform=self.overlay.transData)
            self.overlay.add_patch(patch)
            self._arrow_artists.append(patch)

        self._render_arrow_text(spec, pts_px)

    def _render_arrow_text(self, spec: ArrowSpec, pts_px: np.ndarray):
        """Place the above/below labels along the shaft.

        By default they are centred on its length and rotated to its angle;
        ``text_align`` slides them towards either end.
        """
        if not (spec.above or spec.on or spec.below):
            return
        p0, p1 = pts_px[0], pts_px[-1]
        vec = p1 - p0
        length = float(np.hypot(*vec))
        if length < 1e-9:
            return
        unit = vec / length

        # Where along the shaft the label sits, and how it is anchored there.
        align = spec.text_align
        if isinstance(align, str):
            try:
                frac = _TEXT_ALIGN_FRACTIONS[align.strip().lower()]
            except KeyError:
                raise ValueError(
                    f"text_align must be a fraction or one of "
                    f"{sorted(set(_TEXT_ALIGN_FRACTIONS))}, got {align!r}"
                ) from None
        else:
            frac = float(align)
        # Take the position along the drawn path, but project it onto the
        # straight tail->tip axis.  On a squiggle the path point is up on a
        # crest or down in a trough, and offsetting perpendicular from there
        # would put the label half a wave too close on one side and too far
        # on the other.
        along = float(np.dot(_point_at(pts_px, frac) - p0, unit))
        anchor_px = p0 + unit * along
        # Anchor the text so it runs along the shaft rather than off its end.
        at_start, at_end = frac <= 0.01, frac >= 0.99
        ha = "left" if at_start else "right" if at_end else "center"
        if at_start or at_end:
            # Nudge it back in along the shaft so it is not flush against the
            # tip or the tail.  unit points tail -> tip, so the start moves
            # forward and the end moves back.
            gap = (_four_space_width(spec.text_fontsize)
                   if spec.text_align_pad is None else spec.text_align_pad)
            anchor_px = anchor_px + unit * gap * (self.fig.dpi / 72.0) * (
                1 if at_start else -1)

        # float() matters: a numpy scalar rotation propagates into
        # matplotlib's Agg text path and trips a deprecation warning.
        angle = float(np.degrees(np.arctan2(unit[1], unit[0])))
        flipped = False
        if angle > 90:            # keep text right-way-up
            angle -= 180
            flipped = True
        elif angle <= -90:
            angle += 180
            flipped = True
        baseline = angle          # the upright direction the text reads along
        if spec.rotate_text:
            # flipping the baseline reverses which way "left" runs
            if flipped:
                ha = {"left": "right", "right": "left"}.get(ha, ha)
        else:
            angle = 0.0
        if spec.text_ha is not None:
            ha = spec.text_ha

        # "Above" is the direction the glyph tops point, i.e. perpendicular to
        # the upright baseline.  Deriving it from the normalised angle rather
        # than from the arrow direction matters for a vertical arrow: there the
        # perpendicular has no vertical component at all, so a test on its sign
        # cannot tell the two sides apart and an upward and a downward arrow
        # end up with "above" on opposite sides.  Both normalise to the same
        # baseline, so both get the same answer this way.
        theta = np.radians(baseline)
        normal = np.array([-np.sin(theta), np.cos(theta)])

        xy = self.fig.transFigure.inverted().transform(anchor_px)
        xy = (float(xy[0]), float(xy[1]))   # plain floats: numpy scalars
                                            # trip a matplotlib text bug
        color = spec.text_color if spec.text_color is not None else spec.color
        # Clear the shaft by half a line width plus the requested pad.  A
        # squiggle needs the wave amplitude on top, and then a second pad
        # again: its crests arrive every few points, so a label set the same
        # distance off as it would be from a straight line reads as touching.
        pad = spec.text_pad + spec.lw / 2.0
        if spec.style == "squiggly":
            pad += spec.squiggle_amp + spec.text_pad
        # An on-shaft label is not offset at all; it needs a backdrop to mask
        # the line running underneath, so it gets an opaque one by default
        # rather than inheriting the diagram's (which is off by default).
        on_backdrop = (spec.text_backdrop if spec.text_backdrop is not None
                       else (self.text_backdrop or 1.0))
        for text, side, va, backdrop in (
                (spec.above, +1, "bottom", spec.text_backdrop),
                (spec.on, 0, "center", on_backdrop),
                (spec.below, -1, "top", spec.text_backdrop)):
            if not text:
                continue
            tf = offset_copy(self.text_overlay.transData, self.fig,
                             x=side * normal[0] * pad / 72.0,
                             y=side * normal[1] * pad / 72.0, units="inches")
            t = self.text_overlay.text(
                xy[0], xy[1], text, transform=tf, ha=ha, va=va,
                rotation=angle, rotation_mode="anchor",
                fontsize=spec.text_fontsize, color=color, zorder=10,
                **self._backdrop(backdrop))
            t.set_gid("arrow")
            self._arrow_artists.append(t)

    # -- redraw plumbing ----------------------------------------------------

    def refresh(self):
        """Recompute arrows and labels against the current axes positions."""
        for art in self._arrow_artists + self._label_artists:
            art.remove()
        self._arrow_artists = []
        self._label_artists = []
        self._render_labels()
        for spec in self.arrows:
            self._render_arrow(spec)

    def _on_draw(self, event):
        """Keep arrows and labels glued to the levels across re-layouts."""
        if self._redrawing:
            return
        self._redrawing = True
        try:
            self.refresh()
            self.overlay.draw(event.renderer)
            self.text_overlay.draw(event.renderer)
        finally:
            self._redrawing = False

    # -- the individual panels ---------------------------------------------
    #
    # ax_e / ax_g / ax_eB / ax_gB are the working names used throughout; the
    # properties below are the same objects under names you can read.

    @property
    def ax_excited(self):
        """Axes holding the excited-state level sticks."""
        return self.ax_e

    @property
    def ax_ground(self):
        """Axes holding the ground-state level sticks."""
        return self.ax_g

    @property
    def ax_excited_field(self):
        """Excited-state energy-vs-field axes, or None at zero field."""
        return self.ax_eB

    @property
    def ax_ground_field(self):
        """Ground-state energy-vs-field axes, or None at zero field."""
        return self.ax_gB

    @property
    def axes(self) -> Dict[str, "plt.Axes"]:
        """Every panel, by name, skipping any that this diagram does not have.

        Keys are "excited", "ground", "excited_field", "ground_field" and
        "overlay" (the transparent full-figure axes the arrows live on)::

            for name, ax in d.axes.items():
                ax.set_facecolor("0.97")
        """
        found = {"excited": self.ax_e, "ground": self.ax_g,
                 "excited_field": self.ax_eB, "ground_field": self.ax_gB,
                 "overlay": self.overlay, "text_overlay": self.text_overlay}
        return {k: v for k, v in found.items() if v is not None}

    def __repr__(self) -> str:
        where = f"B = {self.B:g} G" if self.has_field_panel else "B = 0"
        return (f"<OpticalPumpingDiagram {self.atom.name} "
                f"{len(self.i_gs)}+{len(self.i_es)} levels at {where}, "
                f"{len(self.virtual_levels)} virtual, "
                f"{len(self.arrows)} arrows>")
