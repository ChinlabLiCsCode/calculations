"""
Model of the Li/Cs Zeeman slower from J. Johansen's thesis (UChicago, 2017),
"Feshbach and Efimov resonances in a 6Li-133Cs atomic mixture", Sec. 2.5 / 2.7.

Recreates
    Fig. 2.9   winding pattern of the Zeeman slower coils
    Fig. 2.10  slower field for Li MOT loading  (Table 2.2 currents)
    Fig. 2.16  slower field for Cs MOT loading  (Table 2.4 currents, bonus)

The field model is a stack of current loops built from the winding pattern
(on-axis Biot-Savart) with no other input. There are two coordinates:

    x  : position from the gate-valve (oven) end of the windings   (Fig. 2.9)
    z  : position from the chamber end of the slower               (Figs 2.10, 2.16)
         z = z0 - x, so the high-field end sits at large z.

Where the numbers come from
---------------------------
* Winding pattern: digitized from the scanned lab-book plot (Fig. 2.9). Each
  hatched bar is one axial turn column, with a 2.000 mm pitch, so the wire is
  ~2 mm. There are 139 forward columns from x = 0 to 278 mm, then a 12 mm gap,
  then the 2-column x 15-layer reversed coil. The section boundaries are the
  hand-drawn marks at x = 62 mm and x = 142 mm.
* Section labels: the thesis (Fig. 2.9 caption) notes the labels were later
  reversed. Fig. 2.9 calls the oven-end section "#1"; Tables 2.2/2.4 call the
  chamber-end section "1". This module uses the *table* convention:
      section 1 = reversed coil at the chamber end   (old #4)
      section 2 = x 142-278 mm                       (old #3)
      section 3 = x  62-142 mm                       (old #2)
      section 4 = x   0- 62 mm, oven end, 22 layers  (old #1)
* Thesis curves: THESIS_FIG_2_10 and THESIS_FIG_2_16 are the exact plotted
  values, pulled from the vector paths in the PDF. They are not hand-traced.
* Wire: assumed 2 mm square, so the radial layer pitch equals the 2 mm axial
  pitch. Letting the radial pitch float gives 2.8 mm and only a slightly better
  match (Li 9.4 G, Cs 0.74 G rms); use `fit_to_thesis(fix_dr=None)` for that.
* Geometry not recorded in the thesis (bore radius, offset z0) plus one global
  scale factor were fit jointly to the Li and Cs curves (see `fit_to_thesis`).
  A single geometry reproduces both (Li rms ~10 G on a 570 G peak, Cs rms
  ~0.8 G on 40 G), which is a good sign the digitized
  pattern and the section/sign assignment are right. The fit prefers section 1
  reversed, as the text says. The ~0.85 scale means the drawn pattern holds
  about 15 % more amp-turns than the measured coil response. It may be fewer
  real turns than drawn, or a probe/current calibration offset.
* Cs section 5 (2D-MOT compensation coil before the slower) has no recorded
  geometry and is not modelled, so the Cs comparison is only fit for z < 0.22 m.

Usage
-----
All three figures go in one stacked figure on a shared x axis (from the gate
valve, so atoms move left to right; the thesis z is on the top axis):

    python ZeemanSlower.py                                  # thesis currents -> zeeman_slower.pdf
    python ZeemanSlower.py --li 5.1 8.0 7.1 9.0 -o test.pdf # Li sections 1-4 (A)
    python ZeemanSlower.py --cs 0.6 1.2 0.4 0.1 --show      # Cs sections 1-4 (A)

    from ZeemanSlower import plot_summary, ZeemanSlower, LI_CURRENTS
    plot_summary(li_currents={2: 8.0})  # partial dict: only section 2 changes
    B = ZeemanSlower().field(z, {**LI_CURRENTS, 4: 9.0})   # Gauss, z in m

Currents are magnitudes in the normal wiring direction (section 1 already
reversed). A negative value flips that section.
"""

from dataclasses import dataclass, replace

import numpy as np

MU0 = 4e-7 * np.pi
TESLA_TO_GAUSS = 1e4

# --------------------------------------------------------------------------
# Winding pattern (Fig. 2.9)
# --------------------------------------------------------------------------
PITCH = 2.0e-3  # axial turn pitch (m), measured from the bar spacing in Fig. 2.9
WIRE_SIZE = 2.0e-3  # assumed square wire side (m) -> default radial layer pitch

# (number of adjacent columns, layers high), starting at the gate-valve end
WINDING_RUNS = [
    (8, 22), (1, 19), (3, 18), (5, 17), (6, 16), (8, 15),      # section 4 (31 cols)
    (4, 13), (5, 12), (19, 11), (7, 10), (5, 11),              # section 3 (40 cols)
    (5, 11), (8, 9), (11, 8), (13, 7), (7, 6), (16, 5), (5, 4), (3, 3),  # section 2 (68 cols)
]
N_MAIN = sum(n for n, _ in WINDING_RUNS)  # 139 columns, x = 0 ... 278 mm

# column-index ranges [start, stop) for each section; table (new) numbering
SECTION_COLUMNS = {4: (0, 31), 3: (31, 71), 2: (71, N_MAIN), 1: (145, 147)}
REVERSED_LAYERS = 15                 # section 1 is 2 columns x 15 layers
SECTION_SIGN = {1: -1, 2: +1, 3: +1, 4: +1}
OLD_LABEL = {1: "#4", 2: "#3", 3: "#2", 4: "#1"}  # labels written in Fig. 2.9


def column_layers():
    """Return (column x-centres from GV end [m], layers, section) for every column."""
    layers = np.concatenate([[h] * n for n, h in WINDING_RUNS])
    a, b = SECTION_COLUMNS[1]
    idx = np.r_[np.arange(N_MAIN), np.arange(a, b)]
    layers = np.r_[layers, [REVERSED_LAYERS] * (b - a)]
    section = np.empty(len(idx), int)
    for s, (lo, hi) in SECTION_COLUMNS.items():
        section[(idx >= lo) & (idx < hi)] = s
    return (idx + 0.5) * PITCH, layers.astype(int), section


# --------------------------------------------------------------------------
# Currents (Tables 2.2 and 2.4). Magnitudes; sign is applied via SECTION_SIGN.
# --------------------------------------------------------------------------
LI_CURRENTS = {1: 5.1, 2: 7.2, 3: 7.1, 4: 8.5}
CS_CURRENTS = {1: 0.6, 2: 1.0, 3: 0.4, 4: 0.1}  # + section 5 = 1.1 A (not modelled)

# --------------------------------------------------------------------------
# Thesis curves, extracted from the PDF vector paths (z in m, B in G)
# --------------------------------------------------------------------------
THESIS_Z = np.r_[np.arange(-120, 0, 10), np.arange(0, 326, 5)] * 1e-3
THESIS_FIG_2_10 = np.array([  # Li, Table 2.2 currents
    0.94, 0.49, -0.12, 0.41, 0.01, -0.11, -0.16, 1.89, 1.52, 2.60, 3.84, 4.55, 6.14,
    8.37, 8.95, 12.99, 16.79, 20.91, 29.71, 37.03, 48.56, 59.51, 77.71, 98.73,
    117.33, 139.96, 152.80, 168.33, 184.94, 197.25, 208.90, 223.42, 231.78, 240.77,
    253.11, 264.42, 277.31, 288.34, 293.66, 300.37, 307.26, 319.72, 325.09, 330.93,
    342.87, 351.74, 347.35, 354.63, 357.36, 360.05, 370.77, 385.42, 399.35, 405.66,
    411.29, 414.20, 420.42, 433.39, 447.37, 450.26, 451.81, 470.86, 478.71, 477.71,
    477.48, 496.90, 524.64, 540.45, 541.72, 561.84, 567.98, 560.83, 547.31, 519.50,
    487.20, 463.31, 414.15, 368.87])
THESIS_FIG_2_16 = np.array([  # Cs, Table 2.4 currents (includes section 5)
    0.01, 0.02, -0.07, -0.01, -0.03, -0.09, 0.05, 0.26, 0.22, 0.33, 0.55, 0.56, 0.69,
    1.03, 1.15, 1.56, 2.01, 2.64, 3.86, 4.83, 6.45, 7.96, 10.43, 13.28, 15.74, 18.91,
    20.57, 22.68, 24.83, 26.30, 27.84, 29.70, 30.70, 31.84, 33.36, 34.74, 36.04,
    37.30, 37.70, 38.22, 38.76, 39.45, 39.46, 39.54, 39.58, 39.25, 37.76, 36.24,
    34.20, 32.09, 30.54, 29.27, 27.94, 26.92, 25.49, 24.46, 23.79, 23.65, 23.33,
    22.51, 21.40, 20.64, 19.48, 17.62, 16.24, 15.19, 13.91, 12.98, 11.74, 10.97,
    10.35, 9.67, 9.06, 8.41, 7.55, 7.08, 6.34, 5.59])


# --------------------------------------------------------------------------
# Field model
# --------------------------------------------------------------------------
def loop_field_on_axis(z, R, I=1.0):
    """On-axis Bz (T) of a loop of radius R at z=0 carrying current I."""
    return MU0 * I * R**2 / (2 * (R**2 + z**2) ** 1.5)


@dataclass(frozen=True)
class ZeemanSlower:
    """Loop-stack model of the slower; defaults come from `fit_to_thesis()`."""
    R0: float = 0.0230      # radius of the innermost layer's inner edge (m)
    dr: float = WIRE_SIZE   # radial pitch per layer (m); 2 mm square wire
    z0: float = 0.3257      # z coordinate of the gate-valve end of the windings (m)
    scale: float = 0.846    # overall amp-turn efficiency (1 = pattern taken literally)

    def x_to_z(self, x):
        return self.z0 - np.asarray(x)

    def section_response(self, z, section):
        """Field per amp (G/A) on axis from one section, including its sign."""
        z = np.atleast_1d(np.asarray(z, float))
        x, layers, sec = column_layers()
        B = np.zeros_like(z)
        for xc, n in zip(x[sec == section], layers[sec == section]):
            R = self.R0 + self.dr * (np.arange(n) + 0.5)
            B += loop_field_on_axis(z[:, None] - self.x_to_z(xc), R[None, :]).sum(1)
        return SECTION_SIGN[section] * self.scale * B * TESLA_TO_GAUSS

    def section_fields(self, z, currents):
        """Dict section -> field (G) for the given currents (A, magnitudes)."""
        return {s: I * self.section_response(z, s) for s, I in currents.items()}

    def field(self, z, currents):
        """Total on-axis field (G) at z (m, Fig. 2.10 coordinate)."""
        return sum(self.section_fields(z, currents).values())

    def field_at_x(self, x, currents):
        """Total on-axis field (G) vs. x, distance from the gate-valve end (m)."""
        return self.field(self.x_to_z(x), currents)


def fit_to_thesis(cs_zmax=0.22, fix_dr=WIRE_SIZE):
    """Joint least-squares fit of (R0, dr, z0, scale) to Figs 2.10 and 2.16.

    By default dr is held at the square-wire size; fix_dr=None lets it float.

    Residuals are normalised by each curve's peak so Li and Cs weigh equally.
    Cs points above `cs_zmax` are excluded because of the unmodelled section 5.
    """
    from scipy.optimize import least_squares
    m = THESIS_Z < cs_zmax

    def resid(p):
        zs = ZeemanSlower(R0=p[0], dr=fix_dr or p[1], z0=p[2], scale=p[3])
        rl = (zs.field(THESIS_Z, LI_CURRENTS) - THESIS_FIG_2_10) / 570
        rc = (zs.field(THESIS_Z[m], CS_CURRENTS) - THESIS_FIG_2_16[m]) / 40
        return np.r_[rl, rc]

    f = least_squares(resid, [0.02, 2e-3, 0.33, 0.9],
                      bounds=([3e-3, 5e-4, 0.25, 0.3], [0.08, 0.01, 0.40, 2.0]))
    R0, dr, z0, k = f.x
    return ZeemanSlower(R0=R0, dr=fix_dr or dr, z0=z0, scale=k)


def rms_error(zs):
    """(Li rms over all z, Cs rms over z < 0.22 m) in Gauss."""
    li = zs.field(THESIS_Z, LI_CURRENTS) - THESIS_FIG_2_10
    m = THESIS_Z < 0.22
    cs = zs.field(THESIS_Z[m], CS_CURRENTS) - THESIS_FIG_2_16[m]
    return np.sqrt(np.mean(li**2)), np.sqrt(np.mean(cs**2))


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
SECTION_COLOR = {4: "#2a78d6", 3: "#eb6834", 2: "#1baf7a", 1: "#eda100"}
INK, INK_MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK)


def _current_label(s, I):
    rev = SECTION_SIGN[s] * I < 0
    return f"Sec. {s}: {abs(I):.2f} A" + (" (reversed)" if rev else "")


def plot_winding_pattern(ax=None, zs=None, coord="x", grid=True):
    """Recreate Fig. 2.9 as a half cross-section of the coil.

    Every turn is drawn as one cell, PITCH wide (axial) and zs.dr tall (radial),
    starting at the bore radius zs.R0. The y-axis is radius from the beam axis
    (mm), with the layer count on the right. grid=False draws solid sections.

    coord="x" plots against distance from the gate-valve end, as in the thesis.
    coord="z" plots against the Fig. 2.10 coordinate. The other coordinate goes
    on the top axis.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 3.6), constrained_layout=True)
    zs = zs or ZeemanSlower()
    R0, dr = zs.R0 * 1e3, zs.dr * 1e3  # mm
    x, layers, sec = column_layers()
    pos = x if coord == "x" else zs.x_to_z(x)
    edge = dict(edgecolor="white", linewidth=0.35) if grid else dict(linewidth=0)
    for s in (4, 3, 2, 1):
        m = sec == s
        cells = [Rectangle((p - PITCH / 2, R0 + k * dr), PITCH, dr)
                 for p, n in zip(pos[m], layers[m]) for k in range(n)]
        ax.add_collection(PatchCollection(cells, facecolor=SECTION_COLOR[s], **edge))
        rev = "\nreversed" if SECTION_SIGN[s] < 0 else ""
        ax.annotate(f"Sec. {s}\n(Fig 2.9 {OLD_LABEL[s]}){rev}",
                    (pos[m].mean(), R0 + layers[m].max() * dr),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhline(0, color=INK_MUTED, lw=0.8, ls="-.")  # beam axis
    ax.axhspan(0, R0, color=GRID, alpha=0.35, lw=0, zorder=0)
    ax.set_ylim(-3, R0 + 31 * dr)
    ax.set_ylabel("Radius (mm)", color=INK)
    _style(ax)
    layer_ax = ax.secondary_yaxis("right", functions=(lambda r: (r - R0) / dr,
                                                      lambda n: R0 + n * dr))
    layer_ax.set_ylabel("Layers", color=INK_MUTED, fontsize=8)
    layer_ax.set_yticks([0, 5, 10, 15, 20])
    layer_ax.tick_params(colors=INK_MUTED, labelsize=8)
    conv = (lambda u: zs.z0 - u, lambda u: zs.z0 - u)  # x <-> z, its own inverse
    top = ax.secondary_xaxis("top", functions=conv)
    top.tick_params(colors=INK_MUTED, labelsize=8)
    if coord == "x":
        ax.set_xlim(*X_RANGE)
        ax.set_xlabel("Position from gate-valve (oven) end, x (m)", color=INK)
        top.set_xlabel("z = position from chamber end (m), as in Fig. 2.10",
                       color=INK_MUTED, fontsize=8)
    else:
        ax.set_xlim(*sorted(zs.x_to_z(np.array(X_RANGE))))
        ax.set_xlabel("Position from chamber end of slower, z (m)", color=INK)
        top.set_xlabel("x = position from gate-valve (oven) end (m), as in Fig. 2.9",
                       color=INK_MUTED, fontsize=8)
    return ax


X_RANGE = (-0.08, 0.45)  # default plot window in x (m); covers the thesis z range


def plot_field(currents, thesis=None, ax=None, zs=None, show_sections=True,
               title="", x=None, thesis_label="Thesis curve (from PDF)", coord="x"):
    """Recreate Fig. 2.10 / 2.16: on-axis field with per-section contributions.

    `currents` maps section -> current (A). Positive means the normal wiring
    direction (section 1 is reversed), and a negative value flips that section.
    coord="x" (default) plots against distance from the gate-valve end, so the
    atoms move left to right. coord="z" uses the thesis convention (chamber end
    at 0). `x` is the grid of plot positions in the chosen coordinate.
    """
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    zs = zs or ZeemanSlower()
    if x is None:
        x = np.linspace(*X_RANGE, 600)
        if coord == "z":
            x = zs.x_to_z(x)[::-1]
    to_plot = (lambda z: zs.z0 - z) if coord == "x" else (lambda z: z)
    z = zs.x_to_z(x) if coord == "x" else x  # the model is evaluated in z
    parts = zs.section_fields(z, currents)
    total = sum(parts.values())
    if show_sections:
        for s in sorted(parts):
            ax.plot(x, parts[s], color=SECTION_COLOR[s], lw=1.2, ls="--",
                    label=_current_label(s, currents[s]))
    ax.plot(x, total, color=INK, lw=2, label=f"Model total (peak {total.max():.0f} G)")
    if thesis is not None:
        ax.plot(to_plot(THESIS_Z), thesis, "o", ms=4, mfc="white", mec=INK_MUTED, mew=1,
                label=thesis_label, zorder=3)
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ends = to_plot(zs.x_to_z([0.0, N_MAIN * PITCH]))
    ax.axvspan(ends.min(), ends.max(), color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("Position from gate-valve (oven) end, x (m)" if coord == "x"
                  else "Position from chamber end of slower, z (m)", color=INK)
    ax.set_ylabel("B (G)", color=INK)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _style(ax)
    return ax


def plot_summary(li_currents=None, cs_currents=None, zs=None, show_sections=True,
                 x=None, save=None):
    """Figs 2.9, 2.10 and 2.16 stacked on one shared axis.

    The shared axis is x, measured from the gate-valve (oven) end, so the atoms
    travel left to right. The thesis z (from the chamber end) is on the top axis.

    li_currents / cs_currents: section -> current (A). Partial dicts are merged
    over the thesis tables, so `plot_summary(li_currents={2: 8.0})` changes only
    section 2. The thesis curves are always overlaid for reference (they are for
    the table currents). Returns the figure.
    """
    import matplotlib.pyplot as plt
    zs = zs or ZeemanSlower()
    li = {**LI_CURRENTS, **(li_currents or {})}
    cs = {**CS_CURRENTS, **(cs_currents or {})}
    x = np.linspace(*X_RANGE, 600) if x is None else x

    fig, axs = plt.subplots(3, 1, figsize=(9, 9.5), sharex=True, constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[0.8, 1, 1]))
    plot_winding_pattern(axs[0], zs=zs, coord="x")
    R0 = zs.R0 * 1e3
    axs[0].text(0.99, 0.95, f"Winding pattern (Fig. 2.9): half cross-section\n"
                f"{PITCH * 1e3:.0f} mm axial x {zs.dr * 1e3:.2f} mm radial per turn, "
                f"bore r = {R0:.0f} mm", transform=axs[0].transAxes, color=INK,
                fontsize=9, va="top", ha="right")
    axs[0].annotate("", xy=(0.43, R0 / 2), xytext=(0.33, R0 / 2),
                    arrowprops=dict(arrowstyle="->", color=INK_MUTED, lw=1))
    axs[0].text(0.38, R0 / 2 + 2, "atoms", ha="center", va="bottom", fontsize=8,
                color=INK_MUTED)
    for ax, I, ref, tab, name in ((axs[1], li, THESIS_FIG_2_10, "2.2", "Li"),
                                  (axs[2], cs, THESIS_FIG_2_16, "2.4", "Cs")):
        changed = "" if I == (LI_CURRENTS if name == "Li" else CS_CURRENTS) else ", modified currents"
        plot_field(I, ref, ax=ax, zs=zs, show_sections=show_sections, x=x,
                   title=f"{name} MOT loading (Fig. {'2.10' if name == 'Li' else '2.16'}{changed})",
                   thesis_label=f"Thesis (Table {tab} currents)")
    axs[2].text(1.01, 0.02, "Cs sec. 5 (2D-MOT\ncompensation, 1.1 A)\nnot modelled",
                transform=axs[2].transAxes, fontsize=7, color=INK_MUTED, va="bottom")
    for ax in axs[:2]:
        ax.set_xlabel("")
    axs[0].set_xlim(x[0], x[-1])
    if save:
        fig.savefig(save)
    return fig


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--li", nargs=4, type=float, metavar=("I1", "I2", "I3", "I4"),
                   help="Li currents for sections 1-4 (A); default Table 2.2")
    p.add_argument("--cs", nargs=4, type=float, metavar=("I1", "I2", "I3", "I4"),
                   help="Cs currents for sections 1-4 (A); default Table 2.4")
    p.add_argument("-o", "--output", default="zeeman_slower.pdf", help="output file")
    p.add_argument("--no-sections", action="store_true", help="hide per-section curves")
    p.add_argument("--show", action="store_true", help="open an interactive window")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    zs = ZeemanSlower()
    li_rms, cs_rms = rms_error(zs)
    print(zs)
    print(f"model vs thesis (table currents): Li {li_rms:.1f} G rms, Cs(z<0.22 m) {cs_rms:.2f} G rms")

    li = dict(zip((1, 2, 3, 4), args.li)) if args.li else None
    cs = dict(zip((1, 2, 3, 4), args.cs)) if args.cs else None
    fig = plot_summary(li, cs, zs=zs, show_sections=not args.no_sections, save=args.output)
    print(f"wrote {args.output}")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
