"""
Ground- and excited-state (D1 / D2) level structure of alkali atoms in a
magnetic field.

This is a Python port / cleanup of ``AlkaliBFieldShiftsAndBranching.nb``.  The
physics follows Steck's alkali data documents (e.g.
https://steck.us/alkalidata/cesiumnumbers.1.6.pdf).

Conventions
-----------
* Energies are FREQUENCIES in MHz (i.e. E/h).  Magnetic fields are in Gauss.
* Levels are named by any spelling in :data:`LEVEL_ALIASES` -- "ground"/"g",
  "D1", "D2"/"e" and friends -- so the shorthand matches the row names that
  :mod:`OpticalPumpingDiagram` uses for arrow endpoints.
* The Hamiltonian for a single fine-structure level |J> coupled to nuclear
  spin I is

      H = H_hfs + H_zeeman

      H_hfs = A (I.J)
            + B [3(I.J)^2 + (3/2)(I.J) - I(I+1)J(J+1)]
                / [2 I(2I-1) J(2J-1)]
            + C [10(I.J)^3 + 20(I.J)^2
                 + 2(I.J)(I(I+1) + J(J+1) + 3 - 3I(I+1)J(J+1))
                 - 5 I(I+1) J(J+1)]
                / [I(I-1)(2I-1) J(J-1)(2J-1)]

      H_zeeman = mu_B (g_J J_z + g_I I_z) B_z

  where mu_B here is mu_B/h = 1.399624604 MHz/G, and g_I carries Steck's sign
  convention (g_I = -mu_I / (mu_B I), so it is negative for most isotopes).

* Unlike the Mathematica notebook -- which diagonalizes A(I.J) + H_zeeman and
  then adds the B/C terms as a first-order expectation value so that the
  eigenvectors stay symbolically simple -- this code diagonalizes the *full*
  Hamiltonian numerically.  The difference is tiny but there is no reason to
  approximate here.

Basis and bookkeeping
---------------------
The uncoupled basis is |m_J> (x) |m_I>, ordered as ``kron(J-space, I-space)``
with m ascending in each factor (same ordering as the notebook's ``OpOuter``).

Because H commutes with F_z = I_z + J_z, the Hamiltonian is block diagonal in
m_F = m_I + m_J.  We exploit that in two ways:

1. Speed / accuracy: each m_F block is diagonalized separately.
2. State labelling: within a fixed-m_F block levels never cross as a function
   of B (von Neumann-Wigner), so "n-th lowest state of this m_F block" is a
   well-defined *adiabatic* label at every field.  Each such state is then
   tagged with the F it comes from at B = 0 and with the (m_I, m_J) it goes to
   at B -> infinity.

For a one-off number there is :func:`energy_difference`, and for where an
excited sublevel decays to, :func:`branching_ratio` /
:func:`branching_ratios`::

    >>> energy_difference("Cs133", (3, 3), (4, 4))            # MHz, at B = 0
    9192.63177
    >>> energy_difference("Cs133", (4, 4), ("D2", 5, 5), unit="THz")
    351.7219606142281
    >>> branching_ratio("Cs133", (4, 4), ("D2", 5, 5))   # cycling transition
    1.0

Typical use
-----------
    >>> cs = ATOMS["Cs133"]
    >>> gs = HyperfineStructure(cs, "ground")
    >>> B = np.linspace(0, 1000, 501)
    >>> E = gs.energies(B)          # (len(B), 16) array, MHz, adiabatic order
    >>> gs.labels[0]                # StateLabel(F=3, mF=-3, mI=..., mJ=...)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import factorial, sqrt
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# --------------------------------------------------------------------------
# Physical constants (frequency units)
# --------------------------------------------------------------------------

MU_B = 1.399624604  # Bohr magneton mu_B/h, in MHz/Gauss


# --------------------------------------------------------------------------
# Atomic data
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FineLevel:
    """One fine-structure level (nS_1/2, nP_1/2 or nP_3/2) of an alkali atom.

    Attributes
    ----------
    name      : label, e.g. "6P_3/2"
    J         : total electronic angular momentum
    gJ        : Lande g-factor of the fine-structure level
    A, B, C   : magnetic-dipole, electric-quadrupole and magnetic-octupole
                hyperfine coefficients, in MHz.  B and C are identically zero
                (and meaningless) for J = 1/2.
    centroid  : frequency of the hyperfine centroid of this level above the
                ground-state centroid, in MHz.  Zero for the ground state,
                the D1/D2 line frequency for the P levels.  Only used if you
                want absolute optical frequencies.
    """

    name: str
    J: float
    gJ: float
    A: float
    B: float = 0.0
    C: float = 0.0
    centroid: float = 0.0


@dataclass(frozen=True)
class Alkali:
    """An alkali isotope: nuclear spin, nuclear g-factor and its S/P levels."""

    name: str
    I: float
    gI: float
    ground: FineLevel  # nS_1/2
    P12: FineLevel     # nP_1/2  (D1 excited state)
    P32: FineLevel     # nP_3/2  (D2 excited state)

    def level(self, which: str) -> FineLevel:
        """Look up a level by any of the names in :data:`LEVEL_ALIASES`."""
        canon = canonical_level(which)
        return {"ground": self.ground, "D1": self.P12, "D2": self.P32}[canon]


# Every accepted spelling of a level, mapped to its canonical name.  The bare
# "g"/"e" pair matches the row names OpticalPumpingDiagram uses for arrow
# endpoints, so the same shorthand works on both sides.
LEVEL_ALIASES: Dict[str, str] = {
    "ground": "ground", "gs": "ground", "g": "ground", "lower": "ground",
    "s": "ground", "s1/2": "ground", "s12": "ground",
    "d1": "D1", "p1/2": "D1", "p12": "D1", "es1": "D1",
    "d2": "D2", "p3/2": "D2", "p32": "D2", "es2": "D2",
    # unqualified "excited" means the D2 line unless a call is already working
    # on another one -- see _parse_state
    "e": "D2", "es": "D2", "excited": "D2", "upper": "D2",
}

# The spellings that just say "the excited state" without naming which line.
_GENERIC_EXCITED = frozenset({"e", "es", "excited", "upper"})
_GENERIC_GROUND = frozenset({"g", "gs", "ground", "lower"})


def canonical_level(which: str) -> str:
    """Turn any accepted level name into "ground", "D1" or "D2"."""
    try:
        return LEVEL_ALIASES[str(which).strip().lower().replace(" ", "")]
    except KeyError:
        raise KeyError(f"unknown level {which!r}; use one of "
                       f"{sorted(set(LEVEL_ALIASES))}") from None


# Hyperfine constants: Steck (Cs, Rb, Na), Tiecke (K), Gehm (6Li), Steck (7Li).
# Note the sign convention on gI: gI = -mu_I/(mu_B I), so gI < 0 for most
# isotopes.  (The Mathematica notebook has 6Li's gI written positive; the
# value below is the standard negative one.)
ATOMS: Dict[str, Alkali] = {
    "Li6": Alkali(
        name="6Li", I=1.0, gI=-0.0004476540,
        ground=FineLevel("2S_1/2", 0.5, 2.0023010, A=152.1368407),
        P12=FineLevel("2P_1/2", 0.5, 0.6668, A=17.375, centroid=446.789634e6),
        P32=FineLevel("2P_3/2", 1.5, 1.335, A=-1.155, B=-0.10,
                      centroid=446.799677e6),
    ),
    "Li7": Alkali(
        name="7Li", I=1.5, gI=-0.0011822130,
        ground=FineLevel("2S_1/2", 0.5, 2.0023010, A=401.7520433),
        P12=FineLevel("2P_1/2", 0.5, 0.6668, A=45.914, centroid=446.800130e6),
        P32=FineLevel("2P_3/2", 1.5, 1.335, A=-3.055, B=-0.221,
                      centroid=446.810184e6),
    ),
    "Na23": Alkali(
        name="23Na", I=1.5, gI=-0.00080461080,
        ground=FineLevel("3S_1/2", 0.5, 2.00229600, A=885.81306440),
        P12=FineLevel("3P_1/2", 0.5, 0.66581, A=94.44, centroid=508.3331958e6),
        P32=FineLevel("3P_3/2", 1.5, 1.33420, A=18.534, B=2.724,
                      centroid=508.8487162e6),
    ),
    "K39": Alkali(
        name="39K", I=1.5, gI=-0.00014193489,
        ground=FineLevel("4S_1/2", 0.5, 2.00229421, A=230.8598601),
        P12=FineLevel("4P_1/2", 0.5, 2.0 / 3.0, A=28.85,
                      centroid=389.286058716e6),
        P32=FineLevel("4P_3/2", 1.5, 4.0 / 3.0, A=6.093, B=2.786,
                      centroid=391.01617003e6),
    ),
    "K40": Alkali(
        name="40K", I=4.0, gI=0.000176490,
        ground=FineLevel("4S_1/2", 0.5, 2.00229421, A=-285.7308),
        P12=FineLevel("4P_1/2", 0.5, 2.0 / 3.0, A=-34.523,
                      centroid=389.286184353e6),
        P32=FineLevel("4P_3/2", 1.5, 4.0 / 3.0, A=-7.585, B=-3.445,
                      centroid=391.016296050e6),
    ),
    "K41": Alkali(
        name="41K", I=1.5, gI=-0.00007790600,
        ground=FineLevel("4S_1/2", 0.5, 2.00229421, A=127.0069352),
        P12=FineLevel("4P_1/2", 0.5, 2.0 / 3.0, A=15.245,
                      centroid=389.286294205e6),
        P32=FineLevel("4P_3/2", 1.5, 4.0 / 3.0, A=3.363, B=3.351,
                      centroid=391.016406210e6),
    ),
    "Rb85": Alkali(
        name="85Rb", I=2.5, gI=-0.00029364000,
        ground=FineLevel("5S_1/2", 0.5, 2.00233113, A=1011.9108130),
        P12=FineLevel("5P_1/2", 0.5, 0.666, A=120.527, centroid=377.107385690e6),
        P32=FineLevel("5P_3/2", 1.5, 1.3362, A=25.0020, B=25.790,
                      centroid=384.230406373e6),
    ),
    "Rb87": Alkali(
        name="87Rb", I=1.5, gI=-0.0009951414,
        ground=FineLevel("5S_1/2", 0.5, 2.00233113, A=3417.34130545215),
        P12=FineLevel("5P_1/2", 0.5, 0.666, A=407.24, centroid=377.107463380e6),
        P32=FineLevel("5P_3/2", 1.5, 1.3362, A=84.7185, B=12.4965,
                      centroid=384.230484468e6),
    ),
    "Cs133": Alkali(
        name="133Cs", I=3.5, gI=-0.00039885395,
        ground=FineLevel("6S_1/2", 0.5, 2.00254032, A=2298.1579425),
        P12=FineLevel("6P_1/2", 0.5, 0.665900, A=291.9201,
                      centroid=335.116048807e6),
        P32=FineLevel("6P_3/2", 1.5, 1.3340, A=50.28827, B=-0.4934,
                      C=0.560e-3, centroid=351.725718500e6),
    ),
}


# --------------------------------------------------------------------------
# Angular momentum machinery
# --------------------------------------------------------------------------

def angular_momentum_ops(j: float):
    """Return (jx, jy, jz) for spin ``j`` in the |m> basis, m ascending.

    Matrices are complex, shape (2j+1, 2j+1).  The raising operator lives on
    the first subdiagonal because <m+1|J+|m> != 0 with m ascending.
    """
    dim = int(round(2 * j + 1))
    m = -j + np.arange(dim)                      # [-j, -j+1, ..., +j]

    jz = np.diag(m).astype(complex)
    # <m+1| J+ |m> = sqrt(j(j+1) - m(m+1)) for m = -j ... j-1
    raise_elems = np.sqrt(j * (j + 1) - m[:-1] * (m[:-1] + 1))
    jp = np.diag(raise_elems, -1).astype(complex)
    jm = jp.conj().T

    jx = 0.5 * (jp + jm)
    jy = (jp - jm) / (2j)
    return jx, jy, jz


def _embed(op_J: np.ndarray, op_I: np.ndarray) -> np.ndarray:
    """Embed a pair of single-space operators into the kron(J, I) product."""
    return np.kron(op_J, op_I)


# --------------------------------------------------------------------------
# State labelling
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class StateLabel:
    """Adiabatic identity of one Zeeman sublevel.

    mF is exact at all fields.  F is the zero-field label (good only at low
    field) and (mI, mJ) the Paschen-Back label (good only at high field);
    together they name the state uniquely and unambiguously at *any* field,
    because states of the same mF never cross.

    ``block_rank`` is the state's energy rank within its mF block, which is
    what actually makes the ordering adiabatic.
    """

    F: float
    mF: float
    mI: float
    mJ: float
    block_rank: int

    def __str__(self) -> str:
        return f"|F={_fmt(self.F)}, mF={_fmt(self.mF)}>"

    @property
    def high_field_str(self) -> str:
        return f"|mI={_fmt(self.mI)}, mJ={_fmt(self.mJ)}>"


def _fmt(x: float) -> str:
    """Pretty-print a (half-)integer quantum number."""
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):d}"
    return f"{int(round(2 * x)):d}/2"


def _round_half(x: float) -> float:
    """Snap a float to the nearest half-integer."""
    return round(2 * x) / 2.0


# --------------------------------------------------------------------------
# The main object
# --------------------------------------------------------------------------

class HyperfineStructure:
    """Hyperfine + Zeeman structure of one fine-structure level.

    Parameters
    ----------
    atom : Alkali or str
        Either an :class:`Alkali` or a key into :data:`ATOMS` ("Cs133", ...).
    which : str
        Which level: "ground", "D1" or "D2" (see :meth:`Alkali.level`).
    include_centroid : bool
        If True, energies are measured from the ground-state centroid (so D1
        and D2 come out at ~hundreds of THz).  If False (default), energies
        are measured from this level's own hyperfine centroid, which is what
        you almost always want for plots.
    """

    def __init__(self, atom, which: str = "ground",
                 include_centroid: bool = False):
        if isinstance(atom, str):
            atom = ATOMS[atom]
        self.atom: Alkali = atom
        self.level: FineLevel = atom.level(which)
        self.which = which
        self.include_centroid = include_centroid

        I, J = atom.I, self.level.J
        self.I, self.J = I, J
        dim_I = int(round(2 * I + 1))
        dim_J = int(round(2 * J + 1))
        self.dim = dim_I * dim_J

        # --- uncoupled-basis operators, ordered as kron(J-space, I-space) ---
        Ix0, Iy0, Iz0 = angular_momentum_ops(I)
        Jx0, Jy0, Jz0 = angular_momentum_ops(J)
        eyeI = np.eye(dim_I)
        eyeJ = np.eye(dim_J)

        self.Ix = _embed(eyeJ, Ix0)
        self.Iy = _embed(eyeJ, Iy0)
        self.Iz = _embed(eyeJ, Iz0)
        self.Jx = _embed(Jx0, eyeI)
        self.Jy = _embed(Jy0, eyeI)
        self.Jz = _embed(Jz0, eyeI)

        # Basis quantum numbers, in the same index order as the matrices.
        self.mI_basis = np.real(np.diag(self.Iz))
        self.mJ_basis = np.real(np.diag(self.Jz))
        self.mF_basis = self.mI_basis + self.mJ_basis

        # --- field-independent and field-linear pieces of H ---
        self._H_hfs = self._build_hfs()
        # H_zeeman = B * _H_zeeman_per_G
        self._H_zeeman_per_G = MU_B * (self.level.gJ * self.Jz
                                       + atom.gI * self.Iz)

        # --- mF blocks: list of (mF value, index array into the full basis) ---
        mF_values = np.unique(np.round(self.mF_basis, 9))
        self._blocks = [(mF, np.flatnonzero(np.isclose(self.mF_basis, mF)))
                        for mF in mF_values]

        # --- fixed adiabatic state ordering + labels ---
        self.labels: List[StateLabel] = self._build_labels()
        # (F, mF) -> index, so state_index() is a dict hit rather than a scan
        self._index_by_qn = {self._qn_key(lab.F, lab.mF): i
                             for i, lab in enumerate(self.labels)}

    # ---------------------------------------------------------------- H(B)

    def _build_hfs(self) -> np.ndarray:
        """Hyperfine Hamiltonian (dipole + quadrupole + octupole), MHz."""
        I, J = self.I, self.J
        lev = self.level

        IdotJ = self.Ix @ self.Jx + self.Iy @ self.Jy + self.Iz @ self.Jz
        H = lev.A * IdotJ

        # Quadrupole term: requires I >= 1 and J >= 1 to be non-vanishing.
        if lev.B and I >= 1 and J >= 1:
            num = (3 * (IdotJ @ IdotJ) + 1.5 * IdotJ
                   - I * (I + 1) * J * (J + 1) * np.eye(self.dim))
            den = 2 * I * (2 * I - 1) * J * (2 * J - 1)
            H = H + lev.B * num / den

        # Octupole term: requires I >= 3/2 and J >= 3/2.
        if lev.C and I >= 1.5 and J >= 1.5:
            IJ2 = IdotJ @ IdotJ
            IJ3 = IJ2 @ IdotJ
            num = (10 * IJ3 + 20 * IJ2
                   + 2 * IdotJ * (I * (I + 1) + J * (J + 1) + 3
                                  - 3 * I * (I + 1) * J * (J + 1))
                   - 5 * I * (I + 1) * J * (J + 1) * np.eye(self.dim))
            den = (I * (I - 1) * (2 * I - 1) * J * (J - 1) * (2 * J - 1))
            H = H + lev.C * num / den

        return H

    def hamiltonian(self, B: float) -> np.ndarray:
        """Full Hamiltonian in the uncoupled basis at field ``B`` (Gauss)."""
        return self._H_hfs + B * self._H_zeeman_per_G

    # ------------------------------------------------------------ labelling

    def _eig_blocks(self, B: float):
        """Diagonalize each mF block at field B.

        Returns a list of (mF, indices, eigenvalues ascending, eigenvectors)
        where eigenvectors are columns in the *sub*space spanned by indices.
        """
        H = self.hamiltonian(B)
        out = []
        for mF, idx in self._blocks:
            sub = H[np.ix_(idx, idx)]
            w, v = np.linalg.eigh(sub)   # eigh -> ascending eigenvalues
            out.append((mF, idx, w, v))
        return out

    def _build_labels(self):
        """Fix a global adiabatic state order and attach quantum numbers.

        Order is (mF ascending, then energy rank within the mF block).  F comes
        from <F^2> at B = 0; (mI, mJ) from <Jz> in the Paschen-Back limit.
        """
        B_HIGH = 1e8  # Gauss: deep Paschen-Back for any alkali

        IdotJ = self.Ix @ self.Jx + self.Iy @ self.Jy + self.Iz @ self.Jz
        F2 = (self.I * (self.I + 1) + self.J * (self.J + 1)) * np.eye(self.dim) \
            + 2 * IdotJ

        zero_blocks = self._eig_blocks(0.0)
        high_blocks = self._eig_blocks(B_HIGH)

        labels: List[StateLabel] = []
        for (mF, idx, _w0, v0), (_mF, _idx, _wh, vh) in zip(zero_blocks,
                                                            high_blocks):
            F2_sub = F2[np.ix_(idx, idx)]
            Jz_sub = self.Jz[np.ix_(idx, idx)]
            for rank in range(len(idx)):
                # zero-field F from the eigenvalue of F^2 = F(F+1)
                f2 = float(np.real(v0[:, rank].conj() @ F2_sub @ v0[:, rank]))
                F = _round_half(0.5 * (-1 + np.sqrt(max(1 + 4 * f2, 0.0))))
                # high-field mJ from <Jz>; mI follows since mF is exact
                mJ = _round_half(
                    float(np.real(vh[:, rank].conj() @ Jz_sub @ vh[:, rank])))
                labels.append(StateLabel(F=F, mF=float(mF), mI=mF - mJ,
                                         mJ=mJ, block_rank=rank))
        return labels

    # --------------------------------------------------------------- output

    def eigensystem(self, B: float):
        """Energies and eigenvectors at a single field.

        Returns
        -------
        energies : (dim,) float array, MHz, in the fixed adiabatic order that
            matches :attr:`labels`.
        vectors : (dim, dim) complex array whose *columns* are the eigenvectors
            expressed in the full uncoupled |m_J, m_I> basis.
        """
        energies = np.empty(self.dim)
        vectors = np.zeros((self.dim, self.dim), dtype=complex)
        k = 0
        for mF, idx, w, v in self._eig_blocks(B):
            for rank in range(len(idx)):
                energies[k] = w[rank]
                vectors[idx, k] = v[:, rank]
                k += 1
        if self.include_centroid:
            energies = energies + self.level.centroid
        return energies, vectors

    def energies(self, B) -> np.ndarray:
        """Level energies in MHz.

        ``B`` may be a scalar or an array of fields in Gauss.  The result has
        shape ``(dim,)`` or ``(len(B), dim)``; column j always corresponds to
        ``self.labels[j]``, smoothly in B.
        """
        B = np.asarray(B, dtype=float)
        if B.ndim == 0:
            return self.eigensystem(float(B))[0]
        return np.array([self.eigensystem(float(b))[0] for b in B.ravel()]
                        ).reshape(*B.shape, self.dim)

    @staticmethod
    def _qn_key(F: float, mF: float):
        """Hashable key for a (F, mF) pair.

        F and mF are (half-)integers, so doubling and rounding gives an exact
        integer key -- no float comparisons, and no tolerance to tune.
        """
        return (int(round(2 * F)), int(round(2 * mF)))

    def state_index(self, F: float, mF: float) -> int:
        """Index of the state that is |F, mF> at zero field."""
        try:
            return self._index_by_qn[self._qn_key(F, mF)]
        except KeyError:
            raise KeyError(
                f"no state with F={F}, mF={mF} in {self.level.name}") from None

    def zero_field_F_values(self) -> np.ndarray:
        """Sorted unique F values of this level."""
        return np.unique([lab.F for lab in self.labels])

    def splitting(self, lower: Tuple[float, float],
                  upper: Tuple[float, float], B=0.0) -> float:
        """E(upper) - E(lower) in MHz, for two sublevels of *this* level.

        Both are named by their zero-field ``(F, mF)``.  For splittings that
        cross between levels, use :func:`energy_difference` instead.
        """
        i_lo = self.state_index(*lower)
        i_up = self.state_index(*upper)
        E = np.asarray(self.energies(B))
        return E[..., i_up] - E[..., i_lo]

    def __repr__(self) -> str:
        return (f"<HyperfineStructure {self.atom.name} {self.level.name}: "
                f"{self.dim} states>")


def transition_frequencies(lower: "HyperfineStructure",
                           upper: "HyperfineStructure",
                           B) -> np.ndarray:
    """All optical transition frequencies (MHz) between two levels.

    Result has shape ``(n_lower, n_upper)`` for a scalar field, or
    ``(len(B), n_lower, n_upper)`` for an array of fields; entry [i, j] is the
    frequency of |lower state i> -> |upper state j>.  The fine-structure
    centroid splitting is included whether or not the structures were built
    with ``include_centroid``.  This gives frequencies only -- it says nothing
    about which transitions are dipole allowed.
    """
    scalar = np.ndim(B) == 0
    El = np.atleast_2d(lower.energies(B))
    Eu = np.atleast_2d(upper.energies(B))
    offset = 0.0
    if not (lower.include_centroid and upper.include_centroid):
        offset = upper.level.centroid - lower.level.centroid
    out = Eu[:, None, :] - El[:, :, None] + offset
    return out[0] if scalar else out


# --------------------------------------------------------------------------
# Debug / demo plot
# --------------------------------------------------------------------------

# A small high-contrast palette for the F manifolds -- viridis puts two pale
# yellows next to each other, which is unreadable for dense Zeeman fans.
_F_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd",
             "#ff7f0e", "#17becf", "#8c564b", "#7f7f7f"]


# --------------------------------------------------------------------------
# Dipole matrix elements and branching ratios
# --------------------------------------------------------------------------

def _fact(x: float) -> int:
    """factorial of a value that ought to be a non-negative integer."""
    return factorial(int(round(x)))


def wigner_3j(j1: float, m1: float, j2: float, m2: float,
              j3: float, m3: float) -> float:
    """The Wigner 3-j symbol (j1 j2 j3 / m1 m2 m3), by the Racah formula.

    Written out here rather than pulled from sympy so the module keeps to
    numpy.  Returns 0.0 whenever a selection rule is violated.
    """
    if abs(m1 + m2 + m3) > 1e-9:
        return 0.0
    if j3 < abs(j1 - j2) - 1e-9 or j3 > j1 + j2 + 1e-9:
        return 0.0
    if abs(m1) > j1 + 1e-9 or abs(m2) > j2 + 1e-9 or abs(m3) > j3 + 1e-9:
        return 0.0
    for v in (j1 + j2 + j3, j1 + m1, j2 + m2, j3 + m3,
              j1 - m1, j2 - m2, j3 - m3):
        if abs(v - round(v)) > 1e-9:      # half-integers that do not pair up
            return 0.0

    delta = sqrt(_fact(j1 + j2 - j3) * _fact(j1 - j2 + j3) *
                 _fact(-j1 + j2 + j3) / _fact(j1 + j2 + j3 + 1))
    weights = sqrt(_fact(j1 + m1) * _fact(j1 - m1) *
                   _fact(j2 + m2) * _fact(j2 - m2) *
                   _fact(j3 + m3) * _fact(j3 - m3))
    k_min = max(0, int(round(j2 - j3 - m1)), int(round(j1 - j3 + m2)))
    k_max = min(int(round(j1 + j2 - j3)), int(round(j1 - m1)),
                int(round(j2 + m2)))
    total = 0.0
    for k in range(k_min, k_max + 1):
        total += (-1) ** k / (
            _fact(k) * _fact(j1 + j2 - j3 - k) * _fact(j1 - m1 - k) *
            _fact(j2 + m2 - k) * _fact(j3 - j2 + m1 + k) *
            _fact(j3 - j1 - m2 + k))
    return (-1) ** int(round(j1 - j2 - m3)) * delta * weights * total


@lru_cache(maxsize=None)
def _dipole_matrices(atom, lower_level: str = "ground",
                     upper_level: str = "D2"):
    """Dipole operator between two levels, in their uncoupled bases.

    Returns a tuple of three (dim_upper, dim_lower) arrays, for photon
    polarisations q = -1, 0, +1 in that order, holding

        <upper basis state| d_q |lower basis state>

    in units of the reduced element <J||d||J'>, which is a constant for a
    given pair of levels and so cancels out of any branching ratio.

    The dipole operator acts on the electron alone, so in the uncoupled
    |m_J> (x) |m_I> basis it is diagonal in m_I and the electronic part is
    just Wigner-Eckart in J.  That is the same physics as the notebook's
    |F, m_F> expression -- 3-j times 6-j -- only without needing the change
    of basis, since the eigenvectors are already uncoupled.
    """
    lo = get_structure(atom, lower_level)
    up = get_structure(atom, upper_level)
    Jg, Je = lo.J, up.J
    mats = []
    for q in (-1.0, 0.0, 1.0):
        D = np.zeros((up.dim, lo.dim))
        for b in range(up.dim):
            mJe, mIe = up.mJ_basis[b], up.mI_basis[b]
            for a in range(lo.dim):
                if abs(lo.mI_basis[a] - mIe) > 1e-9:
                    continue          # the nucleus is a spectator
                mJg = lo.mJ_basis[a]
                D[b, a] = ((-1) ** int(round(Je - mJe)) *
                           wigner_3j(Je, -mJe, 1, q, Jg, mJg))
        mats.append(D)
    return tuple(mats)


def _decay_strengths(atom, upper: StateSpec, B, lower_level: str,
                     upper_level: str) -> Tuple[HyperfineStructure, np.ndarray]:
    """(lower structure, (dim_lower, 3) array of |<g|d_q|e>|^2), unnormalised."""
    up_level, F_e, mF_e = _parse_state(upper, upper_level, upper_level)
    lo = get_structure(atom, lower_level)
    up = get_structure(atom, up_level)
    if lo.level.name == up.level.name:
        raise ValueError(
            f"branching ratios need two different levels; both states are in "
            f"{lo.level.name}")

    _, Vg = lo.eigensystem(B)
    _, Ve = up.eigensystem(B)
    ve = Ve[:, up.state_index(F_e, mF_e)]

    strengths = np.empty((lo.dim, 3))
    for k, D in enumerate(_dipole_matrices(atom, lower_level, up_level)):
        # <e|d_q|g> for every ground eigenstate g at once
        amps = (np.conj(ve) @ D) @ Vg
        strengths[:, k] = np.abs(amps) ** 2
    return lo, strengths


_Q_INDEX = {-1: 0, 0: 1, 1: 2}


def branching_ratios(atom, upper: StateSpec, B: float = 0.0, *,
                     q: Optional[int] = None, lower_level: str = "ground",
                     upper_level: str = "D2",
                     min_ratio: float = 0.0) -> Dict[Tuple[float, float], float]:
    """Where an excited sublevel decays to, as a dict keyed by (F, mF).

    Parameters
    ----------
    atom : str or Alkali
        "Cs133", "Rb87", ... or an :class:`Alkali`.
    upper : (F, mF) or (level, F, mF)
        The excited sublevel that is decaying, named by its zero-field
        quantum numbers.  A bare pair is read in ``upper_level``.
    B : float
        Magnetic field in Gauss.  The eigenstates -- and so the branching --
        change with field, which is the whole point of computing this rather
        than reading a zero-field table.
    q : {-1, 0, +1}, optional
        Keep only one photon polarisation: +1 for sigma+, 0 for pi, -1 for
        sigma-, with q = mF(upper) - mF(lower).  The ratios are still
        normalised against decays of *every* polarisation, so they answer
        "what fraction of all decays go to this state by this polarisation".
        The default sums over all three.
    lower_level, upper_level : str
        Which levels bare (F, mF) pairs refer to, "ground" and "D2" by
        default.  An unqualified ``"e"`` in a state spec follows
        ``upper_level``, so it means D1 in a D1 calculation.
    min_ratio : float
        Drop entries below this, to keep the dict readable.

    Returns
    -------
    dict
        ``{(F, mF): ratio}`` over the lower level's sublevels, summing to 1
        (less whatever ``min_ratio`` and a polarisation cut remove).

    Examples
    --------
    >>> branching_ratios("Cs133", (5, 5))          # the cycling transition
    {(4.0, 4.0): 1.0}
    >>> sum(branching_ratios("Cs133", (4, 3), B=100).values())
    1.0
    """
    if q is not None and q not in _Q_INDEX:
        raise ValueError(f"q must be -1, 0 or +1, got {q!r}")
    lo, strengths = _decay_strengths(atom, upper, B, lower_level, upper_level)
    total = strengths.sum()
    if total <= 0:
        raise ValueError("this state has no allowed electric dipole decays")
    wanted = strengths.sum(axis=1) if q is None else strengths[:, _Q_INDEX[q]]
    ratios = wanted / total
    return {(lab.F, lab.mF): float(r)
            for lab, r in zip(lo.labels, ratios) if r > min_ratio}


def branching_ratio(atom, lower: StateSpec, upper: StateSpec,
                    B: float = 0.0, *, q: Optional[int] = None,
                    lower_level: str = "ground",
                    upper_level: str = "D2") -> float:
    """Fraction of spontaneous decays from ``upper`` that land on ``lower``.

    Takes its arguments the same way as :func:`energy_difference`, so the same
    pair of sublevels describes the same transition to both::

        >>> energy_difference("Cs133", (4, 4), ("D2", 5, 5), unit="THz")
        351.7219606142281
        >>> branching_ratio("Cs133", (4, 4), ("D2", 5, 5))
        1.0

    ``q`` restricts to one photon polarisation, as in :func:`branching_ratios`.
    """
    lo_level, F_g, mF_g = _parse_state(lower, lower_level, upper_level)
    lo, strengths = _decay_strengths(atom, upper, B, lo_level, upper_level)
    total = strengths.sum()
    if total <= 0:
        raise ValueError("this state has no allowed electric dipole decays")
    row = strengths[lo.state_index(F_g, mF_g)]
    return float((row.sum() if q is None else row[_Q_INDEX[q]]) / total)


# --------------------------------------------------------------------------
# Quick lookups
# --------------------------------------------------------------------------

# Frequency units, as the factor to multiply an energy in MHz by.
_UNITS = {"Hz": 1e6, "kHz": 1e3, "MHz": 1.0, "GHz": 1e-3, "THz": 1e-6}

# A sublevel is named either (F, mF) -- in some level understood from context
# -- or (level, F, mF) with the level spelled out, e.g. ("D2", 5, 5).
StateSpec = Union[Tuple[float, float], Tuple[str, float, float]]


@lru_cache(maxsize=None)
def _cached_structure(atom, canon: str) -> HyperfineStructure:
    return HyperfineStructure(atom, canon)


def get_structure(atom, which: str = "ground") -> HyperfineStructure:
    """A cached :class:`HyperfineStructure`, keyed by (atom, level).

    Building one diagonalizes the Hamiltonian a few times, so this keeps
    repeated lookups cheap.  The level name is canonicalised first, so "g",
    "ground" and "S1/2" all get the same object back.  The instances are
    read-only in practice; do not mutate what comes back.
    """
    return _cached_structure(atom, canonical_level(which))


def _parse_state(spec: StateSpec, default_level: str,
                 excited_level: str = "D2"):
    """Split a sublevel specifier into (canonical level, F, mF).

    A bare ``(F, mF)`` pair uses ``default_level``.  A named level is taken
    as written, except that the unqualified "e"/"excited"/"upper" spellings
    resolve to ``excited_level`` -- whichever line the call is already working
    on -- so ``("e", 5, 5)`` means D1 in a D1 calculation.
    """
    if isinstance(spec, (tuple, list)):
        if len(spec) == 3:
            key = str(spec[0]).strip().lower().replace(" ", "")
            level = (excited_level if key in _GENERIC_EXCITED
                     else canonical_level(spec[0]))
            return canonical_level(level), float(spec[1]), float(spec[2])
        if len(spec) == 2:
            return canonical_level(default_level), float(spec[0]), float(spec[1])
    raise ValueError(
        f"cannot read {spec!r} as a sublevel; use (F, mF) or (level, F, mF), "
        f"e.g. (4, 4) or ('D2', 5, 5)")


def energy_difference(atom, lower: StateSpec, upper: StateSpec,
                      B: float = 0.0, *, unit: str = "MHz",
                      level: str = "ground",
                      include_optical: bool = True):
    """Frequency of the ``lower`` -> ``upper`` transition at field ``B``.

    The one-liner for "what is the splitting between these two sublevels?".

    Parameters
    ----------
    atom : str or Alkali
        "Cs133", "Rb87", ... (a key into :data:`ATOMS`) or an :class:`Alkali`.
    lower, upper : (F, mF) or (level, F, mF)
        The two sublevels, named by their *zero-field* F and mF -- which stay
        valid labels at any field, since states of the same mF never cross.
        A bare ``(F, mF)`` pair is looked up in ``level``; spell the level out
        as ``("D2", 5, 5)`` to cross between levels.  Level names come from
        :data:`LEVEL_ALIASES`, which includes the bare ``"g"`` and ``"e"``
        that :mod:`OpticalPumpingDiagram` uses for arrow endpoints, so
        ``("g", 4, 4)`` and ``("e", 5, 5)`` work here too.
    B : float or array
        Magnetic field in Gauss.  An array gives an array back.
    unit : {"Hz", "kHz", "MHz", "GHz", "THz"}
        Unit of the result.  Energies are frequencies, i.e. E/h.
    level : str
        Which level a bare ``(F, mF)`` pair refers to.  Defaults to the ground
        state, so same-level splittings need no level names at all.  An
        unqualified ``"e"`` in a state spec resolves to this level when it
        names an excited one, and to D2 otherwise.
    include_optical : bool
        When the two sublevels are in different fine-structure levels, include
        the optical line frequency (~hundreds of THz).  Set False to get just
        the hyperfine/Zeeman part, measured from each level's own centroid.

    Returns
    -------
    float or ndarray
        E(upper) - E(lower), in ``unit``.  Positive when ``upper`` really is
        the higher-lying state, so swapping the two flips the sign.

    Examples
    --------
    >>> energy_difference("Cs133", (3, 3), (4, 4))          # clock splitting
    9192.631770...
    >>> energy_difference("Cs133", (3, 3), (4, 4), B=892, unit="GHz")
    11.4416...
    >>> energy_difference("Cs133", (4, 4), ("D2", 5, 5), unit="THz")
    351.7219606...
    """
    if unit not in _UNITS:
        raise ValueError(f"unknown unit {unit!r}; use one of "
                         f"{', '.join(_UNITS)}")
    # "e" means whichever excited line this call is already about
    excited = level if canonical_level(level) != "ground" else "D2"
    lo_level, lo_F, lo_mF = _parse_state(lower, level, excited)
    up_level, up_F, up_mF = _parse_state(upper, level, excited)

    lo = get_structure(atom, lo_level)
    up = get_structure(atom, up_level)

    E = np.asarray(lo.energies(B))
    E_lo = E[..., lo.state_index(lo_F, lo_mF)]
    # same level -> one diagonalization does for both ends
    E_up = (E if up is lo else np.asarray(up.energies(B)))[
        ..., up.state_index(up_F, up_mF)]
    diff = E_up - E_lo
    if include_optical:
        diff = diff + (up.level.centroid - lo.level.centroid)
    result = diff * _UNITS[unit]
    return float(result) if np.ndim(result) == 0 else result


def plot_structure(ax, struct: HyperfineStructure, B, scale: float = 1.0,
                   colors: Sequence[str] = None, annotate_mJ: bool = True):
    """Draw a Breit-Rabi style diagram of ``struct`` on ``ax``.

    Curves are coloured by the zero-field F manifold they belong to.  ``scale``
    multiplies the energies (use 1e-3 to plot GHz instead of MHz).  If
    ``annotate_mJ`` the Paschen-Back manifolds are labelled in the right-hand
    margin, which is the quickest way to read a high-field diagram.
    """
    B = np.asarray(B, dtype=float)
    E = struct.energies(B) * scale

    F_values = struct.zero_field_F_values()
    palette = list(colors) if colors is not None else _F_COLORS
    color_of = {F: palette[i % len(palette)] for i, F in enumerate(F_values)}

    seen = set()
    for j, lab in enumerate(struct.labels):
        legend = None                      # one legend entry per F manifold
        if lab.F not in seen:
            seen.add(lab.F)
            legend = f"F = {_fmt(lab.F)}"
        ax.plot(B, E[:, j], color=color_of[lab.F], lw=1.1, label=legend)

    if annotate_mJ:
        # Group the states by their high-field mJ and label each fan once, in
        # the margin just outside the plot so nothing overlaps the curves.
        # Only do this once the fans have actually separated at the right-hand
        # edge -- below the Paschen-Back field the mJ label is meaningless and
        # the annotations would just be clutter.
        groups = []
        for mJ in sorted({lab.mJ for lab in struct.labels}, reverse=True):
            rows = [j for j, lab in enumerate(struct.labels) if lab.mJ == mJ]
            groups.append((mJ, E[-1, rows].min(), E[-1, rows].max(),
                           float(np.mean(E[-1, rows]))))
        separated = all(groups[i][1] > groups[i + 1][2]
                        for i in range(len(groups) - 1))
        if separated:
            for mJ, _lo, _hi, y in groups:
                ax.annotate(f"$m_J = {_fmt(mJ)}$", xy=(B[-1], y),
                            xytext=(4, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=8, color="0.35",
                            annotation_clip=False)

    ax.set_xlim(B.min(), B.max())
    ax.grid(alpha=0.25, lw=0.5)
    return ax


def _demo():
    """Cs-133 ground state and D2 excited state from 0 to 1000 G."""
    import matplotlib.pyplot as plt

    cs = ATOMS["Cs133"]
    B = np.linspace(0, 1000, 601)

    gs = HyperfineStructure(cs, "ground")
    es = HyperfineStructure(cs, "D2")
    print(gs, "|", es)

    fig, (ax_es, ax_gs) = plt.subplots(
        2, 1, figsize=(8, 8), sharex=True,
        gridspec_kw=dict(height_ratios=[1, 1], hspace=0.15,
                         right=0.86, left=0.11, top=0.92))

    # --- excited state 6P_3/2 (plotted in MHz; the splittings are small) ---
    plot_structure(ax_es, es, B, scale=1.0)
    ax_es.set_ylabel("Energy / h  (MHz)")
    ax_es.set_title(f"{cs.name}  {es.level.name}  (D2 excited state)",
                    fontsize=10)
    ax_es.legend(fontsize=7, ncol=2, loc="upper left", framealpha=0.9)

    # --- ground state 6S_1/2 (plotted in GHz) ---
    plot_structure(ax_gs, gs, B, scale=1e-3)
    ax_gs.set_ylabel("Energy / h  (GHz)")
    ax_gs.set_xlabel("Magnetic field (G)")
    ax_gs.set_title(f"{cs.name}  {gs.level.name}  (ground state)", fontsize=10)
    ax_gs.legend(fontsize=8, loc="upper left", framealpha=0.9)

    fig.suptitle("Cesium-133 Zeeman structure, 0-1000 G", fontsize=12)

    # A couple of numbers worth sanity-checking against the notebook / Steck:
    #   zero-field ground hyperfine splitting = 9.192631770 GHz (exact, SI)
    E0 = gs.energies(0.0)
    split = E0.max() - E0.min()
    print(f"Ground-state hyperfine splitting at B=0: {split/1e3:.9f} GHz "
          f"(expected 9.192631770 GHz)")

    #   the same numbers via the one-line lookup
    print(f"|3,3> -> |4,4> at   0 G: "
          f"{energy_difference(cs, (3, 3), (4, 4), unit='GHz'):.9f} GHz")
    print(f"|3,3> -> |4,4> at 892 G: "
          f"{energy_difference(cs, (3, 3), (4, 4), B=892, unit='GHz'):.6f} GHz")
    print(f"|4,4> -> D2 |5,5> at 0 G: "
          f"{energy_difference(cs, (4, 4), ('D2', 5, 5), unit='THz'):.7f} THz "
          f"(expected 351.7219606)")

    plt.show()
    return fig


if __name__ == "__main__":
    _demo()
