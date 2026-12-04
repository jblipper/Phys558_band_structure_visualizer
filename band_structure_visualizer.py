#!/usr/bin/env python3
"""Interactive electron-band and phonon explorer for triangular chains and kagome lattices.

Dependencies: numpy, matplotlib, and Tkinter (standard-library GUI).

Usage:
    python lattice_explorer.py
    python lattice_explorer.py --self-test
    python lattice_explorer.py --preview [path.png]
    python lattice_explorer.py --preview-phonon [path.png]

Line plots use numerical eigenpairs tracked automatically by eigenvector overlap.
The analytic Hermitian cubic is retained for verification and energy-ranked 3D surfaces.
The phonon model follows a scalar (single-polarization) mass-and-spring chain.
"""
from __future__ import annotations

import argparse
import csv
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

if "--preview" in sys.argv or "--preview-phonon" in sys.argv or "--preview-kagome" in sys.argv or "--self-test" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

from matplotlib.figure import Figure
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D

AMU_KG = 1.66053906660e-27
OMEGA_UNIT = 1e12  # display 10^12 rad/s by default

# Units: on-site energies and hopping amplitudes = eV; nearest-neighbor a = nm.
# The 1D translation length is 2a, as in the report.
CHAIN_BASIS = np.array([[0.,0.],[.5,np.sqrt(3)/2],[1.,0.]])
CHAIN_BASE = [(0,1,0,"t12"),(1,2,0,"t23"),(0,2,0,"t13"),(2,0,1,"t13")]
CHAIN_EXTRA = {1:(1,0,1,"t12p"),2:(1,1,1,"t22"),3:(1,2,1,"t23p"),4:(1,1,2,"t22p")}


def inverse_square_defaults(bonds, basis, translation):
    """Return (a/d)^2 for each actual bond, with distances in units of a."""
    result = {}
    for i,j,shift,key in bonds:
        r = basis[j] - basis[i] + translation(shift)
        d2 = float(np.dot(r,r))
        if abs(d2 - round(d2)) < 1e-12:
            d2 = float(round(d2))
        value = 1. / d2
        if key in result and not np.isclose(result[key], value):
            raise ValueError(f"Unequal bond lengths for shared hopping {key}")
        result[key] = value
    return result


CHAIN_HOPPING_DEFAULTS = inverse_square_defaults(
    CHAIN_BASE + list(CHAIN_EXTRA.values()), CHAIN_BASIS,
    lambda d: np.array([2.*d, 0.]))
DEFAULTS = dict(V1=0., V2=0., V3=0., a=.5, **CHAIN_HOPPING_DEFAULTS)

# In phonon mode masses use atomic mass units, springs use N/m.
# Angular frequencies are plotted in units of 10^12 rad/s.
# Reference spring constant K0 = 1 N/m at d = a. The spring network
# shares the same bond lengths as the electronic triangular chain.
PHONON_DEFAULTS = {
    "m1": 1.0, "m2": 1.0, "m3": 1.0,
    **{"k" + key[1:]: value for key, value in CHAIN_HOPPING_DEFAULTS.items()},
}
DEFAULTS.update(PHONON_DEFAULTS)

PHONON_PARAMETERS = [
    ("Masses · atomic mass units (u)", [
        ("m1", "m₁", 0.5, 200.0),
        ("m2", "m₂", 0.5, 200.0),
        ("m3", "m₃", 0.5, 200.0),
    ]),
    ("Common spring constants · N/m", [
        ("k12", "k₁₂", 0.0, 150.0),
        ("k23", "k₂₃", 0.0, 150.0),
        ("k13", "k₁₃", 0.0, 150.0),
    ]),
    ("Additional spring constants · N/m", [
        ("k12p", "k′₁₂  [model 1]", 0.0, 150.0),
        ("k22", "k′₂₂  [model 2]", 0.0, 150.0),
        ("k23p", "k′₂₃  [model 3]", 0.0, 150.0),
        ("k22p", "k″₂₂  [model 4]", 0.0, 150.0),
    ]),
]

PHONON_NAMES = {
    0: "Basic triangular chain",
    3: "Extra 2–3 intercell spring",
    2: "Nearest-cell 2–2 springs",
    1: "Extra 2–1 intercell spring",
    4: "Long-range 2–2 springs (4a)",
}
PHONON_SHORT = {
    0: "0 · basic triangular chain",
    3: "3 · intercell 2–3 spring",
    2: "2 · nearest 2–2 springs",
    1: "1 · intercell 2–1 spring",
    4: "4 · long-range 2–2 springs",
}
PHONON_ACTIVE = {0: None, 3: "k23p", 2: "k22", 1: "k12p", 4: "k22p"}

PARAMETERS = [
    ("On-site energies · eV", [
        ("V1", "V₁", -2.50, 2.50),
        ("V2", "V₂", -2.50, 2.50),
        ("V3", "V₃", -2.50, 2.50),
    ]),
    ("Shared hoppings · eV", [
        ("t12", "t₁₂", -2.00, 2.00),
        ("t23", "t₂₃", -2.00, 2.00),
        ("t13", "t₁₃", -2.00, 2.00),
    ]),
    ("Additional hoppings · eV", [
        ("t12p", "t′₁₂  [model 1]", -2.00, 2.00),
        ("t22", "t′₂₂  [model 2]", -2.00, 2.00),
        ("t23p", "t′₂₃  [model 3]", -2.00, 2.00),
        ("t22p", "t″₂₂  [model 4]", -2.00, 2.00),
    ]),
    ("Geometry", [
        ("a", "a  (nm)", 0.20, 5.00),
    ]),
]

MODEL_NAMES = {
    0: "Basic triangular chain",
    3: "Extra intercell 2–3 hopping",
    2: "Nearest-cell 2–2 hopping",
    1: "Extra intercell 2–1 hopping",
    4: "Next-nearest-cell 2–2 hopping",
}
MODEL_SHORT = {
    0: "0 · basic triangular chain",
    3: "3 · intercell 2–3",
    2: "2 · nearest 2–2",
    1: "1 · intercell 2–1",
    4: "4 · long-range 2–2",
}
MODEL_ACTIVE = {0: None, 3: "t23p", 2: "t22", 1: "t12p", 4: "t22p"}

BLUE = "#2563eb"
GOLD = "#e99b1b"
GREEN = "#0e9878"
ATOM = {1: "#d75a6a", 2: "#7a5ac7", 3: "#17969c"}
BOND = "#7e8ca7"
ACCENT = "#d69214"
INK = "#1b2942"
MUTED = "#607089"
BG = "#f4f7fc"


def bloch_hamiltonian(q, params, model):
    """H(q) with q = 2*k*a in radians, shape (..., 3, 3).

    Convention: H_ab(q) = sum_m t[(a,0),(b,m)] exp(i*m*q).
    In particular, the 1--3 bond between 1_n and 3_(n-1) has exp(-i*q).
    Model 3 uses 2_n --> 3_(n+1) (= exp(+i*q)) exclusively.
    Model 0 contains only the base bonds.
    """
    if model not in MODEL_NAMES:
        raise ValueError("Model must be 0, 1, 2, 3, or 4")
    q = np.asarray(q, dtype=float)
    h = np.zeros(q.shape + (3, 3), dtype=complex)
    h[..., 0, 0] = params["V1"]
    h[..., 1, 1] = params["V2"]
    h[..., 2, 2] = params["V3"]

    u = np.full_like(q, params["t12"], dtype=complex)
    w = np.full_like(q, params["t23"], dtype=complex)
    v = params["t13"] * (1 + np.exp(-1j * q))

    if model == 3:
        w = w + params["t23p"] * np.exp(1j * q)
    elif model == 2:
        h[..., 1, 1] += 2 * params["t22"] * np.cos(q)
    elif model == 1:
        u = u + params["t12p"] * np.exp(-1j * q)
    elif model == 4:
        h[..., 1, 1] += 2 * params["t22p"] * np.cos(2 * q)

    h[..., 0, 1] = u
    h[..., 1, 0] = np.conjugate(u)
    h[..., 0, 2] = v
    h[..., 2, 0] = np.conjugate(v)
    h[..., 1, 2] = w
    h[..., 2, 1] = np.conjugate(w)
    return h


def analytic_energies(q, params, model):
    """Sorted real eigenvalues from the trig solution of the Hermitian cubic.

    det(E*I-H) = E^3 - T*E^2 + P*E - D.
    p = sqrt(T^2-3P)
    theta = acos((2T^3-9TP+27D)/(2p^3))/3
    E_n = (T + 2*p*cos(theta-2*pi*n/3))/3.
    """
    return analytic_hermitian_cubic(bloch_hamiltonian(q, params, model))


# Each permutation is a possible one-to-one assignment of three eigenvectors.
_PERMUTATIONS = np.array(list(permutations(range(3))))


def eigenvector_bands(matrices, track=True):
    """Eigenvalues and eigenvectors on an ordered momentum path.

    Match consecutive eigenvectors by maximum total squared overlap. At
    numerically degenerate points, align the degenerate subspace to the
    incoming basis by a unitary Procrustes rotation. Start at the first
    nondegenerate point, so an arbitrary basis at the initial point does
    not determine the identities. Labels are local to the chosen path.
    """
    values, vectors = np.linalg.eigh(matrices)
    if not track:
        return values, vectors
    scale = max(float(np.max(np.abs(values))), 1e-30)
    tol = 64 * np.finfo(float).eps * scale
    separated = np.flatnonzero(np.all(np.diff(values, axis=1) > tol, axis=1))
    start = int(separated[0]) if len(separated) else 0
    out = values.copy(); vec = vectors.copy()
    for direction in (1, -1):
        for i in range(start + direction, len(values) if direction == 1 else -1, direction):
            prev = vec[i-direction]
            cur = vectors[i].copy()
            overlap = np.abs(prev.conj().T @ cur)**2
            perm = _PERMUTATIONS[np.argmax(overlap[np.arange(3), _PERMUTATIONS].sum(axis=1))]
            # A basis at an exact degeneracy is arbitrary; transport it
            # within the eigenspace without mixing distinct eigenvalues.
            cuts = np.r_[0, np.flatnonzero(np.diff(values[i]) > tol)+1, 3]
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                if hi-lo > 1:
                    ids = np.flatnonzero((perm >= lo) & (perm < hi))
                    sub = cur[:, perm[ids]]
                    u, _, vh = np.linalg.svd(sub.conj().T @ prev[:, ids])
                    cur[:, perm[ids]] = sub @ (u @ vh)
            ordered = cur[:, perm]
            phase = np.sum(prev.conj()*ordered, axis=0)
            ordered *= np.exp(-1j*np.angle(phase))[None,:]
            out[i] = values[i, perm]; vec[i] = ordered
    return out, vec


def phonon_path_bands(phase, params, model, frequency_unit="angular", track=True):
    values, vectors = eigenvector_bands(phonon_dynamical_matrix(phase, params, model), track)
    # Suppress roundoff at the translational acoustic zero, regardless of label.
    at_zero = np.flatnonzero(np.asarray(phase) == 0)
    if len(at_zero):
        values[at_zero, np.argmin(values[at_zero], axis=1)] = 0.0
    w = np.sqrt(np.maximum(values, 0.0))
    return (w/(2*np.pi) if frequency_unit == "thz" else w), vectors


def flat_candidates(bands, rtol=1e-9):
    """Sampled flat eigenvalues, independent of sorting or path labels."""
    tol = rtol * max(1., float(np.max(np.abs(bands))))
    candidates = []
    for e in np.sort(bands[0]):
        if (not candidates or abs(e-candidates[-1]) > tol) and np.max(np.min(np.abs(bands-e), axis=1)) <= tol:
            candidates.append(float(e))
    return candidates


def _flat_text(bands):
    flat = flat_candidates(bands)
    return "  |  Sampled flat modes: " + (", ".join(f"{e:.6g}" for e in flat) if flat else "none")


def band_gaps(bands):
    """Return direct and indirect gaps for band pairs (1,2), (2,3)."""
    direct = [float(np.min(bands[:, n+1] - bands[:, n])) for n in (0, 1)]
    indirect = [float(np.min(bands[:, n+1]) - np.max(bands[:, n]))
                for n in (0, 1)]
    return direct, indirect


def _coord(n, atom):
    if atom == 1:
        return n, 0.0
    if atom == 2:
        return n + 0.25, np.sqrt(3)/4
    return n + 0.5, 0.0


def _bond(ax, p1, p2, t, color=BOND, alpha=0.8, zorder=2, curve=None):
    strength = min(abs(t), 2.0)
    lw = 1.25 + 1.75 * strength
    ls = "--" if t < 0 else "-"
    if abs(t) < 1e-9:
        alpha, lw, ls = 0.18, 1.0, ":"
    if curve is None:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                linewidth=lw, linestyle=ls, color=color,
                alpha=alpha, zorder=zorder, solid_capstyle="round")
    else:
        control = ((p1[0] + p2[0]) / 2, curve)
        path = MplPath([p1, control, p2],
                       [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
        ax.add_patch(PathPatch(path, fill=False, lw=lw, color=color,
                               linestyle=ls, alpha=alpha, zorder=zorder,
                               capstyle="round"))


def draw_lattice(ax, model, params):
    """Draw the periodic lattice, including the correct extra bond length."""
    ax.clear()
    ax.set_facecolor("white")
    ax.axvspan(2, 3, color="#eaf1fe", zorder=0)
    ax.axvline(2, color="#b8ccef", ls=":", lw=1)
    ax.axvline(3, color="#b8ccef", ls=":", lw=1)

    # Base triangular lattice, with both intracell and intercell t13 bonds.
    for n in range(0, 6):
        _bond(ax, _coord(n, 1), _coord(n, 2), params["t12"])
        _bond(ax, _coord(n, 2), _coord(n, 3), params["t23"])
        _bond(ax, _coord(n, 1), _coord(n, 3), params["t13"])
        if n < 5:
            _bond(ax, _coord(n, 3), _coord(n+1, 1), params["t13"])

    # Draw added hoppings with distinct gold arcs; clipping keeps the panel tidy.
    for n in range(0, 6):
        if model == 3:
            m = n + 1
            if 0 <= m <= 5:
                _bond(ax, _coord(n, 2), _coord(m, 3), params["t23p"],
                      color=ACCENT, alpha=0.86, zorder=3, curve=1.32)
        elif model == 2 and n < 5:
            _bond(ax, _coord(n, 2), _coord(n+1, 2), params["t22"],
                  color=ACCENT, alpha=0.85, zorder=3, curve=1.14)
        elif model == 1 and n < 5:
            _bond(ax, _coord(n, 2), _coord(n+1, 1), params["t12p"],
                  color=ACCENT, alpha=0.85, zorder=3, curve=1.32)
        elif model == 4 and n < 4:
            _bond(ax, _coord(n, 2), _coord(n+2, 2), params["t22p"],
                  color=ACCENT, alpha=0.72, zorder=3, curve=2.08)

    # Sites appear above the bonds.
    for n in range(0, 6):
        for atom in (1, 2, 3):
            x, y = _coord(n, atom)
            ax.add_patch(Circle((x, y), radius=0.083, facecolor=ATOM[atom],
                                edgecolor="white", linewidth=1.3, zorder=6))
            ax.text(x, y, str(atom), ha="center", va="center", fontsize=9,
                    color="white", weight="bold", zorder=7)

    # Illustrate cell period and identify physical couplings once, not per cell.
    ax.annotate("", xy=(3, 1.60), xytext=(2, 1.60),
                arrowprops={"arrowstyle": "|-|", "color": MUTED, "lw": 1.3})
    ax.text(2.5, 1.64, "2a", ha="center", va="bottom", color=INK,
            fontsize=11, fontstyle="italic")
    ax.text(2.05, 0.23, "t₁₂", color=INK, fontsize=9, ha="center")
    ax.text(2.45, 0.23, "t₂₃", color=INK, fontsize=9, ha="center")
    ax.text(2.27, -0.18, "t₁₃", color=INK, fontsize=9, ha="center")
    ax.text(2.0, -0.32, "V₁", color=ATOM[1], fontsize=9, ha="center")
    ax.text(2.25, 0.57, "V₂", color=ATOM[2], fontsize=9, ha="center")
    ax.text(2.54, -0.32, "V₃", color=ATOM[3], fontsize=9, ha="center")
    arc_labels = {0: "No added hopping", 3: "t′₂₃", 2: "t′₂₂", 1: "t′₁₂", 4: "t″₂₂  (4a)"}
    ax.text(4.62, 1.54 if model != 4 else 1.82, arc_labels[model],
            color=MUTED if model == 0 else "#ae7210", fontsize=10, weight="bold", ha="center")

    ax.set_xlim(-0.14, 5.66)
    ax.set_ylim(-0.39, 2.16)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title("LATTICE GEOMETRY", loc="left", fontsize=11,
                 fontweight="bold", color=INK, pad=10)
    ax.text(0.01, 0.97, ("Blue shading: one unit cell" if model == 0 else
              "Blue shading: one unit cell  |  Gold: added coupling"),
            transform=ax.transAxes, fontsize=9, color=MUTED,
            va="top", ha="left")


def draw_bands(ax, model, params, overlay=False, axis_mode="reduced",
               selected=None, track=True):
    """Draw the eigenvector-tracked roots and report gaps / optional band inspection."""
    ax.clear()
    ax.set_facecolor("white")
    q = np.linspace(-np.pi, np.pi, 801)
    x = q / np.pi if axis_mode == "reduced" else q / (2*params["a"])
    E, vectors = eigenvector_bands(bloch_hamiltonian(q, params, model), track)
    ax._band_data = (x, q, E)
    a = 2*params["a"]  # 1D translation length

    if overlay:
        for other in MODEL_NAMES:
            if other == model:
                continue
            other_e, _ = eigenvector_bands(bloch_hamiltonian(q, params, other), track)
            for i in range(3):
                ax.plot(x, other_e[:, i], ls="--", lw=1.0,
                        color="#aab5c8", alpha=0.68, zorder=1)

    for n, color in enumerate((BLUE, GOLD, GREEN)):
        ax.plot(x, E[:, n], lw=2.4, color=color,
                label=f"Band {n+1}", zorder=3)
    ax.axvline(0, lw=1, linestyle="--", color="#a3afc0", zorder=0)
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.grid(True, alpha=0.5, color="#e4ebf6", lw=0.85)
    ax.set_axisbelow(True)
    ax.set_ylabel("Energy (eV)", fontsize=10, color=INK)
    ax.set_xlabel(r"Reduced momentum $2ka/\pi$" if axis_mode == "reduced"
                  else r"Wave vector $k$ (nm$^{-1}$)", fontsize=10, color=INK)
    ax.set_title("ENERGY BAND STRUCTURE", loc="left", fontsize=11,
                 fontweight="bold", color=INK, pad=10)
    if axis_mode == "reduced":
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xticklabels(["−1", "−½", "Γ", "½", "1"])
    else:
        ticks = np.array([-1, -0.5, 0, 0.5, 1]) * np.pi / a
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.2f}" if abs(t) > 1e-12 else "Γ" for t in ticks])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=0, pad=8)
    ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=9,
              bbox_to_anchor=(1.0, 1.05))
    direct, indirect = band_gaps(np.sort(E, axis=1))

    inspect = None
    if selected is not None:
        q_selected = float(np.clip(selected[0], -np.pi, np.pi))
        band_selected = int(np.clip(selected[1], 0, 2))
        x_sel = q_selected / np.pi if axis_mode == "reduced" else q_selected / a
        idx = int(np.argmin(np.abs(q-q_selected)))
        q_selected = q[idx]; x_sel = x[idx]
        e_sel, eigvecs = E[idx], vectors[idx]
        ax.axvline(x_sel, color="#7f8da5", ls=":", lw=1.3)
        ax.scatter([x_sel], [e_sel[band_selected]], s=68,
                   facecolor="#ffffff", edgecolor=(BLUE, GOLD, GREEN)[band_selected],
                   lw=2.5, zorder=10)
        weights = np.abs(eigvecs[:, band_selected])**2
        inspect = (q_selected, band_selected, float(e_sel[band_selected]), weights)

    return q, E, direct, indirect, inspect



def phonon_dynamical_matrix(q, params, model):
    """Hermitian, mass-weighted positive-stiffness matrix, in (10^12 rad/s)^2.

    q is the dimensionless Bloch phase q = 2*k*a (dimensionless phase).
    Masses are provided in atomic mass units and springs in N/m. The scalar
    model follows the handwritten three-mass chain. In particular the shared
    k13 springs link 1_n--3_n and 1_n--3_(n-1).

    Added links by phonon model:
       0  no additional link
       3  2_n -- 3_(n+1)    k23p
       2  2_n -- 2_(n+/-1) k22
       1  2_n -- 1_(n+1)    k12p
       4  2_n -- 2_(n+/-2) k22p
    """
    if model not in PHONON_NAMES:
        raise ValueError("Phonon model must be 0, 1, 2, 3, or 4")
    q = np.asarray(q, dtype=float)
    m1, m2, m3 = (float(params[k]) for k in ("m1", "m2", "m3"))
    if min(m1, m2, m3) <= 0:
        raise ValueError("Masses must be strictly positive")
    k12, k13, k23 = (float(params[k]) for k in ("k12", "k13", "k23"))
    if any(float(params[k]) < 0 for k in ("k12","k13","k23",
                                       "k23p","k22","k22p","k12p")):
        raise ValueError("Spring constants must be nonnegative")
    # Divide by AMU_KG to obtain 1/s^2 and by 1e24 for (10^12rad/s)^2.
    scale = 1.0 / (AMU_KG * OMEGA_UNIT**2)
    A = (k12 + 2*k13) / m1
    B = (k12 + k23) / m2
    C = (2*k13 + k23) / m3
    u = np.full_like(q, k12 / np.sqrt(m1*m2), dtype=complex)
    v = k13 * (1 + np.exp(-1j*q)) / np.sqrt(m1*m3)
    w = np.full_like(q, k23 / np.sqrt(m2*m3), dtype=complex)
    if model == 3:
        B += params["k23p"] / m2
        C += params["k23p"] / m3
        w += params["k23p"] * np.exp(1j*q) / np.sqrt(m2*m3)
    elif model == 2:
        B = B + 2 * params["k22"] * (1 - np.cos(q)) / m2
    elif model == 1:
        A += params["k12p"] / m1
        B += params["k12p"] / m2
        u += params["k12p"] * np.exp(-1j*q) / np.sqrt(m1*m2)
    elif model == 4:
        B = B + 2 * params["k22p"] * (1 - np.cos(2*q)) / m2

    mat = np.zeros(q.shape + (3, 3), dtype=complex)
    mat[..., 0, 0] = A*scale
    mat[..., 1, 1] = B*scale
    mat[..., 2, 2] = C*scale
    mat[..., 0, 1] = -u*scale
    mat[..., 1, 0] = -np.conjugate(u)*scale
    mat[..., 0, 2] = -v*scale
    mat[..., 2, 0] = -np.conjugate(v)*scale
    mat[..., 1, 2] = -w*scale
    mat[..., 2, 1] = -np.conjugate(w)*scale
    return mat


def analytic_hermitian_cubic(matrices):
    """Sorted eigenvalues from the closed-form real-root formula for 3x3 H.

    Matrices may have arbitrary batch dimensions. Near triple degeneracy,
    the limiting trace/3 value is substituted. This calculation is shared
    mathematically by both tight-binding energies and squared frequencies.
    """
    h = np.asarray(matrices)
    mean = np.trace(h, axis1=-2, axis2=-1).real / 3
    centered = h - mean[..., None, None] * np.eye(3)
    p = np.sqrt(1.5 * np.sum(np.abs(centered)**2, axis=(-2, -1)))
    # Scale before evaluating determinant; equivalent to the depressed cubic.
    scaled = np.divide(centered, p[..., None, None], out=np.zeros_like(centered),
                       where=p[..., None, None] > 0)
    ratio = 13.5 * np.linalg.det(scaled).real
    theta = np.arccos(np.clip(ratio, -1, 1)) / 3
    n = np.arange(3)
    roots = mean[..., None] + (2*p[..., None]/3) * np.cos(
        theta[..., None] - 2*np.pi*n/3)
    # Near repeated roots arccos is ill-conditioned; refine those cases numerically.
    repeated = (p > 0) & (np.abs(ratio) > 1 - 1e-10)
    if np.any(repeated):
        roots = np.where(repeated[..., None], np.linalg.eigvalsh(h), np.sort(roots, axis=-1))
    return np.sort(roots, axis=-1)


def analytic_phonon_omega(q, params, model, frequency_unit="angular"):
    """Three nonnegative branches, ascending, angular 10^12 rad/s or THz.

    Uses the analytical cubic for lambda = (omega / 1e12)^2, followed by sqrt.
    """
    squared = analytic_hermitian_cubic(phonon_dynamical_matrix(q, params, model))
    # At the zone center translational invariance gives an exact acoustic zero.
    squared[..., 0] = np.where(np.asarray(q) == 0, 0.0, squared[..., 0])
    frequencies = np.sqrt(np.maximum(squared, 0))
    if frequency_unit == "thz":
        return frequencies / (2*np.pi)
    if frequency_unit != "angular":
        raise ValueError("frequency_unit must be 'angular' or 'thz'")
    return frequencies


def _coil(ax, start, end, strength, color=BOND, nturns=12,
          curved=None, alpha=0.90, zorder=2, radius=0.055):
    """Draw an actual coiled spring, with straight ends and wavy middle."""
    p0, p2 = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    t = np.linspace(0, 1, 300)
    centerline = (1-t)[:, None]*p0 + t[:, None]*p2
    if curved is not None:
        p1 = np.asarray(curved, dtype=float)
        centerline = ((1-t)**2)[:, None]*p0 + (2*(1-t)*t)[:, None]*p1 + (t*t)[:, None]*p2
    gradient = np.gradient(centerline, axis=0)
    tangent_length = np.linalg.norm(gradient, axis=-1)
    normal = np.column_stack([-gradient[:, 1], gradient[:, 0]]) / np.maximum(tangent_length[:, None], 1e-12)
    t_start, t_end = 0.13, 0.87
    inside = (t >= t_start) & (t <= t_end)
    cycle = (t-t_start)/(t_end-t_start)
    taper = np.clip(np.minimum((t-t_start)/0.05, (t_end-t)/0.05), 0, 1)
    amp = radius*min(1.4, 0.5 + strength/35) * np.sin(2*np.pi*nturns*cycle)*taper*inside
    pts = centerline + amp[:, None]*normal
    style = ":" if strength <= 1e-12 else "-"
    ax.plot(pts[:, 0], pts[:, 1], color=color, alpha=(0.2 if strength <= 1e-12 else alpha),
            lw=(1.1 if strength <= 1e-12 else 1.55), zorder=zorder,
            linestyle=style, solid_capstyle="round")


def draw_spring_chain(ax, model, params):
    """Render the mass-and-spring analogue of the user's triangle sketches."""
    ax.clear()
    ax.set_facecolor("white")
    ax.axvspan(2, 3, color="#eaf1fe", zorder=0)
    for cell in (2, 3):
        ax.axvline(cell, color="#b8ccef", ls=":", lw=1)
    # Draw all springs first, then masses on top.
    for n in range(6):
        _coil(ax, _coord(n,1), _coord(n,2), params["k12"], radius=.042)
        _coil(ax, _coord(n,2), _coord(n,3), params["k23"], radius=.042)
        _coil(ax, _coord(n,1), _coord(n,3), params["k13"], radius=.046)
        if n < 5:
            _coil(ax, _coord(n,3), _coord(n+1,1), params["k13"], radius=.046)
    for n in range(6):
        if model == 3 and n < 5:
            a0, a1 = _coord(n,2), _coord(n+1,3)
            _coil(ax, a0, a1, params["k23p"], color=ACCENT,
                  curved=(n+0.72, 1.56), radius=.066, nturns=18, zorder=4)
        elif model == 2 and n < 5:
            _coil(ax, _coord(n,2), _coord(n+1,2), params["k22"],
                  color=ACCENT, curved=(n+0.77, 1.12), radius=.05, zorder=4)
        elif model == 4 and n < 4:
            _coil(ax, _coord(n,2), _coord(n+2,2), params["k22p"],
                  color=ACCENT, curved=(n+1.27, 1.78),
                  nturns=23, radius=.07, zorder=4)
        elif model == 1 and n < 5:
            _coil(ax, _coord(n,2), _coord(n+1,1), params["k12p"],
                  color=ACCENT, curved=(n+0.68, 1.22), radius=.06,
                  nturns=15, zorder=4)
    for n in range(6):
        for atom in (1,2,3):
            x, y = _coord(n, atom)
            mass = params[f"m{atom}"]
            radius = 0.070 + 0.032*np.sqrt(mass / 40)
            ax.add_patch(Circle((x, y), radius=radius,
                                facecolor=ATOM[atom], edgecolor="white",
                                linewidth=1.4, zorder=7))
            ax.text(x, y, f"m{atom}", ha="center", va="center",
                    fontsize=8, weight="bold", color="white", zorder=8)

    ax.annotate("", xy=(3, 1.90), xytext=(2, 1.90),
                arrowprops={"arrowstyle": "|-|", "color": MUTED, "lw": 1.3})
    ax.text(2.5, 1.96, "2a (unit cell)", ha="center", color=INK, fontsize=10)
    ax.text(2.05, 0.23, "k₁₂", fontsize=10, ha="center", color=INK)
    ax.text(2.45, 0.23, "k₂₃", fontsize=10, ha="center", color=INK)
    ax.text(2.27, -0.20, "k₁₃", fontsize=10, ha="center", color=INK)
    labels = {0: "No added spring", 3: "k′₂₃: 2ₙ ↔ 3ₙ₊₁", 2: "k′₂₂: separation 2a",
              1: "k′₁₂: 2ₙ ↔ 1ₙ₊₁", 4: "k″₂₂: separation 4a"}
    ax.text(4.22, -0.32, labels[model], fontsize=10, ha="center",
            color=MUTED if model == 0 else "#ae7210", fontweight="bold")
    ax.text(.015, .97, ("Blue: unit cell  •  Mass size increases with mass" if model == 0 else
              "Blue: unit cell  •  Gold coils: additional spring  •  Mass size increases with mass"),
            transform=ax.transAxes, fontsize=9, color=MUTED, va="top", ha="left")
    ax.set_xlim(-.15, 5.7)
    ax.set_ylim(-.43, 2.35)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title("MASS–SPRING CHAIN", loc="left", fontsize=11, weight="bold", color=INK, pad=10)


def draw_phonon_branches(ax, model, params, overlay=False, axis_mode="reduced",
                         frequency_unit="angular", selected=None, track=True):
    """Plot three phonon branches vs reduced or physical wave vector."""
    ax.clear()
    ax.set_facecolor("white")
    phase = np.linspace(-np.pi, np.pi, 801)
    x = phase / np.pi if axis_mode == "reduced" else phase / (2*params["a"])
    omega, vectors = phonon_path_bands(phase, params, model, frequency_unit, track)
    ax._band_data = (x, phase, omega)
    if overlay:
        for other in PHONON_NAMES:
            if other == model:
                continue
            other_omega, _ = phonon_path_bands(phase, params, other, frequency_unit, track)
            for n in range(3):
                ax.plot(x, other_omega[:,n], color="#aab5c8", ls="--", lw=1,
                        alpha=.63, zorder=1)
    for n, color in enumerate((BLUE,GOLD,GREEN)):
        ax.plot(x, omega[:,n], lw=2.4, color=color,
                label=f"Branch {n+1}", zorder=3)
    ax.axvline(0, ls="--", lw=1, color="#a3afc0", zorder=0)
    ax.grid(True, alpha=.6, color="#e4ebf6")
    ax.set_axisbelow(True)
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_ylim(bottom=0)
    ylabel = r"Angular frequency $\omega$ ($10^{12}$ rad/s)" if frequency_unit == "angular" else r"Frequency $f$ (THz)"
    ax.set_ylabel(ylabel, fontsize=10, color=INK)
    ax.set_xlabel(r"Reduced wave vector $2qa/\pi$" if axis_mode=="reduced"
                  else r"Phonon wave vector $q$ (nm$^{-1}$)", fontsize=10, color=INK)
    ax.set_title("PHONON DISPERSION · THREE BRANCHES", loc="left", fontsize=11,
                 fontweight="bold", color=INK, pad=10)
    if axis_mode == "reduced":
        ax.set_xticks([-1,-.5,0,.5,1])
        ax.set_xticklabels(["−1", "−½", "Γ", "½", "1"])
    else:
        ticks = np.array([-1,-.5,0,.5,1])*np.pi/(2*params["a"])
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.2f}" if abs(t)>1e-12 else "Γ" for t in ticks])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=0, pad=8)
    ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=9,
              bbox_to_anchor=(1,1.05))
    inspect = None
    if selected is not None:
        q_selected = float(np.clip(selected[0], -np.pi, np.pi))
        n_selected = int(np.clip(selected[1], 0, 2))
        x_selected = q_selected/np.pi if axis_mode=="reduced" else q_selected/(2*params["a"])
        idx = int(np.argmin(np.abs(phase-q_selected)))
        q_selected = phase[idx]; x_selected = x[idx]
        eigenvectors = vectors[idx]
        omega_selected = omega[idx, n_selected]
        ax.axvline(x_selected, color="#7f8da5", lw=1.3, ls=":")
        ax.scatter([x_selected], [omega_selected], s=70,
                   facecolor="white", edgecolor=(BLUE,GOLD,GREEN)[n_selected], lw=2.5, zorder=10)
        displacement = eigenvectors[:,n_selected] / np.sqrt(
            np.array([params["m1"],params["m2"],params["m3"]]))
        amplitudes = np.abs(displacement)
        if np.max(amplitudes) > 0:
            amplitudes /= np.max(amplitudes)
        inspect = (q_selected, n_selected, omega_selected, amplitudes)
    return phase, omega, inspect


def reference_matrices(phase, params, model):
    """Independent bond-sum reference: row i couples to column j in cell d."""
    phase = np.asarray(phase)
    H = np.zeros(phase.shape + (3,3), complex)
    K = np.zeros_like(H)
    for i in range(3):
        H[...,i,i] = params[f"V{i+1}"]
    bonds = [(0,1,0,"12"),(1,2,0,"23"),(0,2,0,"13"),(2,0,1,"13")]
    extra = {3:(1,2,1,"23p"),2:(1,1,1,"22"),1:(1,0,1,"12p"),4:(1,1,2,"22p")}
    if model in extra:
        bonds.append(extra[model])
    for i,j,d,key in bonds:
        z = np.exp(1j*d*phase)
        t, k = params["t"+key], params["k"+key]
        H[...,i,j] += t*z
        H[...,j,i] += t*z.conj()
        K[...,i,i] += k
        K[...,j,j] += k
        K[...,i,j] -= k*z
        K[...,j,i] -= k*z.conj()
    m = np.sqrt([params["m1"],params["m2"],params["m3"]])
    return H, K / (m[:,None]*m[None,:]*AMU_KG*OMEGA_UNIT**2)


def run_self_test():
    """Test all five geometries against explicit real-space bond sums."""
    expected_springs = {"k12": 1., "k13": 1., "k23": 1.,
                        "k12p": 1/3, "k22": 1/4,
                        "k23p": 1/7, "k22p": 1/16}
    for key, value in {**expected_springs, "m1": 1., "m2": 1., "m3": 1.}.items():
        assert np.isclose(DEFAULTS[key], value), f"Incorrect default: {key}"
    print("PASS: inverse-square spring defaults and unit masses verified.")
    rng = np.random.default_rng(1827)
    count = 0
    for model in MODEL_NAMES:
        for _ in range(50):
            p = dict(DEFAULTS)
            for key in ("V1","V2","V3","t12","t13","t23","t23p","t22","t12p","t22p"):
                p[key] = float(rng.uniform(-1.3,1.3))
            for key in ("m1","m2","m3"):
                p[key] = float(rng.uniform(1,150))
            for key in ("k12","k13","k23","k23p","k22","k12p","k22p"):
                p[key] = float(rng.uniform(0,90))
            q = np.r_[0., -np.pi, np.pi, rng.uniform(-np.pi,np.pi,41)]
            h, dyn = bloch_hamiltonian(q,p,model), phonon_dynamical_matrix(q,p,model)
            href,dref = reference_matrices(q,p,model)
            assert np.allclose(h,href,atol=1e-12)
            assert np.allclose(dyn,dref,atol=1e-10)
            assert np.allclose(h,h.conj().swapaxes(-2,-1))
            assert np.allclose(dyn,dyn.conj().swapaxes(-2,-1))
            assert np.allclose(analytic_energies(q,p,model),np.linalg.eigvalsh(h),atol=5e-7,rtol=1e-7)
            lam = np.linalg.eigvalsh(dyn)
            assert np.min(lam) >= -1e-9
            assert np.allclose(analytic_phonon_omega(q,p,model),np.sqrt(np.maximum(lam,0)),atol=1e-5,rtol=1e-6)
            translation = np.sqrt([p["m1"],p["m2"],p["m3"]])
            assert np.allclose(dyn[0]@translation,0,atol=1e-10)
            assert analytic_phonon_omega(0.,p,model)[0] == 0
            if model:
                p[MODEL_ACTIVE[model]] = p[PHONON_ACTIVE[model]] = 0.
                assert np.allclose(bloch_hamiltonian(q,p,model),bloch_hamiltonian(q,p,0))
                assert np.allclose(phonon_dynamical_matrix(q,p,model),phonon_dynamical_matrix(q,p,0))
            count += len(q)
    p = dict(DEFAULTS)
    for key in p:
        if key.startswith(("V","t","k")):
            p[key] = 0.
    for model in MODEL_NAMES:
        assert np.allclose(analytic_energies(0.,p,model),0.)
        assert np.allclose(analytic_phonon_omega(0.,p,model),0.)
    print(f"PASS: {count} wavevector/parameter cases in each physics mode; independent bond sums, cubic roots, acoustic zero, and recovery of model 0 verified.")


# Kagome lattice: coordinates are dimensionless k_x*a, k_y*a.
KAGOME_NAMES = {0:'Basic kagome', 3:'Extra 2–3 hopping', 2:'Adjacent 2–2 hopping', 1:'Extra 2–1 hopping', 4:'Long-range 2–2 hopping'}
KAGOME_SHORT = {j:f'{j} · {name}' for j,name in KAGOME_NAMES.items()}
KAGOME_BASE = [(0,1,0,0,'t12'),(0,1,0,-1,'t12'),(0,2,0,0,'t13'),(0,2,-1,0,'t13'),(1,2,0,0,'t23'),(1,2,-1,1,'t23')]
KAGOME_EXTRA = {0:[],3:[(1,2,-1,0,'t23p'),(1,2,0,1,'t23p')],2:[(1,1,1,0,'t22')],1:[(0,1,-1,0,'t12p'),(0,1,1,-1,'t12p')],4:[(1,1,2,0,'t22p')]}
KAGOME_A = np.array([[2.,0.],[1.,np.sqrt(3)]])
KAGOME_BASIS = np.array([[0.,0.],[.5,np.sqrt(3)/2],[1.,0.]])
KAGOME_HOPPING_DEFAULTS = inverse_square_defaults(
    [(i,j,(di,dj),key) for i,j,di,dj,key in KAGOME_BASE +
     [bond for group in KAGOME_EXTRA.values() for bond in group]],
    KAGOME_BASIS, lambda d: np.asarray(d) @ KAGOME_A)
ELECTRONIC_KEYS = ('V1','V2','V3',*CHAIN_HOPPING_DEFAULTS)


def mode_defaults(mode):
    p = dict(DEFAULTS)
    if mode == 'kagome':
        p.update(KAGOME_HOPPING_DEFAULTS)
    return p

KAGOME_CORNERS = (2*np.pi/3)*np.column_stack((np.cos(np.arange(6)*np.pi/3),np.sin(np.arange(6)*np.pi/3)))
KAGOME_POINTS = np.array([[0.,0.],[np.pi/2,np.pi/(2*np.sqrt(3))],[2*np.pi/3,0.],[0.,0.]])


def kagome_hamiltonian(kx, ky, params, model):
    """Cartesian reduced coordinates kx*a, ky*a; Bloch convention +i k·R."""
    if model not in KAGOME_NAMES: raise ValueError('Invalid model')
    x,y=np.broadcast_arrays(np.asarray(kx,float),np.asarray(ky,float))
    alpha=2*x; beta=x+np.sqrt(3)*y
    u=params['t12']*(1+np.exp(-1j*beta))
    v=params['t13']*(1+np.exp(-1j*alpha))
    w=params['t23']*(1+np.exp(1j*(beta-alpha)))
    h=np.zeros(x.shape+(3,3),complex)
    h[...,0,0]=params['V1']; h[...,1,1]=params['V2']; h[...,2,2]=params['V3']
    if model == 3: w=w+params['t23p']*(np.exp(-1j*alpha)+np.exp(1j*beta))
    elif model==2: h[...,1,1]+=2*params['t22']*np.cos(alpha)
    elif model == 1: u=u+params['t12p']*(np.exp(-1j*alpha)+np.exp(1j*(alpha-beta)))
    elif model==4: h[...,1,1]+=2*params['t22p']*np.cos(2*alpha)
    for i,j,z in [(0,1,u),(0,2,v),(1,2,w)]:
        h[...,i,j]=z; h[...,j,i]=z.conj()
    return h


def kagome_energies(kx,ky,params,model):
    return analytic_hermitian_cubic(kagome_hamiltonian(kx,ky,params,model))


def kagome_path(n=160):
    pts=np.concatenate([np.linspace(p,q,n,endpoint=False) for p,q in zip(KAGOME_POINTS[:-1],KAGOME_POINTS[1:])]+[KAGOME_POINTS[-1:]])
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    return pts,dist,dist[[0,n,2*n,3*n]]


def kagome_mesh(n=24):
    """Triangular tessellation of the exact hexagonal first Brillouin zone."""
    from matplotlib.tri import Triangulation
    points={}
    for a,b in zip(KAGOME_CORNERS,np.roll(KAGOME_CORNERS,-1,axis=0)):
        for i in range(n+1):
            for j in range(n+1-i):
                p=(i*a+j*b)/n
                points[tuple(np.round(p,12))]=p
    xy=np.array(list(points.values()))
    return xy,Triangulation(xy[:,0],xy[:,1]).triangles

KAGOME_MESH, KAGOME_TRIANGLES = kagome_mesh()


def draw_kagome_lattice(ax,model,params):
    ax.clear(); ax.set_facecolor('white')
    cells={(i,j) for i in range(-2,3) for j in range(-2,3)}
    def pos(i,j,s): return i*KAGOME_A[0]+j*KAGOME_A[1]+KAGOME_BASIS[s]
    # Shade a primitive cell and draw all bonds from the same bond list used in tests.
    A,B=KAGOME_A
    polygon=np.array([[0,0],A,A+B,B,[0,0]])
    ax.fill(*polygon.T,color='#eaf1fe',zorder=0)
    ax.plot(*polygon.T,ls=':',color=BLUE,lw=1,zorder=1)
    for extra,bonds in [(False,KAGOME_BASE),(True,KAGOME_EXTRA[model])]:
        for i,j in cells:
            for s,r,di,dj,key in bonds:
                if (i+di,j+dj) not in cells: continue
                _bond(ax,pos(i,j,s),pos(i+di,j+dj,r),params[key],color=ACCENT if extra else BOND,alpha=.9 if extra else .65,zorder=3 if extra else 2)
    for s in range(3):
        xy=np.array([pos(i,j,s) for i,j in cells]); ax.scatter(*xy.T,s=82,color=ATOM[s+1],edgecolors='white',linewidths=.6,zorder=4)
        for x,y in xy:
            if -3.8<x<4.8 and -2.6<y<3.1: ax.text(x,y,str(s+1),ha='center',va='center',color='white',fontsize=6.5,zorder=5,clip_on=True)
    ax.set_xlim(-3.6,4.6); ax.set_ylim(-2.1,3.0); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(f'MODEL {model} · {KAGOME_NAMES[model]}',loc='left',fontsize=11,fontweight='bold',color=INK)
    ax.legend(handles=[Line2D([0],[0],color=BOND,label='Nearest neighbor'),Line2D([0],[0],color=ACCENT,label='Added hopping')],loc='lower center',ncol=2,frameon=False,fontsize=7)


def draw_kagome_path(ax,model,params,overlay=False,axis_mode='reduced',selected=None,track=True):
    ax.clear(); ax.set_facecolor('white')
    xy,d,ticks=kagome_path(); scale=1/np.pi if axis_mode=='reduced' else 1/params['a']; x=d*scale
    e, vectors=eigenvector_bands(kagome_hamiltonian(*xy.T,params,model),track)
    ax._band_data=(x,d,e)
    if overlay:
        for j in KAGOME_NAMES:
            if j!=model: ax.plot(x,eigenvector_bands(kagome_hamiltonian(*xy.T,params,j),track)[0],ls='--',color='#aab5c8',alpha=.55,lw=.9)
    for n,c in enumerate((BLUE,GOLD,GREEN)): ax.plot(x,e[:,n],color=c,lw=2,label=f'Band {n+1}')
    for tick in ticks: ax.axvline(tick*scale,color='#aab5c8',lw=.8,ls=':')
    ax.set_xticks(ticks*scale,['Γ','M','K','Γ']); ax.set_xlim(x[0],x[-1]); ax.grid(axis='y',alpha=.2)
    ax.set_title('HIGH-SYMMETRY PATH',loc='left',fontsize=10,fontweight='bold',color=INK)
    ax.set_ylabel('Energy (eV)'); ax.set_xlabel('Path distance × a/π' if axis_mode=='reduced' else 'Path distance (nm⁻¹)')
    ax.tick_params(labelsize=9); ax.legend(loc='best',fontsize=7,frameon=False,ncol=3)
    inspect=None
    if selected is not None:
        s,n=selected; s=float(np.clip(s,0,d[-1])); n=int(n)
        idx=int(np.argmin(np.abs(d-s))); s=d[idx]; k=xy[idx]
        es,vs=e[idx],vectors[idx]; ax.scatter(s*scale,es[n],color='white',edgecolor=(BLUE,GOLD,GREEN)[n],s=55,zorder=10)
        inspect=(k,n,es[n],np.abs(vs[:,n])**2)
    return e,inspect


def draw_kagome_surface(ax,model,params,axis_mode='reduced',view=None):
    ax.clear(); scale=1/np.pi if axis_mode=='reduced' else 1/params['a']
    xy=KAGOME_MESH; x,y=xy.T*scale; e=kagome_energies(*xy.T,params,model)
    for n,c in enumerate((BLUE,GOLD,GREEN)):
        ax.plot_trisurf(x,y,e[:,n],triangles=KAGOME_TRIANGLES,color=c,alpha=.82,linewidth=0,antialiased=True,shade=True)
    zmin,zmax=float(e.min()),float(e.max()); pad=max(.05,(zmax-zmin)*.08); floor=zmin-pad
    border=np.vstack([KAGOME_CORNERS,KAGOME_CORNERS[0]])*scale
    ax.plot(*border.T,zs=floor,color=MUTED,lw=1.2)
    path=KAGOME_POINTS*scale; ax.plot(*path.T,zs=floor,color=INK,ls='--',lw=1.1)
    for point,label in zip(path[:3],['Γ','M','K']): ax.text(*point,floor,label,color=INK,fontsize=9)
    ax.set_zlim(floor,zmax+pad); ax.set_box_aspect((1,1,.8))
    ax.set_xlabel('kₓa/π' if axis_mode=='reduced' else 'kₓ (nm⁻¹)',labelpad=5)
    ax.set_ylabel('kᵧa/π' if axis_mode=='reduced' else 'kᵧ (nm⁻¹)',labelpad=5)
    ax.set_zlabel('Energy (eV)',labelpad=7); ax.tick_params(labelsize=8)
    ax.set_title('3D ENERGY SURFACES · ENERGY ORDER',fontsize=10,fontweight='bold',color=INK,pad=12)
    ax.view_init(*(view or (28,-58)))
    ax.legend(handles=[Line2D([0],[0],color=c,lw=3,label=f'Energy rank {i+1}') for i,c in enumerate((BLUE,GOLD,GREEN))],loc='upper right',fontsize=8,frameon=False)
    return e


def kagome_figure(fig):
    fig.clear(); gs=fig.add_gridspec(2,2,width_ratios=[1,1.35],height_ratios=[1,1.05],left=.07,right=.94,top=.94,bottom=.10,wspace=.17,hspace=.39)
    return fig.add_subplot(gs[0,0]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[:,1],projection='3d')


def run_kagome_test():
    rng=np.random.default_rng(4107); count=0; err=0.
    for model in KAGOME_NAMES:
        for _ in range(40):
            p=dict(DEFAULTS); p.update({key:rng.uniform(-2,2) for key in p if key.startswith(('V','t'))})
            xy=rng.uniform(-4,4,(40,2)); h=kagome_hamiltonian(*xy.T,p,model); ref=np.zeros_like(h)
            for s in range(3): ref[:,s,s]=p[f'V{s+1}']
            for s,r,i,j,key in KAGOME_BASE+KAGOME_EXTRA[model]:
                z=p[key]*np.exp(1j*(xy@(i*KAGOME_A[0]+j*KAGOME_A[1])))
                ref[:,s,r]+=z; ref[:,r,s]+=z.conj()
            assert np.allclose(h,ref,atol=1e-12)
            err=max(err,float(np.max(np.abs(kagome_energies(*xy.T,p,model)-np.linalg.eigvalsh(ref)))))
            assert np.allclose(kagome_energies(*xy.T,p,model),np.linalg.eigvalsh(ref),atol=1e-9)
            if model:
                p[MODEL_ACTIVE[model]]=0.; assert np.allclose(kagome_hamiltonian(*xy.T,p,model),kagome_hamiltonian(*xy.T,p,0))
            count+=len(xy)
    p=dict(DEFAULTS,V1=0,V2=0,V3=0,t12=1,t13=1,t23=1)
    assert np.allclose(kagome_energies(*KAGOME_POINTS[:3].T,p,0),[[-2,-2,4],[-2,0,2],[-2,1,1]])
    assert np.allclose(kagome_energies(*KAGOME_MESH.T,p,0)[:,0],-2)
    print(f'PASS: {count} kagome instances, max error {err:.3g} eV; symmetric flat band, high-symmetry energies, bond sums and baseline recovery verified.')


def make_preview(output, mode="electronic", model=0):
    """Save a static demonstration without starting the Tk GUI."""
    fig = Figure(figsize=(12, 8), facecolor=BG)
    if mode == "kagome":
        fig.set_size_inches(14,8)
        diagram,bands,surface=kagome_figure(fig)
        params=mode_defaults("kagome")
        draw_kagome_lattice(diagram,model,params)
        draw_kagome_path(bands,model,params)
        draw_kagome_surface(surface,model,params)
        fig.savefig(output,dpi=150,facecolor=BG)
        print(f"Saved kagome preview to {output}")
        return
    gs = fig.add_gridspec(2, 1, left=.075, right=.96,
                          top=.95, bottom=.11, hspace=.24,
                          height_ratios=[.95, 1.4])
    diagram = fig.add_subplot(gs[0])
    bands = fig.add_subplot(gs[1])
    if mode == "phonon":
        draw_spring_chain(diagram, model, DEFAULTS)
        draw_phonon_branches(bands, model, DEFAULTS)
    else:
        draw_lattice(diagram, model, DEFAULTS)
        draw_bands(bands, model, DEFAULTS)
    fig.savefig(output, dpi=175, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(f"Saved {mode} preview to {output}")


def start_gui():
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    except ImportError:
        print("This GUI requires Tkinter and the TkAgg Matplotlib backend.\n"
              "On Linux try: sudo apt install python3-tk\n"
              "Install: python -m pip install numpy matplotlib")
        raise
    app = Explorer(tk, ttk, filedialog, messagebox, FigureCanvasTkAgg)
    app.root.mainloop()


class Explorer:
    """Tkinter interface preserving electronic functionality and adding phonons."""

    def __init__(self, tk, ttk, filedialog, messagebox, FigureCanvasTkAgg):
        self.tk, self.ttk = tk, ttk
        self.filedialog, self.messagebox = filedialog, messagebox
        self.params = dict(DEFAULTS)
        self.root = tk.Tk()
        self.root.title("Lattice Explorer")
        self.root.geometry("1490x930")
        self.root.minsize(1090, 700)
        self.root.configure(bg=BG)
        self.pending = None
        self.selected = None
        self.active_mode = "electronic"
        self.selected_models = {"electronic": 0, "phonon": 0, "kagome": 0}
        self.electronic_settings = {mode: {k: mode_defaults(mode)[k] for k in ELECTRONIC_KEYS}
                                    for mode in ("electronic", "kagome")}
        self.kagome_a = DEFAULTS["a"]
        self.chain_a = self.params["a"]
        self.ax_surface = None
        self.surface_view = (28,-58)
        self.scales = {}
        self.entry_vars = {}
        self.entries = {}
        self.mode_var = tk.StringVar(value="electronic")
        self.model_var = tk.IntVar(value=0)
        self.overlay_var = tk.BooleanVar(value=False)
        self.axis_var = tk.StringVar(value="reduced")
        self.frequency_var = tk.StringVar(value="angular")
        self.summary_var = tk.StringVar(value="")
        self.inspect_var = tk.StringVar(value="Click a branch to inspect it.")

        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=INK, font=("Helvetica", 10))
        style.configure("Section.TLabel", background=BG, foreground=INK,
                        font=("Helvetica", 11, "bold"))
        style.configure("Title.TLabel", background=BG, foreground=INK,
                        font=("Helvetica", 17, "bold"))
        style.configure("Detail.TLabel", background=BG, foreground=MUTED,
                        font=("Helvetica", 9))
        style.configure("TCheckbutton", background=BG, foreground=INK)
        style.configure("TRadiobutton", background=BG, foreground=INK)
        style.configure("TButton", padding=(8,5))

        top = ttk.Frame(self.root, padding=(20,13))
        top.pack(fill="x")
        ttk.Label(top, text="LATTICE EXPLORER", style="Title.TLabel").pack(side="left")
        self.subtitle_var = tk.StringVar(value="5 electronic Hamiltonians · 3 energy bands")
        ttk.Label(top, textvariable=self.subtitle_var, style="Detail.TLabel").pack(side="right")

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=14, pady=(0,12))
        side_outer = ttk.Frame(body, width=340)
        side_outer.pack(side="left", fill="y", padx=(0,12))
        side_outer.pack_propagate(False)
        side_canvas = tk.Canvas(side_outer, bg=BG, bd=0, highlightthickness=0, width=320)
        scroll = ttk.Scrollbar(side_outer, orient="vertical", command=side_canvas.yview)
        side_canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        side_canvas.pack(side="left", fill="both", expand=True)
        sidebar = ttk.Frame(side_canvas, padding=(6,4,12,12))
        window = side_canvas.create_window((0,0), anchor="nw", window=sidebar)
        sidebar.bind("<Configure>", lambda e: side_canvas.configure(scrollregion=side_canvas.bbox("all")))
        side_canvas.bind("<Configure>", lambda e: side_canvas.itemconfigure(window,width=e.width))
        # Mouse-wheel over the scroll area to reach all physical parameters.
        side_canvas.bind("<MouseWheel>", lambda event: side_canvas.yview_scroll(
            -int(event.delta/120) if event.delta else 0, "units"))

        self._section(sidebar, "Physics mode")
        mode_frame = ttk.Frame(sidebar)
        mode_frame.pack(fill="x")
        ttk.Radiobutton(mode_frame, text="1D electrons · E(k)", variable=self.mode_var,
                        value="electronic", command=self._on_mode).pack(anchor="w")
        ttk.Radiobutton(mode_frame, text="1D phonons · ω(q)", variable=self.mode_var,
                        value="phonon", command=self._on_mode).pack(anchor="w")
        ttk.Radiobutton(mode_frame,text="2D kagome · E(kₓ,kᵧ)",variable=self.mode_var,value="kagome",command=self._on_mode).pack(anchor="w")

        self._section(sidebar, "Select a lattice / spring model")
        self.model_radio_host = ttk.Frame(sidebar)
        self.model_radio_host.pack(fill="x")
        self._populate_model_radios()

        ttk.Label(sidebar, text="Next-cell convention: exp(+2ika) for forward links",
                  style="Detail.TLabel", wraplength=285).pack(anchor="w", pady=(8,0))

        self.frequency_frame = ttk.Frame(sidebar)
        self.frequency_frame.pack(fill="x", pady=(10,0))
        ttk.Label(self.frequency_frame, text="Phonon vertical-axis units:",
                  style="Detail.TLabel").pack(anchor="w")
        unit_row = ttk.Frame(self.frequency_frame)
        unit_row.pack(fill="x")
        ttk.Radiobutton(unit_row, text="ω · 10¹² rad/s", variable=self.frequency_var,
                        value="angular", command=self.schedule_update).pack(side="left")
        ttk.Radiobutton(unit_row, text="f · THz", variable=self.frequency_var,
                        value="thz", command=self.schedule_update).pack(side="left", padx=(7,0))
        self.frequency_frame.pack_forget()

        self.overlay_check = ttk.Checkbutton(sidebar, text="Overlay other models (dashed)",
                                            variable=self.overlay_var,
                                            command=self.schedule_update)
        self.overlay_check.pack(anchor="w", pady=(12,4))
        self.axis_frame = ttk.Frame(sidebar)
        self.axis_frame.pack(fill="x", pady=(0,6))
        ttk.Label(self.axis_frame, text="Horizontal axis:").pack(side="left")
        self.reduced_label = tk.StringVar(value="2ka/π")
        self.physical_label = tk.StringVar(value="k")
        ttk.Radiobutton(self.axis_frame, textvariable=self.reduced_label, variable=self.axis_var,
                        value="reduced", command=self.schedule_update).pack(side="left", padx=5)
        ttk.Radiobutton(self.axis_frame, textvariable=self.physical_label, variable=self.axis_var,
                        value="physical", command=self.schedule_update).pack(side="left")

        self.electronic_frame = ttk.Frame(sidebar)
        self.electronic_frame.pack(fill="x")
        for title, rows in PARAMETERS[:-1]:
            self._section(self.electronic_frame, title)
            for key, label, low, high in rows:
                self._add_parameter(self.electronic_frame, key, label, low, high)

        self.phonon_frame = ttk.Frame(sidebar)
        self.phonon_frame.pack(fill="x")
        for title, rows in PHONON_PARAMETERS:
            self._section(self.phonon_frame, title)
            for key, label, low, high in rows:
                self._add_parameter(self.phonon_frame, key, label, low, high)
        self.phonon_frame.pack_forget()

        self.geometry_frame = ttk.Frame(sidebar)
        self.geometry_frame.pack(fill="x")
        self.geometry_title = ttk.Label(self.geometry_frame,text="Lattice spacing · nearest neighbor",style="Section.TLabel")
        self.geometry_title.pack(anchor="w",pady=(15,7))
        self._add_parameter(self.geometry_frame, "a", "a  (nm)", .20, 5.00)

        buttons = ttk.Frame(sidebar)
        buttons.pack(fill="x", pady=(13,6))
        ttk.Button(buttons, text="Reset all parameters", command=self.reset).pack(fill="x", pady=3)
        ttk.Button(buttons, text="Export branches · CSV", command=self.export_csv).pack(fill="x", pady=3)
        ttk.Button(buttons, text="Save figure · PNG", command=self.save_png).pack(fill="x", pady=3)
        self.kagome_buttons = ttk.Frame(buttons)
        ttk.Button(self.kagome_buttons,text="Symmetric kagome preset",command=self.symmetric_kagome).pack(fill="x",pady=3)
        ttk.Button(self.kagome_buttons,text="Export 3D mesh · CSV",command=self.export_kagome_mesh).pack(fill="x",pady=3)
        self.help_label = ttk.Label(sidebar, style="Detail.TLabel", justify="left",
                                    text="Drag sliders or type a value.\n"
                                         "Default hopping: (a/d)² eV.\n"
                                         "Electron bands: eV. Phonon masses: u;\n"
                                         "springs: N/m. Phonons are scalar\n"
                                         "single-coordinate displacements.")
        self.help_label.pack(anchor="w", pady=(9,0))

        chart_frame = ttk.Frame(body)
        chart_frame.pack(side="left", fill="both", expand=True)
        self.figure = Figure(figsize=(10.3,8.0), dpi=100, facecolor=BG)
        gs = self.figure.add_gridspec(2,1, left=.075, right=.97,
                                     top=.965, bottom=.09, hspace=.23,
                                     height_ratios=[.86,1.34])
        self.ax_lattice = self.figure.add_subplot(gs[0])
        self.ax_bands = self.figure.add_subplot(gs[1])
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_plot_click)
        ttk.Label(chart_frame, textvariable=self.summary_var,
                  style="Section.TLabel").pack(anchor="w", padx=12, pady=(4,0))
        ttk.Label(chart_frame, textvariable=self.inspect_var,
                  style="Detail.TLabel").pack(anchor="w", padx=12, pady=(2,5))
        self._sync_active_controls()
        self.update_plot()

    def _section(self, parent, title):
        self.ttk.Label(parent, text=title, style="Section.TLabel").pack(
            anchor="w", pady=(15,7))

    def _add_parameter(self, parent, key, label, low, high):
        row = self.ttk.Frame(parent)
        row.pack(fill="x", pady=(2,7))
        top = self.ttk.Frame(row)
        top.pack(fill="x")
        self.ttk.Label(top, text=label).pack(side="left")
        var = self.tk.StringVar(value=f"{self.params[key]:.15g}")
        entry = self.ttk.Entry(top, textvariable=var, width=17, justify="right")
        entry.pack(side="right")
        entry.bind("<Return>", lambda e,k=key,lo=low,hi=high: self._commit(k,lo,hi))
        entry.bind("<FocusOut>", lambda e,k=key,lo=low,hi=high: self._commit(k,lo,hi))
        scale = self.ttk.Scale(row, orient="horizontal", from_=low, to=high,
                               command=lambda value,k=key: self._set_slider(k,value))
        scale.set(self.params[key])
        scale.pack(fill="x", pady=(5,0))
        self.entry_vars[key] = var
        self.scales[key] = scale
        self.entries[key] = entry

    def _set_slider(self, key, value):
        self.params[key] = float(value)
        if key in self.entry_vars:
            self.entry_vars[key].set(f"{self.params[key]:.15g}")
        self.schedule_update()

    def _commit(self, key, low, high):
        try:
            if self.entry_vars[key].get() == f"{self.params[key]:.15g}":
                return
            value = float(self.entry_vars[key].get())
            if not np.isfinite(value):
                raise ValueError
            value = float(np.clip(value, low, high))
        except ValueError:
            value = self.params[key]
        self.params[key] = value
        self.entry_vars[key].set(f"{value:.15g}")
        self.scales[key].set(value)
        self.schedule_update()

    def _populate_model_radios(self):
        for child in self.model_radio_host.winfo_children():
            child.destroy()
        labels = KAGOME_SHORT if self.active_mode == "kagome" else MODEL_SHORT if self.active_mode == "electronic" else PHONON_SHORT
        for model, label in sorted(labels.items()):
            self.ttk.Radiobutton(self.model_radio_host, text=label,
                                 variable=self.model_var, value=model,
                                 command=self._on_model).pack(anchor="w",pady=2)

    def _on_mode(self):
        new_mode = self.mode_var.get()
        if new_mode == self.active_mode:
            return
        self.selected_models[self.active_mode] = self.model_var.get()
        if self.active_mode == "kagome":
            self.kagome_a=self.params["a"]
            self.surface_view=(self.ax_surface.elev,self.ax_surface.azim)
        else: self.chain_a=self.params["a"]
        if self.active_mode in self.electronic_settings:
            self.electronic_settings[self.active_mode] = {k:self.params[k] for k in ELECTRONIC_KEYS}
        self.active_mode = new_mode
        if new_mode in self.electronic_settings:
            for key, value in self.electronic_settings[new_mode].items():
                self.scales[key].configure(state="normal")
                self.entries[key].configure(state="normal")
                self.scales[key].set(value)
                self.params[key] = value
                self.entry_vars[key].set(f"{value:.15g}")
        self.params["a"]=self.kagome_a if new_mode=="kagome" else self.chain_a
        self.scales["a"].set(self.params["a"])
        self.entry_vars["a"].set(f'{self.params["a"]:.15g}')
        self.geometry_title.configure(text="Lattice spacing · nearest neighbor")
        if new_mode=="kagome":
            self.ax_lattice,self.ax_bands,self.ax_surface=kagome_figure(self.figure)
            self.kagome_buttons.pack(fill="x")
        elif self.ax_surface is not None:
            self.figure.clear(); self.ax_surface=None
            gs=self.figure.add_gridspec(2,1,left=.075,right=.97,top=.965,bottom=.09,hspace=.23,height_ratios=[.86,1.34])
            self.ax_lattice=self.figure.add_subplot(gs[0]); self.ax_bands=self.figure.add_subplot(gs[1])
            self.kagome_buttons.pack_forget()
        self.reduced_label.set("2qa/π" if new_mode == "phonon" else "sa/π" if new_mode == "kagome" else "2ka/π")
        self.physical_label.set("q" if new_mode == "phonon" else "k")
        self.model_var.set(self.selected_models[new_mode])
        self._populate_model_radios()
        if new_mode == "phonon":
            self.electronic_frame.pack_forget()
            self.phonon_frame.pack(fill="x", before=self.geometry_frame)
            self.frequency_frame.pack(fill="x", before=self.overlay_check, pady=(10,0))
            self.subtitle_var.set("5 spring networks · 3 phonon branches · masses and springs")
        else:
            self.phonon_frame.pack_forget()
            self.electronic_frame.pack(fill="x", before=self.geometry_frame)
            self.frequency_frame.pack_forget()
            self.subtitle_var.set("5 kagome Hamiltonians · 2D path and 3D surfaces" if new_mode=="kagome" else "5 Bloch Hamiltonians · 3 electronic energy bands")
        self.selected = None
        self._sync_active_controls()
        self.schedule_update()

    def _on_model(self):
        self.selected = None
        self.selected_models[self.active_mode] = self.model_var.get()
        self._sync_active_controls()
        self.schedule_update()

    def _sync_active_controls(self):
        model = self.model_var.get()
        for key in ("t23p","t22","t12p","t22p"):
            state = "normal" if (self.active_mode in ("electronic","kagome")
                                 and key == MODEL_ACTIVE[model]) else "disabled"
            self.scales[key].configure(state=state)
            self.entries[key].configure(state=state)
        for key in ("k23p","k22","k22p","k12p"):
            state = "normal" if (self.active_mode=="phonon"
                                 and key == PHONON_ACTIVE[model]) else "disabled"
            self.scales[key].configure(state=state)
            self.entries[key].configure(state=state)

    def schedule_update(self):
        if not hasattr(self, "canvas"):
            return
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(75,self.update_plot)

    def update_plot(self):
        self.pending = None
        model = self.model_var.get()
        if self.active_mode == "kagome":
            view=(self.ax_surface.elev,self.ax_surface.azim) if self.ax_surface.has_data() else self.surface_view
            draw_kagome_lattice(self.ax_lattice,model,self.params)
            _,inspect=draw_kagome_path(self.ax_bands,model,self.params,self.overlay_var.get(),self.axis_var.get(),self.selected)
            mesh_e=draw_kagome_surface(self.ax_surface,model,self.params,self.axis_var.get(),view)
            widths=np.ptp(mesh_e,axis=0)
            self.summary_var.set(f"KAGOME · Model {model}  |  Energy-ranked BZ widths: {widths[0]:.4g}, {widths[1]:.4g}, {widths[2]:.4g} eV" + _flat_text(mesh_e))
            if inspect:
                k,n,e,w=inspect
                self.inspect_var.set(f"kₓa={k[0]:.3f}, kᵧa={k[1]:.3f} · Band {n+1}: {e:.4f} eV · Site weights {w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f}")
            else: self.inspect_var.set("Click a path band to inspect it; drag the 3D plot to rotate. Overlay applies to path only.")
        elif self.active_mode == "electronic":
            draw_lattice(self.ax_lattice,model,self.params)
            _, energies, direct, indirect, inspect = draw_bands(
                self.ax_bands,model,self.params,self.overlay_var.get(),
                self.axis_var.get(),self.selected)
            self.summary_var.set(
                f"ELECTRONS · Model {model}: {MODEL_NAMES[model]}    |    "
                f"Direct gaps: {direct[0]:.3f}, {direct[1]:.3f} eV   |   "
                f"Indirect gaps: {indirect[0]:.3f}, {indirect[1]:.3f} eV" + _flat_text(energies))
            if inspect:
                q,n,energy,weights=inspect
                self.inspect_var.set(
                    f"Selected: 2ka/π={q/np.pi:+.3f}  ·  "
                    f"Band {n+1}, E={energy:+.4f} eV  ·  "
                    f"Site weights: |ψ₁|²={weights[0]:.3f}, "
                    f"|ψ₂|²={weights[1]:.3f}, |ψ₃|²={weights[2]:.3f}")
            else:
                self.inspect_var.set("Click a band to inspect energy and site weights. "
                                     "Negative indirect gaps indicate energy overlap.")
        else:
            draw_spring_chain(self.ax_lattice,model,self.params)
            _, omega, inspect = draw_phonon_branches(
                self.ax_bands,model,self.params,self.overlay_var.get(),
                self.axis_var.get(),self.frequency_var.get(),self.selected)
            ranked = np.sort(omega,axis=1)
            sep = np.min(ranked[:,1:]-ranked[:,:-1],axis=0)
            unit = "10¹² rad/s" if self.frequency_var.get()=="angular" else "THz"
            omega_zero=analytic_phonon_omega(0.0,self.params,model,self.frequency_var.get())
            self.summary_var.set(
                f"PHONONS · Model {model}: {PHONON_NAMES[model]}    |    "
                f"ωₐ(Γ)={omega_zero[0]:.3g}    |    "
                f"Min branch spacings: {sep[0]:.2f}, {sep[1]:.2f} {unit}" + _flat_text(omega))
            if inspect:
                q,n,frequency,ampl=inspect
                self.inspect_var.set(
                    f"Selected: 2qa/π={q/np.pi:+.3f}  ·  "
                    f"Branch {n+1}, {'ω' if self.frequency_var.get()=='angular' else 'f'}="
                    f"{frequency:.4f} {unit}  ·  "
                    f"Relative displacements |u₁,u₂,u₃|=({ampl[0]:.2f}, "
                    f"{ampl[1]:.2f}, {ampl[2]:.2f})")
            else:
                self.inspect_var.set("Click a phonon branch to inspect its frequency and the "
                                     "three relative displacement amplitudes (max=1).")
        self.canvas.draw_idle()

    def on_plot_click(self,event):
        if event.inaxes != self.ax_bands or event.xdata is None or event.ydata is None:
            return
        x, path, bands = self.ax_bands._band_data
        i = int(np.argmin(np.abs(x-event.xdata)))
        n = int(np.argmin(np.abs(bands[i]-event.ydata)))
        self.selected = (float(path[i]), n)
        self.schedule_update()

    def reset(self):
        self.params = mode_defaults(self.active_mode)
        self.electronic_settings = {mode: {k: mode_defaults(mode)[k] for k in ELECTRONIC_KEYS}
                                    for mode in ("electronic", "kagome")}
        self.kagome_a=DEFAULTS["a"]; self.chain_a=DEFAULTS["a"]
        if self.active_mode=="kagome": self.params["a"]=self.kagome_a
        for key,scale in self.scales.items():
            scale.configure(state="normal")
            self.entries[key].configure(state="normal")
            scale.set(self.params[key])
            self.entry_vars[key].set(f"{self.params[key]:.15g}")
        self._sync_active_controls()
        self.selected=None
        self.schedule_update()

    def export_csv(self):
        mode,model=self.active_mode,self.model_var.get()
        filename=self.filedialog.asksaveasfilename(
            defaultextension=".csv",filetypes=[("CSV files","*.csv")],
            initialfile=f"{mode}_model_{model}_branches.csv")
        if not filename:
            return
        phase=np.linspace(-np.pi,np.pi,801)
        try:
            with open(filename,"w",newline="",encoding="utf-8") as f:
                writer=csv.writer(f)
                if mode=="kagome":
                    xy,d,_=kagome_path(); es=eigenvector_bands(kagome_hamiltonian(*xy.T,self.params,model))[0]; a=self.params["a"]
                    writer.writerow(["model","path_inv_nm","kx_inv_nm","ky_inv_nm","kx_a","ky_a","E1_eV","E2_eV","E3_eV"])
                    for k,s,e in zip(xy,d,es): writer.writerow([model,s/a,*(k/a),*k,*e])
                elif mode=="electronic":
                    bands=eigenvector_bands(bloch_hamiltonian(phase,self.params,model))[0]
                    writer.writerow(["model","2ka_over_pi","k_inv_nm","E1_eV","E2_eV","E3_eV"])
                    for xi,es in zip(phase,bands):
                        writer.writerow([model,xi/np.pi,xi/(2*self.params["a"]),*es])
                else:
                    angular=phonon_path_bands(phase,self.params,model,"angular")[0]
                    writer.writerow(["model","2qa_over_pi","q_inv_nm",
                                     "omega1_1e12_rad_s","omega2_1e12_rad_s","omega3_1e12_rad_s",
                                     "f1_THz","f2_THz","f3_THz"])
                    for xi,ws in zip(phase,angular):
                        writer.writerow([model,xi/np.pi,xi/(2*self.params["a"]),*ws,*(ws/(2*np.pi))])
        except OSError as exc:
            self.messagebox.showerror("Export failed",str(exc))

    def symmetric_kagome(self):
        self.model_var.set(0); self._on_model()
        for key,val in dict(V1=0,V2=0,V3=0,t12=1,t13=1,t23=1).items():
            self.params[key]=val; self.scales[key].set(val); self.entry_vars[key].set(f"{val:.15g}")
        self.schedule_update()

    def export_kagome_mesh(self):
        filename=self.filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV files","*.csv")],initialfile=f"kagome_model_{self.model_var.get()}_mesh.csv")
        if not filename: return
        try:
            with open(filename,"w",newline="",encoding="utf-8") as f:
                w=csv.writer(f); w.writerow(["kx_inv_nm","ky_inv_nm","kx_a","ky_a","E1_eV","E2_eV","E3_eV"])
                e=kagome_energies(*KAGOME_MESH.T,self.params,self.model_var.get())
                for k,es in zip(KAGOME_MESH,e): w.writerow([*(k/self.params["a"]),*k,*es])
        except OSError as exc: self.messagebox.showerror("Export failed",str(exc))

    def save_png(self):
        filename=self.filedialog.asksaveasfilename(
            defaultextension=".png",filetypes=[("PNG images","*.png")],
            initialfile=f"{self.active_mode}_model_{self.model_var.get()}_diagram.png")
        if not filename:
            return
        try:
            self.figure.savefig(filename,dpi=220,
                                facecolor=self.figure.get_facecolor(),bbox_inches="tight")
        except OSError as exc:
            self.messagebox.showerror("Save failed",str(exc))


def run_tracking_test():
    p = dict(DEFAULTS)
    p.update(V1=0., V2=0., V3=0., t12=1., t13=1., t23=1., t12p=1.)
    q = np.linspace(-np.pi,np.pi,601)
    h = bloch_hamiltonian(q,p,1)  # extra 2–1 = model 1
    e,v = eigenvector_bands(h)
    assert np.min(np.max(np.abs(e+1),axis=0)) < 1e-12, "Flat band must keep one identity"
    assert np.max(np.abs(h@v-v*e[:,None,:])) < 1e-11
    assert np.allclose(np.sort(e,axis=1),np.linalg.eigvalsh(h))
    assert np.allclose(flat_candidates(e),[-1.])
    xy,_,_=kagome_path()
    e,v=eigenvector_bands(kagome_hamiltonian(*xy.T,p,0))
    assert np.min(np.max(np.abs(e+2),axis=0)) < 1e-10
    assert np.allclose(flat_candidates(e),[-2.])
    for j in MODEL_NAMES:
        for matrix in (bloch_hamiltonian(q,p,j),phonon_dynamical_matrix(q,p,j),kagome_hamiltonian(*xy.T,p,j)):
            e,v=eigenvector_bands(matrix)
            assert np.allclose(np.sort(e,axis=1),np.linalg.eigvalsh(matrix))
            assert np.allclose(matrix@v,v*e[:,None,:],atol=1e-9)
    print("Eigenvector tracking tests passed (including the -1 eV crossing and kagome flat band).")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true",
                        help="Verify electronic/phonon cubic solutions numerically")
    parser.add_argument("--preview",nargs="?",const="electronic_preview.png",metavar="PNG",
                        help="Render an electronic preview without a GUI")
    parser.add_argument("--preview-phonon",nargs="?",const="phonon_preview.png",metavar="PNG",
                        help="Render a mass-and-spring phonon preview without a GUI")
    parser.add_argument("--preview-kagome",nargs="?",const="kagome_preview.png",metavar="PNG")
    parser.add_argument("--model", type=int, choices=range(5), default=0,
                        help="Model for headless preview (0–4; default 0)")
    args=parser.parse_args()
    if args.self_test:
        run_self_test()
        run_kagome_test()
        run_tracking_test()
    elif args.preview_kagome is not None:
        make_preview(args.preview_kagome,mode="kagome",model=args.model)
    elif args.preview is not None:
        make_preview(args.preview,mode="electronic",model=args.model)
    elif args.preview_phonon is not None:
        make_preview(args.preview_phonon,mode="phonon",model=args.model)
    else:
        start_gui()


if __name__=="__main__":
    main()
