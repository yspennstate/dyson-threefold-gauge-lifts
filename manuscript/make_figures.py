"""Generate two publication-grade pure-grayscale vector PDF figures for Landmark #2
(dyson_gauge_lifts/manuscript/main.tex) on the non-regular base graph K5 - e.
Pure black text (#000000), pure grayscale strokes/fills (zero chroma for PS02/PS03),
Computer Modern / Serif typography.
"""
import pathlib
import re
import time
import fitz
import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon

OUT = pathlib.Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})


def rand_su2(rng):
    z = rng.normal(size=4)
    z /= la.norm(z)
    a, b, c, d = z
    return np.array([[a + 1j * b, c + 1j * d], [-c + 1j * d, a - 1j * b]], dtype=np.complex128)


def wigner_r_density(r, beta):
    raw = ((r + r ** 2) ** beta) / ((1.0 + r + r ** 2) ** (1.0 + 1.5 * beta))
    norm = float(np.trapezoid(raw, r))
    return raw / norm


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261224)
    adj = [[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3], [0, 1, 2, 4], [0, 1, 3]]
    V = len(adj)
    N = 45
    M = V * N
    trials = 10

    r_data = {}
    for beta, blk in [(1, 1), (2, 1), (4, 2)]:
        r_vals = []
        for _ in range(trials):
            A = np.zeros((blk * M, blk * M), dtype=np.float64 if beta == 1 else np.complex128)
            for x in range(V):
                for y in adj[x]:
                    if x >= y:
                        continue
                    perm = rng.permutation(N)
                    for i in range(N):
                        j = perm[i]
                        if beta == 1:
                            A[x * N + i, y * N + j] = 1.0
                            A[y * N + j, x * N + i] = 1.0
                        elif beta == 2:
                            g = np.exp(1j * rng.uniform(0, 2 * np.pi))
                            A[x * N + i, y * N + j] = g
                            A[y * N + j, x * N + i] = np.conj(g)
                        else:
                            g = rand_su2(rng)
                            A[2 * (x * N + i) : 2 * (x * N + i + 1), 2 * (y * N + j) : 2 * (y * N + j + 1)] = g
                            A[2 * (y * N + j) : 2 * (y * N + j + 1), 2 * (x * N + i) : 2 * (x * N + i + 1)] = g.conj().T
            evals = la.eigvalsh(A)
            if beta == 4:
                distinct_ev = 0.5 * (evals[0::2] + evals[1::2])
            else:
                distinct_ev = evals
            # Bulk window [0.25, 1.45] (away from old eigenvalues of K5-e: {-1.56, -1, 0, -1, 3.56}!)
            in_bulk = distinct_ev[(distinct_ev >= 0.25) & (distinct_ev <= 1.45)]
            if len(in_bulk) >= 4:
                sp = np.diff(in_bulk)
                rs = np.minimum(sp[:-1], sp[1:]) / np.maximum(sp[:-1], sp[1:])
                r_vals.extend(rs.tolist())
        r_data[beta] = np.array(r_vals)

    # === FIGURE 1: The Dyson Threefold Way (beta = 1, 2, 4) on K5 - e ===
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.55), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")
    rr = np.linspace(0.0, 1.0, 250)
    p_poi = 2.0 / ((1.0 + rr) ** 2)

    specs = [
        (1, r"(a) $\beta=1$: $\mathrm{Sine}_1$ (GOE)", 0.531),
        (2, r"(b) $\beta=2$: $U(1)$, $\mathrm{Sine}_2$ (GUE)", 0.600),
        (4, r"(c) $\beta=4$: $SU(2)$, $\mathrm{Sine}_4$ (GSE)", 0.674),
    ]
    for ax, (beta, title, rmt) in zip(axes, specs):
        arr = r_data[beta]
        rm = float(np.mean(arr))
        pb = wigner_r_density(rr, beta)
        ax.hist(arr, bins=14, range=(0.0, 1.0), density=True,
                facecolor="#CCCCCC", edgecolor="#333333", linewidth=0.5,
                label=rf"Lifts ($\langle r\rangle={rm:.3f}$)")
        ax.plot(rr, pb, color="#000000", lw=1.45, ls="-", label=rf"$\mathrm{{Sine}}_{beta}$ (${rmt:.3f}$)")
        ax.plot(rr, p_poi, color="#777777", lw=1.0, ls="--", label="Poisson")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 2.75)
        ax.set_xlabel(r"Spacing ratio $r_j$")
        ax.set_title(title, pad=6)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#888888", framealpha=1.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"Density $P(r)$")

    fig.tight_layout(pad=0.75, w_pad=0.9)
    f1 = OUT / "fig1_dyson_threefold.pdf"
    fig.savefig(f1, format="pdf", facecolor="white")
    plt.close(fig)

    # === FIGURE 2: Unicyclic Holonomy Decoupling + Gauge-Coupled Switch ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): Lemma 1.2 unicyclic SU(2) holonomy decoupling into two U(1) branches
    ax1.set_xlim(0.0, 10.0)
    ax1.set_ylim(0.0, 5.4)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(r"(a) Unicyclic $SU(2)$ holonomy decoupling", pad=6)

    # Left triangle with holonomy W on edge e_*
    tri = [(0.9, 1.35), (2.7, 1.35), (1.8, 3.45)]
    ax1.plot([tri[0][0], tri[2][0]], [tri[0][1], tri[2][1]], color="black", lw=1.4)
    ax1.plot([tri[2][0], tri[1][0]], [tri[2][1], tri[1][1]], color="black", lw=1.4)
    ax1.plot([tri[0][0], tri[1][0]], [tri[0][1], tri[1][1]], color="black", lw=1.9, ls="--")
    for idx, (px, py) in enumerate(tri):
        ax1.add_patch(Circle((px, py), 0.30, facecolor="white", edgecolor="black", lw=1.0, zorder=4))
        ax1.text(px, py, rf"$v_{idx}$", ha="center", va="center", fontsize=7.6, color="black", zorder=5)
    ax1.text(1.12, 2.55, r"$I_2$", ha="right", va="center", fontsize=7.8, color="black")
    ax1.text(2.48, 2.55, r"$I_2$", ha="left", va="center", fontsize=7.8, color="black")
    ax1.text(1.8, 0.88, r"$W\in SU(2)$", ha="center", va="top", fontsize=7.8, color="black")
    ax1.text(1.8, 4.35, r"Spanning-tree gauge $D_{T_0}$", ha="center", va="center", fontsize=7.6, color="black")

    # Arrow V_T = D_{T_0}(I x U_0)
    ax1.annotate("", xy=(4.75, 2.45), xytext=(3.15, 2.45),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.2))
    ax1.text(3.95, 2.72, r"$I_T\otimes U_0$", ha="center", va="bottom", fontsize=7.8, color="black")

    # Right two decoupled U(1) boxes
    for y0, lbl, ph in [(2.88, r"Branch $+$", r"$e^{+i\theta}$"), (0.72, r"Branch $-$", r"$e^{-i\theta}$")]:
        ax1.add_patch(FancyBboxPatch((5.05, y0), 4.75, 1.52, boxstyle="round,pad=0.10",
                                     facecolor="#F2F2F2", edgecolor="#333333", lw=0.85))
        ax1.text(7.42, y0 + 1.12, lbl + r": $U(1)$ Bloch", ha="center", va="center", fontsize=7.5, color="black")
        ax1.text(7.42, y0 + 0.44, r"holonomy " + ph + r" ($|e^{\pm in\theta}|=1$)",
                 ha="center", va="center", fontsize=7.1, color="black")
    ax1.text(7.42, 2.56, r"$\oplus$", ha="center", va="center", fontsize=10.5, color="black")

    # Panel (b): Lemma 5.1 target-and-connection-coupled switch
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 5.4)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title(r"(b) Gauge-coupled edge-fiber switch", pad=6)

    def draw_gauge_side(x0, label, crossed):
        ax2.add_patch(FancyBboxPatch((x0, 0.85), 1.35, 3.15, boxstyle="round,pad=0.12",
                                     facecolor="#F2F2F2", edgecolor="#444444", lw=0.8))
        ax2.add_patch(FancyBboxPatch((x0 + 2.55, 0.85), 1.35, 3.15, boxstyle="round,pad=0.12",
                                     facecolor="#F2F2F2", edgecolor="#444444", lw=0.8))
        ax2.text(x0 + 0.675, 4.30, r"$V_x$", ha="center", va="bottom", fontsize=8.4, color="black")
        ax2.text(x0 + 3.225, 4.30, r"$V_y$", ha="center", va="bottom", fontsize=8.4, color="black")
        ax2.text(x0 + 1.95, 0.15, label, ha="center", va="bottom", fontsize=7.8, color="black")
        pts = {"v1": (x0 + 0.675, 3.20), "v3": (x0 + 0.675, 1.65), "v2": (x0 + 3.225, 3.20), "v4": (x0 + 3.225, 1.65)}
        if not crossed:
            ax2.plot([pts["v1"][0], pts["v2"][0]], [pts["v1"][1], pts["v2"][1]], color="black", lw=1.5)
            ax2.plot([pts["v3"][0], pts["v4"][0]], [pts["v3"][1], pts["v4"][1]], color="black", lw=1.5)
            ax2.text(x0 + 1.95, 3.38, r"$g_1$", ha="center", va="bottom", fontsize=7.8, color="black")
            ax2.text(x0 + 1.95, 1.82, r"$g_2$", ha="center", va="bottom", fontsize=7.8, color="black")
        else:
            ax2.plot([pts["v1"][0], pts["v4"][0]], [pts["v1"][1], pts["v4"][1]], color="black", lw=1.5)
            ax2.plot([pts["v3"][0], pts["v2"][0]], [pts["v3"][1], pts["v2"][1]], color="black", lw=1.5)
            ax2.text(x0 + 1.95, 3.40, r"$\tilde{g}_1$", ha="center", va="bottom", fontsize=7.8, color="black")
            ax2.text(x0 + 1.95, 1.08, r"$\tilde{g}_2$", ha="center", va="bottom", fontsize=7.8, color="black")
        for lbl, (px, py) in pts.items():
            ax2.add_patch(Circle((px, py), 0.30, facecolor="white", edgecolor="black", lw=1.0, zorder=4))
            ax2.text(px, py, rf"${lbl[0]}_{lbl[1]}$", ha="center", va="center", fontsize=7.4, color="black", zorder=5)

    draw_gauge_side(0.25, r"$D_4^* A_G|_S D_4 = J_\beta$", False)
    draw_gauge_side(5.80, r"$D_4^* A_{\tilde{G}}|_S D_4 = \Pi_\beta J_\beta \Pi_\beta$", True)
    ax2.annotate("", xy=(5.50, 2.42), xytext=(4.50, 2.42),
                 arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax2.text(5.00, 2.72, r"$\Pi_\beta$", ha="center", va="bottom", fontsize=8.6, color="black")

    fig.tight_layout(pad=0.85, w_pad=1.2)
    f2 = OUT / "fig2_holonomy_switch.pdf"
    fig.savefig(f2, format="pdf", facecolor="white")
    plt.close(fig)

    for fp in (f1, f2):
        doc = fitz.open(fp)
        for xref in doc[0].get_contents():
            s = doc.xref_stream(xref).decode("latin1")
            s = re.sub(r"(?<![0-9.])([0-9]*\.?[0-9]+)\s+g\b", r"\1 \1 \1 rg", s)
            s = re.sub(r"(?<![0-9.])([0-9]*\.?[0-9]+)\s+G\b", r"\1 \1 \1 RG", s)
            doc.update_stream(xref, s.encode("latin1"))
        tmp = str(fp) + ".tmp.pdf"
        doc.save(tmp, deflate=True)
        doc.close()
        pathlib.Path(tmp).replace(fp)

    print(
        f"Generated {f1.name} and {f2.name} in {time.time() - t0:.2f}s | "
        + " | ".join(f"beta={b}: n={len(r_data[b])}, <r>={np.mean(r_data[b]):.4f}" for b in (1, 2, 4))
    )


if __name__ == "__main__":
    main()
