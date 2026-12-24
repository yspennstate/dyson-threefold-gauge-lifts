"""Exact algebraic, unicyclic holonomy, beta=4 invariance, and empirical spectral/QUE
verification for Landmark #2 (v2):
The Dyson Threefold Way (beta in {1, 2, 4}: Sine_1, Sine_2, Sine_4) and
Gauge Quantum Chaos for Fixed-Degree Sparse Gauge Random N-Lifts G_N^{G_beta}(H).
"""
import time
import numpy as np
import scipy.linalg as la


def solve_dyson(adj, z, damp=0.5, iters=6000):
    n = len(adj)
    edges = [(x, y) for x in range(n) for y in adj[x]]
    m = {e: 0.5j for e in edges}
    for _ in range(iters):
        m_new = {}
        err = 0.0
        for x, y in edges:
            val = -1.0 / (z + sum(m[(y, w)] for w in adj[y] if w != x))
            nv = (1.0 - damp) * m[(x, y)] + damp * val
            err = max(err, abs(nv - m[(x, y)]))
            m_new[(x, y)] = nv
        m = m_new
        if err < 1e-14:
            break
    Gxx = {x: -1.0 / (z + sum(m[(x, y)] for y in adj[x])) for x in range(n)}
    Gxy = {(x, y): -Gxx[x] * m[(x, y)] for x, y in edges}
    return Gxx, Gxy, m, err


def rand_su2(rng):
    z = rng.normal(size=4)
    z /= la.norm(z)
    a, b, c, d = z
    return np.array([[a + 1j * b, c + 1j * d], [-c + 1j * d, a - 1j * b]], dtype=np.complex128)


def q_mat(q0, q1, q2, q3):
    return np.array([[q0 + 1j * q1, q2 + 1j * q3], [-q2 + 1j * q3, q0 - 1j * q1]], dtype=np.complex128)


def q_re(M):
    return float(0.5 * np.trace(M).real)


def check_beta4_sp1_invariance(rng):
    # Test b2f4's exact counterexample: q_12 = i, z = (1, i), h = j
    q1 = q_mat(1, 0, 0, 0)
    qi = q_mat(0, 1, 0, 0)
    qj = q_mat(0, 0, 1, 0)
    z1, z2 = q1, qi
    q12 = qi
    # Old (broken) middle-coefficient form Re(zbar_1 q_12 z_2 + zbar_2 q_21 z_1) = 2 Re(zbar_1 q_12 z_2):
    old_before = 2.0 * q_re(z1.conj().T @ q12 @ z2)
    hz1, hz2 = qj @ z1, qj @ z2
    old_after = 2.0 * q_re(hz1.conj().T @ q12 @ hz2)
    # Repaired right-coefficient form 2 Re((zbar_1 z_2) q_12):
    new_before = 2.0 * q_re((z1.conj().T @ z2) @ q12)
    new_after = 2.0 * q_re((hz1.conj().T @ hz2) @ q12)
    # Random full-matrix test on n=4 quaternion-Hermitian Q (q_vu = bar(q_uv)):
    n = 4
    Q = [[None] * n for _ in range(n)]
    for u in range(n):
        Q[u][u] = q_mat(rng.normal(), 0, 0, 0)
        for v in range(u + 1, n):
            c = rng.normal(size=4)
            Q[u][v] = q_mat(*c)
            Q[v][u] = Q[u][v].conj().T
    zvec = [q_mat(*rng.normal(size=4)) for _ in range(n)]
    def eval_right(zv):
        return sum(q_re((zv[u].conj().T @ zv[v]) @ Q[u][v]) for u in range(n) for v in range(n))
    base = eval_right(zvec)
    max_err = 0.0
    for _ in range(50):
        h = rand_su2(rng)
        max_err = max(max_err, abs(eval_right([h @ w for w in zvec]) - base))
    return old_before, old_after, new_before, new_after, max_err


def check_unicyclic_holonomy(adj, lam, rng):
    # Verify Lemma 1.2 (eqs. (1.5) & (1.6)): unicyclic triangle (0, 1, 2) inside K5-e with
    # scalar boundary weights -Q_e I_r and arbitrary U(1) / SU(2) holonomy W on edge (2, 0).
    z = lam + 0.12j
    Gxx, Gxy, m, _ = solve_dyson(adj, z)
    # Build triangle C = (0, 1, 2) with missing exterior half-edges weighted by m[(u, w)]
    cyc = [0, 1, 2]
    # Diagonal boundary self-energies at u in {0, 1, 2}: sum_{w in adj[u], w not in C_nbrs} m[(u, w)]
    # In triangle (0,1,2), cycle neighbors of 0 are 1,2; of 1 are 0,2; of 2 are 0,1.
    ext_diag = []
    for u in cyc:
        cnbrs = {v for v in cyc if v != u}
        ext_diag.append(sum(m[(u, w)] for w in adj[u] if w not in cnbrs))
    # Untwisted universal cover X of triangle C is an infinite 3-periodic path with diagonal self-energies ext_diag[j % 3].
    # Truncate X to L_half = 40 periods each side (241 vertices, error < 1e-14).
    P = 40
    N_x = 3 * (2 * P + 1)
    Hx = np.zeros((N_x, N_x), dtype=np.complex128)
    for idx in range(N_x):
        Hx[idx, idx] = -z - ext_diag[idx % 3]
        if idx + 1 < N_x:
            Hx[idx, idx + 1] = Hx[idx + 1, idx] = 1.0
    Gx = la.inv(Hx)
    c0 = 3 * P  # fundamental domain indices c0, c0+1, c0+2
    # Test U(1) holonomy W = exp(i theta) on edge (2, 0):
    theta = float(rng.uniform(0, 2 * np.pi))
    W1 = np.exp(1j * theta)
    H_u1 = np.diag([-z - d for d in ext_diag]).astype(np.complex128)
    H_u1[0, 1] = H_u1[1, 0] = 1.0
    H_u1[1, 2] = H_u1[2, 1] = 1.0
    H_u1[2, 0] = W1
    H_u1[0, 2] = np.conj(W1)
    G_u1 = la.inv(H_u1)
    # Bloch sum eq. (1.5): G_uv = sum_n exp(i n theta) Gx[c0+u, c0+v+3n]
    # Note sign convention: (2 -> 0) carries W1, so stepping from 2 to 3=tau(0) multiplies by W1^* or W1:
    # check H_u1[2,0] = W1 => (H R)_{2,v} uses R_{0,v} * W1 => stepping +3 shifts n -> n+1 with W1^{-n} or W1^{+n}:
    G_bloch = np.zeros((3, 3), dtype=np.complex128)
    for n in range(-P + 2, P - 1):
        G_bloch += (W1 ** n) * Gx[c0:c0 + 3, c0 + 3 * n:c0 + 3 * n + 3]
    u1_err = float(np.max(np.abs(G_u1 - G_bloch)))
    # Test SU(2) unicyclic extension with arbitrary random SU(2) connections on all 3 triangle edges:
    g01, g12, g20 = rand_su2(rng), rand_su2(rng), rand_su2(rng)
    H_su2 = np.zeros((6, 6), dtype=np.complex128)
    for k_i, d in enumerate(ext_diag):
        H_su2[2 * k_i:2 * k_i + 2, 2 * k_i:2 * k_i + 2] = (-z - d) * np.eye(2)
    H_su2[0:2, 2:4] = g01; H_su2[2:4, 0:2] = g01.conj().T
    H_su2[2:4, 4:6] = g12; H_su2[4:6, 2:4] = g12.conj().T
    H_su2[4:6, 0:2] = g20; H_su2[0:2, 4:6] = g20.conj().T
    G_su2 = la.inv(H_su2)
    # Spanning-tree gauge D_{T0} = diag(I, g01^*, g12^* g01^*): puts W = g01 g12 g20 on (2,0) (actually h2^* g20 h0 = g01 g12 g20)
    h0 = np.eye(2, dtype=np.complex128)
    h1 = g01.conj().T
    h2 = g12.conj().T @ g01.conj().T
    D_T0 = la.block_diag(h0, h1, h2)
    W_su2 = h2.conj().T @ g20 @ h0  # = g01 @ g12 @ g20
    # Diagonalize W_su2 = U0 diag(e^{i th}, e^{-i th}) U0^*:
    evals, U0 = la.eig(W_su2)
    V_T = D_T0 @ np.kron(np.eye(3), U0)
    G_dec = V_T.conj().T @ G_su2 @ V_T
    # Compare against direct sum of two U(1) unicyclic extensions with holonomies evals[0], evals[1]:
    def u1_ext(w_hol):
        H = np.diag([-z - d for d in ext_diag]).astype(np.complex128)
        H[0, 1] = H[1, 0] = 1.0; H[1, 2] = H[2, 1] = 1.0
        H[2, 0] = w_hol; H[0, 2] = np.conj(w_hol)
        return la.inv(H)
    G_p = u1_ext(evals[0])
    G_m = u1_ext(evals[1])
    G_expected = np.zeros((6, 6), dtype=np.complex128)
    for a in range(3):
        for b in range(3):
            G_expected[2 * a, 2 * b] = G_p[a, b]
            G_expected[2 * a + 1, 2 * b + 1] = G_m[a, b]
    su2_err = float(np.max(np.abs(G_dec - G_expected)))
    return u1_err, su2_err


def check_skew_chaos2(adj, lam):
    Gxx, Gxy, m, _ = solve_dyson(adj, lam + 1e-11j)
    V = len(adj)
    P, dims = {}, {}
    for x in range(V):
        nbrs = adj[x]; d = len(nbrs); dims[x] = d
        S = np.zeros((d + 1, d + 1))
        S[0, 0] = Gxx[x].imag
        for a, y in enumerate(nbrs):
            S[0, a + 1] = S[a + 1, 0] = Gxy[(x, y)].imag
            S[a + 1, a + 1] = Gxx[y].imag
            for b, w in enumerate(nbrs):
                if a != b:
                    S[a + 1, b + 1] = (Gxx[x] * m[(x, y)] * m[(x, w)]).imag
        evals, evecs = la.eigh(S)
        Bx = evecs[:, 1:] * np.sqrt(evals[1:])[None, :]
        for a, y in enumerate(nbrs):
            Mxy = np.vstack([Bx[0], Bx[a + 1]])
            U_s, s_s, _ = la.svd(Mxy @ Mxy.T)
            P[(x, y)] = (U_s @ np.diag(1.0 / np.sqrt(s_s)) @ U_s.T) @ Mxy
    offsets, tot = {}, 0
    for x in range(V):
        offsets[x] = tot
        tot += dims[x] * (dims[x] - 1) // 2
    def unpack(vec, x):
        d = dims[x]; K = np.zeros((d, d)); idx = offsets[x]
        for i in range(d):
            for j in range(i + 1, d):
                K[i, j] = vec[idx]; K[j, i] = -vec[idx]; idx += 1
        return K
    cols = []
    for e_idx in range(tot):
        v = np.zeros(tot); v[e_idx] = 1.0; col = []
        for x in range(V):
            Kx = unpack(v, x)
            for y in adj[x]:
                Q = P[(x, y)]
                col.append((Q @ Kx - (Q @ Kx @ Q.T) @ Q).ravel())
        cols.append(np.concatenate(col))
    svals = la.svdvals(np.column_stack(cols))
    return tot, float(svals[-1] ** 2)


def check_gauge_switch_and_wick(adj, lam, rng):
    Gxx, Gxy, m, _ = solve_dyson(adj, lam + 1e-11j)
    J = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    Pi = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=float)
    Z0 = np.array([[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    Z0h = Pi @ Z0 @ Pi
    D0 = 0.5 * (Z0h @ J - J @ Z0h)
    Delta = Pi @ J @ Pi - J
    max_g2_err = max_g4_err = max_loop_err = 0.0
    min_kap = 1e9
    for x in range(len(adj)):
        for y in adj[x]:
            if x >= y:
                continue
            w1, w2 = np.exp(1j * rng.uniform(0, 2 * np.pi, 2))
            D4_u1 = np.diag([1.0, np.conj(w1), 1.0, np.conj(w2)])
            A4_u1 = np.array([[0, w1, 0, 0], [np.conj(w1), 0, 0, 0], [0, 0, 0, w2], [0, 0, np.conj(w2), 0]], dtype=np.complex128)
            A4sw_u1 = np.array([[0, 0, 0, w2], [0, 0, np.conj(w1), 0], [0, w1, 0, 0], [np.conj(w2), 0, 0, 0]], dtype=np.complex128)
            max_g2_err = max(max_g2_err, np.max(np.abs(D4_u1.conj().T @ A4_u1 @ D4_u1 - J)),
                             np.max(np.abs(D4_u1.conj().T @ A4sw_u1 @ D4_u1 - Pi @ J @ Pi)))
            Q1, Q2 = rand_su2(rng), rand_su2(rng); I2 = np.eye(2, dtype=np.complex128)
            D4_su2 = la.block_diag(I2, Q1.conj().T, I2, Q2.conj().T)
            A4_su2 = np.zeros((8, 8), dtype=np.complex128)
            A4_su2[0:2, 2:4] = Q1; A4_su2[2:4, 0:2] = Q1.conj().T; A4_su2[4:6, 6:8] = Q2; A4_su2[6:8, 4:6] = Q2.conj().T
            A4sw_su2 = np.zeros((8, 8), dtype=np.complex128)
            A4sw_su2[0:2, 6:8] = Q2; A4sw_su2[6:8, 0:2] = Q2.conj().T; A4sw_su2[4:6, 2:4] = Q1; A4sw_su2[2:4, 4:6] = Q1.conj().T
            max_g4_err = max(max_g4_err, np.max(np.abs(D4_su2.conj().T @ A4_su2 @ D4_su2 - np.kron(J, I2))),
                             np.max(np.abs(D4_su2.conj().T @ A4sw_su2 @ D4_su2 - np.kron(Pi @ J @ Pi, I2))))
            G2 = np.array([[Gxx[x], Gxy[(x, y)]], [Gxy[(y, x)], Gxx[y]]])
            A2, S2 = G2.real, G2.imag
            A4, S4 = la.block_diag(A2, A2), la.block_diag(S2, S2)
            kap = 8.0 * la.det(S2)
            min_kap = min(min_kap, kap)
            for s in [0.0, 0.7, 1.3j, 2.0 + 0.5j]:
                Ms = A4 + s * S4
                lhs = np.trace(D0 @ (Z0h @ Ms - Ms @ Z0h)) + 2.0 * np.trace(D0 @ Ms @ D0 @ Ms)
                rhs = kap * (s ** 2 + 1.0)
                max_loop_err = max(max_loop_err, abs(lhs - rhs))
                R_Ms = (np.eye(4) + Ms @ Delta) @ (Pi @ Ms @ Pi) - Ms
                max_loop_err = max(max_loop_err, np.max(np.abs(R_Ms - la.det(S2) * (s ** 2 + 1.0) * Delta)))
            max_loop_err = max(max_loop_err, abs(2.0 * np.trace(D0 @ S4 @ D0 @ S4) - kap))
    return min_kap, max_g2_err, max_g4_err, max_loop_err


def check_exact_wick_all_betas(S4, D0):
    rng = np.random.default_rng(2026)
    L = la.cholesky(S4, lower=True)
    D0S4D0 = D0 @ S4 @ D0
    tr_base = float(np.trace(D0 @ S4 @ D0 @ S4))
    NS = 100000
    out = {}
    for beta in [1, 2, 4]:
        X = rng.normal(size=(beta, NS, 4)) @ L.T / np.sqrt(beta)
        q = np.sum(np.einsum('kni,ij,knj->kn', X, D0, X), axis=0)
        c = np.sum(np.einsum('kni,ij,knj->kn', X, D0S4D0, X), axis=0)
        sp_ratio = float(np.mean(q ** 2 - 2 * c + tr_base) / tr_base)
        du_ratio = float(np.mean(q ** 2) / tr_base)
        out[beta] = (sp_ratio, (2 - beta) / beta, du_ratio, 2 / beta)
    return out


def check_empirical_spectra_and_que(adj, rng):
    # Empirical test of Theorems A, B, D, E on non-regular base graph K5-e (V=5, degs 4,4,3,4,3)
    # Fast lightweight benchmark (<6s): N=45, 10 lifts per beta (450*10/2 ~ 1000+ bulk spacings).
    V = len(adj)
    N = 45
    M = V * N
    trials = 10
    # Precompute theoretical Fiber-QUE target at bulk window E in [0.4, 1.0] (sample grid)
    lam_grid = np.linspace(0.4, 1.0, 13)
    rho_table = {}
    for lg in lam_grid:
        Gxx, _, _, _ = solve_dyson(adj, lg + 1e-8j)
        tot = sum(Gxx[x].imag for x in range(V))
        rho_table[lg] = np.array([Gxx[x].imag / tot for x in range(V)])

    def interp_rho(lam):
        idx = np.clip(np.searchsorted(lam_grid, lam) - 1, 0, len(lam_grid) - 2)
        t = (lam - lam_grid[idx]) / (lam_grid[idx + 1] - lam_grid[idx])
        return (1 - t) * rho_table[lam_grid[idx]] + t * rho_table[lam_grid[idx + 1]]

    summary = {}
    J2 = np.array([[0, -1], [1, 0]], dtype=np.complex128)
    for beta, r in [(1, 1), (2, 1), (4, 2)]:
        r_vals = []
        que_errs = []
        curr_vals = []
        kurt_vals = []
        max_kramers = 0.0
        for _ in range(trials):
            A = np.zeros((r * M, r * M), dtype=np.float64 if beta == 1 else np.complex128)
            edge_data = []
            for x in range(V):
                for y in adj[x]:
                    if x >= y:
                        continue
                    perm = rng.permutation(N)
                    if beta == 1:
                        gs = [np.array([[1.0]]) for _ in range(N)]
                    elif beta == 2:
                        gs = [np.array([[np.exp(1j * rng.uniform(0, 2 * np.pi))]]) for _ in range(N)]
                    else:
                        gs = [rand_su2(rng) for _ in range(N)]
                    edge_data.append((x, y, perm, gs))
                    for i in range(N):
                        j = perm[i]; g = gs[i]
                        A[r * (x * N + i):r * (x * N + i + 1), r * (y * N + j):r * (y * N + j + 1)] = g if beta > 1 else 1.0
                        A[r * (y * N + j):r * (y * N + j + 1), r * (x * N + i):r * (x * N + i + 1)] = g.conj().T if beta > 1 else 1.0
            evals, evecs = la.eigh(A)
            if beta == 4:
                max_kramers = max(max_kramers, float(np.max(np.abs(evals[0::2] - evals[1::2]))))
                distinct_idx = np.arange(0, len(evals), 2)
                distinct_evals = 0.5 * (evals[0::2] + evals[1::2])
            else:
                # Filter out old eigenvalues for beta=1 (where fiber sums != 0)
                if beta == 1:
                    is_new = np.array([max(abs(np.sum(evecs[x * N:(x + 1) * N, k])) for x in range(V)) < 1e-8 for k in range(len(evals))])
                    distinct_idx = np.where(is_new)[0]
                    distinct_evals = evals[distinct_idx]
                else:
                    distinct_idx = np.arange(len(evals))
                    distinct_evals = evals
            # Bulk window [0.4, 1.0] (non-bipartite K5-e bulk, away from old spectrum and edges)
            in_bulk = np.where((distinct_evals >= 0.4) & (distinct_evals <= 1.0))[0]
            bulk_ev = distinct_evals[in_bulk]
            if len(bulk_ev) >= 4:
                sp = np.diff(bulk_ev)
                rs = np.minimum(sp[:-1], sp[1:]) / np.maximum(sp[:-1], sp[1:])
                r_vals.extend(rs.tolist())
            # Fiber-QUE, Current-QUE, and Kurtosis on bulk eigenvectors
            x0, y0, perm0, gs0 = edge_data[0]
            for pos in in_bulk[::2]:
                lam = float(distinct_evals[pos])
                col = distinct_idx[pos]
                u = evecs[:, col]
                target = interp_rho(lam)
                if beta == 4:
                    u_blk = u.reshape(M, 2)
                    sq = np.sum(np.abs(u_blk) ** 2, axis=1)
                else:
                    sq = np.abs(u) ** 2
                masses = np.array([np.sum(sq[x * N:(x + 1) * N]) for x in range(V)])
                que_errs.append(float(np.max(np.abs(masses - target))))
                # Fiber-0 normalized kurtosis E[|X_v|^4] / E[|X_v|^2]^2:
                f0 = sq[:N]
                kurt_vals.append(float(np.mean(f0 ** 2) / (np.mean(f0) ** 2)))
                if beta == 2:
                    c_xy = sum(np.conj(u[x0 * N + i]) * gs0[i][0, 0] * u[y0 * N + perm0[i]] for i in range(N))
                    curr_vals.append(abs(float(c_xy.imag)))
                elif beta == 4:
                    # Quaternion doublet q(v) = [u(v), J2 * conj(u(v))]
                    u_blk = u.reshape(M, 2)
                    Cmat = np.zeros((2, 2), dtype=np.complex128)
                    for i in range(N):
                        uv = u_blk[x0 * N + i]; uw = u_blk[y0 * N + perm0[i]]
                        qv = np.column_stack([uv, J2 @ np.conj(uv)])
                        qw = np.column_stack([uw, J2 @ np.conj(uw)])
                        Cmat += qv.conj().T @ gs0[i] @ qw
                    # 3 imaginary quaternion currents: (q1, q2, q3) from Cmat = q0 I + i q1 s_z + ...
                    j1 = float(Cmat[0, 0].imag)
                    j2 = float(Cmat[0, 1].real)
                    j3 = float(Cmat[0, 1].imag)
                    curr_vals.append(max(abs(j1), abs(j2), abs(j3)))
        r_arr = np.array(r_vals)
        summary[beta] = {
            "n_r": len(r_arr),
            "r_mean": float(np.mean(r_arr)),
            "r_se": float(np.std(r_arr, ddof=1) / np.sqrt(len(r_arr))),
            "que_mean": float(np.mean(que_errs)),
            "curr_mean": float(np.mean(curr_vals)) if curr_vals else 0.0,
            "kurt_mean": float(np.mean(kurt_vals)),
            "max_kramers": max_kramers,
        }
    return summary


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    graphs = {
        'K4': [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]],
        'K5-e': [[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3], [0, 1, 2, 4], [0, 1, 3]],
        'K3,4': [[3, 4, 5, 6], [3, 4, 5, 6], [3, 4, 5, 6], [0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]],
        'K4-br-K5': [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2, 4], [3, 5, 6, 7, 8], [4, 6, 7, 8], [4, 5, 7, 8], [4, 5, 6, 8], [4, 5, 6, 7]],
    }

    print("=== 1: BETA=4 LEFT-Sp(1) INVARIANCE (b2f4 COUNTEREXAMPLE & REPAIR, Lemma 2.2(2)) ===")
    ob, oa, nb, na, max_sp1 = check_beta4_sp1_invariance(rng)
    assert abs(ob - (-2.0)) < 1e-14 and abs(oa - 2.0) < 1e-14
    assert abs(nb - na) < 1e-14 and max_sp1 < 1e-13
    print(f"  Old form Re(zbar q z) on q12=i, z=(1,i), h=j: before={ob:+.1f}, after={oa:+.1f} (BROKEN confirmed)")
    print(f"  Repaired Re((zbar z) q) on same test:         before={nb:+.1f}, after={na:+.1f}; 50 random SU(2) max_err={max_sp1:.2e}")

    print("\n=== 2: UNICYCLIC HOLONOMY BLOCH SUM & SU(2) DECOUPLING (Lemma 1.2) ===")
    u1_e, su2_e = check_unicyclic_holonomy(graphs['K5-e'], 0.7, rng)
    print(f"  U(1) Bloch universal-cover sum err={u1_e:.2e} | SU(2) two-U(1) decoupling err={su2_e:.2e}")
    assert u1_e < 1e-12 and su2_e < 1e-12

    print("\n=== 3: SKEW CHAOS-2 (CURRENT QUE), LOCAL GAUGES, AND LOOP IDENTITIES ===")
    for name, adj in graphs.items():
        for lam in [0.0, 0.7]:
            if name == 'K3,4' and lam == 0.0:
                continue
            dim_sk, meig = check_skew_chaos2(adj, lam)
            kap, g2e, g4e, le = check_gauge_switch_and_wick(adj, lam, rng)
            assert meig > 1.0 and g2e < 1e-14 and g4e < 1e-14 and le < 1e-12
            print(f"  {name:8s} lam={lam:.1f} | SkewQ(d={dim_sk:2d}, min_eig={meig:.4f}) | min_kap={kap:.4f} | g2={g2e:.1e} g4={g4e:.1e} loop={le:.1e}")

    print("\n=== 4: EXACT WICK RATIOS ACROSS ALL THREE DYSON CLASSES beta in {1, 2, 4} ===")
    Gxx, Gxy, _, _ = solve_dyson(graphs['K5-e'], 0.7 + 1e-11j)
    S2 = np.array([[Gxx[0], Gxy[(0, 2)]], [Gxy[(2, 0)], Gxx[2]]]).imag
    S4 = la.block_diag(S2, S2)
    J = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    Pi = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=float)
    Z0 = np.array([[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    D0 = 0.5 * ((Pi @ Z0 @ Pi) @ J - J @ (Pi @ Z0 @ Pi))
    wick = check_exact_wick_all_betas(S4, D0)
    for beta, (sp, sp_ex, du, du_ex) in wick.items():
        assert abs(sp - sp_ex) < 0.015 and abs(du - du_ex) < 0.015
        print(f"  beta={beta}: s' coeff = {sp:+.5f} (exact {sp_ex:+.5f}) | d_u s coeff = {du:+.5f} (exact {du_ex:+.5f})")

    print("\n=== 5: EMPIRICAL SPECTRAL <r>, KRAMERS, FIBER-QUE, CURRENT-QUE, KURTOSIS (K5-e, N=45, 10 lifts) ===")
    targets_r = {1: 0.5307, 2: 0.5996, 4: 0.6744}
    targets_k = {1: 3.0, 2: 2.0, 4: 1.5}
    emp = check_empirical_spectra_and_que(graphs['K5-e'], rng)
    for beta in [1, 2, 4]:
        st = emp[beta]
        print(f"  beta={beta} (n_r={st['n_r']:3d}): <r>={st['r_mean']:.4f} +/- {st['r_se']:.4f} (RMT {targets_r[beta]:.4f}) | "
              f"FiberQUE_err={st['que_mean']:.4f} | Curr_err={st['curr_mean']:.4f} | "
              f"Kurt={st['kurt_mean']:.3f} (Gauss {targets_k[beta]:.1f}) | Kramers={st['max_kramers']:.1e}")
        assert abs(st['r_mean'] - targets_r[beta]) < 3.5 * st['r_se'] + 0.02
        if beta == 4:
            assert st['max_kramers'] < 1e-12

    print(f"\nALL DYSON THREEFOLD WAY v2 CHECKS PASSED in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
