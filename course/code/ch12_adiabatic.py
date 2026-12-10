"""Numerical data for the adiabatic, walk and kernel-reflection solvers of Lecture 12 (linear systems).

The example: n = 3 qubits, N = 8, and
    A = H^{(x)3} D H^{(x)3},   D = diag(kappa^{-k/7}),  k = 0, ..., 7,      |b> = |000>,
so that the eigenvalues of A are equally spaced on a logarithmic scale between 1/kappa and 1, and |b> has the weight
1/8 on every eigenvector. Unlike the Ising family of code/ch12_figures.py, whose gap stays far above 1/kappa, the gap of
this family closes as 1/kappa, the worst case of the bounds.

The solvers follow An and Lin (2022) for positive definite A, with one ancilla qubit:
    H0 = [[0, Q_b], [Q_b, 0]],  H1 = [[0, A Q_b], [Q_b A, 0]],  H(f) = (1 - f) H0 + f H1,  Q_b = 1 - |b><b|,
started in |0, b> and aimed at |0, x>. Evolutions are simulated exactly, with exponentials of H at the midpoints of
steps of length at most 0.2 in the time T s; the errors are trace distances to |0, x>.
  - vanilla AQC, f(s) = s; AQC(p) with p = 1.5; AQC(exp);
  - the randomization method of Subasi, Somma and Orsucci (2019), with the gap 1 - f + f/kappa of the positive
    definite case: q evolutions under H(f_j) for times uniform in [0, 2 pi / Delta(f_j)], at the points f_j
    equally spaced in the bound on the path length; the average over the times is taken exactly;
  - QAOA of depth P, e^{-i gamma_P H1} e^{-i beta_P H0} ... |0, b>, with the least total time sum(beta + gamma) at
    which some angles reach the error, found by SLSQP from discretised schedules and from the minimiser of <H1^2>;
  - the discrete adiabatic method of Costa et al. (2022): T steps of the qubitised walk W = R U of the block
    encoding U = [[Ht, S], [S, -Ht]] of Ht = H(f)/sqrt(2((1-f)^2 + f^2)), S = sqrt(1 - Ht^2), with the AQC(1.5)
    schedule at s = n/T, then eigenstate filtering by the Chebyshev polynomial R_l(H1; 1/kappa) of degree 2l;
  - kernel reflection on the augmented system of Dalzell (2024), with the exact norm of x, by the polynomial
    (2 R_l(sigma; 1/kappa) - 1 + eta)/(1 + eta) of the singular values of G_t = Q_b' A_t;
  - conjugate gradients on the same family with n = 10, for reference.

Writes, into figures/ch12/:
  ad_gap.dat     f, the gap of H(f) and the bound 1 - f + f/kappa (kappa = 10)
  ad_ticks.dat   the points f_j of the randomization method, of the walk (every 4th step) and of the layers of QAOA
  ad_err.dat     s and the distance to the instantaneous null state |0, x(f(s))> along vanilla AQC, AQC(1.5),
                 AQC(exp) and the walk, at the same time T
  ad_qaoa.dat    the layers of QAOA: the optimised angles and those of the discretised AQC(1.5) schedule
  ad_circle.dat  the eigenphases of the walk at s = 0, 1/2 and 1
  ad_filter.dat  x and the filter R_l(x; 1/kappa) for two degrees, and the eigenvalues of H1
  ad_kappa.dat   kappa and the cost of each method to reach the error 0.1
  ad_eps.dat     1/eps and the cost of each method at kappa = 10
  ad_kr.dat      t/|x| and the success probability of kernel reflection
and prints the numbers quoted in the text. It takes about 11 minutes.
"""
import os
import numpy as np
from scipy.optimize import minimize

OUT = "figures/ch12"
os.makedirs(OUT, exist_ok=True)

n = 3
N = 2**n
H1q = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
HAD = H1q
for _ in range(n - 1):
    HAD = np.kron(HAD, H1q)


def example(kappa):
    lam = kappa ** (-np.arange(N) / (N - 1))
    A = HAD @ np.diag(lam) @ HAD
    b = np.zeros(N); b[0] = 1
    return A, b


def tdist(rho, X):
    """The trace distance between the density matrix rho and the pure state X."""
    return 0.5 * np.abs(np.linalg.eigvalsh(rho - np.outer(X, X.conj()))).sum()


def cheb(l, y):
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    m = np.abs(y) <= 1
    out[m] = np.cos(l * np.arccos(y[m]))
    out[~m] = np.sign(y[~m])**l * np.cosh(l * np.arccosh(np.abs(y[~m])))
    return out


def filt(l, x, D):
    """The eigenstate filter R_l(x; D) = T_l(-1 + 2(x^2 - D^2)/(1 - D^2)) / T_l(-1 - 2 D^2/(1 - D^2))."""
    x = np.asarray(x, dtype=float)
    return cheb(l, -1 + 2 * (x**2 - D**2) / (1 - D**2)) / cheb(l, np.array([-1 - 2 * D**2 / (1 - D**2)]))[0]


class Path:
    def __init__(self, kappa):
        self.kappa = kappa
        self.A, self.b = example(kappa)
        Qb = np.eye(N) - np.outer(self.b, self.b); Z = np.zeros((N, N))
        self.H0 = np.block([[Z, Qb], [Qb, Z]])
        self.H1 = np.block([[Z, self.A @ Qb], [Qb @ self.A, Z]])
        x = np.linalg.solve(self.A, self.b); self.normx = np.linalg.norm(x); self.x = x / self.normx
        self.X = np.concatenate([self.x, np.zeros(N)])
        self.psi0 = np.concatenate([self.b, np.zeros(N)]).astype(complex)
        self.w0, self.V0 = np.linalg.eigh(self.H0)
        self.w1, self.V1 = np.linalg.eigh(self.H1)

    def H(self, f): return (1 - f) * self.H0 + f * self.H1
    def gapbound(self, f): return 1 - f + f / self.kappa

    def null(self, f):
        """The normalised |0, x(f)>, with A(f) x(f) = b."""
        y = np.linalg.solve((1 - f) * np.eye(N) + f * self.A, self.b)
        return np.concatenate([y / np.linalg.norm(y), np.zeros(N)])

    def gap(self, f):
        w = np.sort(np.abs(np.linalg.eigvalsh(self.H(f))))
        return w[2]                                  # two zero eigenvalues: |0, x(f)> and |1, b>

    # ----------------------------------------------------------------- schedules
    def sched(self, kind):
        k = self.kappa
        if kind == "vanilla":
            return lambda s: s
        if kind == "exp":
            u = np.linspace(0, 1, 200001)
            g = np.zeros_like(u); g[1:-1] = np.exp(-1 / (u[1:-1] * (1 - u[1:-1])))
            G = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2) * (u[1] - u[0])]); G /= G[-1]
            return lambda s: np.interp(s, u, G)
        p = kind
        if p == 1:
            return lambda s: (1 - k**(-s)) / (1 - 1 / k)
        return lambda s: k / (k - 1) * (1 - (1 + s * (k**(p - 1) - 1))**(1 / (1 - p)))

    # ----------------------------------------------------------------- continuous evolution
    def evolve(self, f, T, tau=0.2, track=None):
        M = max(1, int(np.ceil(T / tau))); h = 1.0 / M
        psi = self.psi0.copy()
        for m in range(M):
            w, V = np.linalg.eigh(self.H(f((m + 0.5) * h)))
            psi = V @ (np.exp(-1j * T * h * w) * (V.T @ psi))
            if track is not None and (m + 1) % max(1, M // 200) == 0:
                s = (m + 1) * h; track.append((s, np.sqrt(max(0.0, 1 - abs(self.null(f(s)) @ psi)**2))))
        return psi

    def err(self, psi): return np.sqrt(max(0.0, 1 - abs(self.X @ psi)**2))

    # ----------------------------------------------------------------- randomization method
    def rm(self, q):
        k = self.kappa; fj = (1 - k**(-np.arange(1, q + 1) / q)) / (1 - 1 / k)
        rho = np.outer(self.psi0, self.psi0.conj()); T = 0.0
        for f in fj:
            tau = 2 * np.pi / self.gapbound(f); T += tau / 2
            w, V = np.linalg.eigh(self.H(f))
            om = tau * (w[:, None] - w[None, :])
            with np.errstate(invalid="ignore", divide="ignore"):
                Mf = np.where(np.abs(om) < 1e-12, 1.0, (np.exp(-1j * om) - 1) / (-1j * om))
            rho = V @ (Mf * (V.T @ rho @ V)) @ V.T
        return tdist(rho, self.X), T, fj

    # ----------------------------------------------------------------- QAOA
    def qaoa(self, beta, gamma):
        psi = self.psi0.copy()
        for bk, gk in zip(beta, gamma):
            psi = self.V0 @ (np.exp(-1j * bk * self.w0) * (self.V0.T @ psi))
            psi = self.V1 @ (np.exp(-1j * gk * self.w1) * (self.V1.T @ psi))
        return psi

    def trotter(self, f, T, P):
        s = (np.arange(P) + 0.5) / P; fs = f(s)
        return T / P * (1 - fs), T / P * fs

    # ----------------------------------------------------------------- the walk
    def walk(self, f, T, track=False):
        Psi = np.concatenate([self.psi0, np.zeros(2 * N)])
        tr = []
        for m in range(T):
            fs = f(m / T); al = np.sqrt(2 * ((1 - fs)**2 + fs**2))
            w, V = np.linalg.eigh(self.H(fs) / al)
            c, sn = V @ np.diag(w) @ V.T, V @ np.diag(np.sqrt(np.clip(1 - w**2, 0, None))) @ V.T
            Psi = np.concatenate([c @ Psi[:2 * N] + sn @ Psi[2 * N:], -sn @ Psi[:2 * N] + c @ Psi[2 * N:]])
            if track and (m + 1) % max(1, T // 200) == 0:
                Y = self.null(f((m + 1) / T)); rho = np.outer(Psi[:2 * N], Psi[:2 * N].conj()) + np.outer(Psi[2 * N:], Psi[2 * N:].conj())
                tr.append(((m + 1) / T, tdist(rho, Y)))
        return Psi, tr

    def walk_err(self, Psi):
        rho = np.outer(Psi[:2 * N], Psi[:2 * N].conj()) + np.outer(Psi[2 * N:], Psi[2 * N:].conj())
        return tdist(rho, self.X), (self.X @ rho @ self.X).real

    def filter(self, Psi, l):
        """Apply R_l(H1; 1/kappa) to both halves of the walk state; the success probability and the error."""
        R = self.V1 @ np.diag(filt(l, self.w1, 1 / self.kappa)) @ self.V1.T
        a, c = R @ Psi[:2 * N], R @ Psi[2 * N:]
        p = (np.vdot(a, a) + np.vdot(c, c)).real
        rho = (np.outer(a, a.conj()) + np.outer(c, c.conj())) / p
        return p, tdist(rho, self.X)

    # ----------------------------------------------------------------- kernel reflection
    def kr(self, t, eta):
        k = self.kappa
        At = np.zeros((N + 1, N + 1)); At[:N, :N] = self.A; At[N, N] = 1 / t
        bp = np.concatenate([self.b, [1]]) / np.sqrt(2)
        G = (np.eye(N + 1) - np.outer(bp, bp)) @ At
        _, sv, Vt = np.linalg.svd(G)
        l = int(np.ceil(k * np.log(2 / eta) / 2))
        pv = (2 * filt(l, sv, 1 / k) - 1 + eta) / (1 + eta)
        en = np.zeros(N + 1); en[N] = 1
        out = Vt.T @ (pv * (Vt @ en)); xt = out[:N]
        ps = xt @ xt
        return ps, np.sqrt(max(0.0, 1 - (xt @ self.x)**2 / ps)), 2 * l


def first_T(run, eps, T0=1.0):
    """The least T on a grid of ratio 1.04 from which the error stays at most eps up to 1.3 T: a coarse search by the
    factor 1.3 for the first T with the error at most eps, then the grid from T/1.69 upwards, evaluated as needed."""
    T = T0
    while run(T) > eps: T *= 1.3
    grid = T / 1.69 * 1.04**np.arange(0, 60)
    ok = {}
    for i, t in enumerate(grid):
        j = i
        while j < len(grid) and grid[j] <= 1.3 * t:
            if j not in ok: ok[j] = run(grid[j]) <= eps
            if not ok[j]: break
            j += 1
        else:
            return t
    raise RuntimeError("no stable T on the grid")


def mintime(P, Pd, eps, starts):
    """QAOA of depth Pd: the least total time sum(beta + gamma) with the error at most eps among the starts and the
    points that SLSQP reaches from them."""
    best = None
    for th0 in starts:
        if P.err(P.qaoa(th0[:Pd], th0[Pd:])) <= eps and (best is None or th0.sum() < best.sum()): best = th0
        cons = {"type": "ineq", "fun": lambda th: eps**2 - (1 - abs(P.X @ P.qaoa(th[:Pd], th[Pd:]))**2)}
        r = minimize(lambda th: th.sum(), th0, jac=lambda th: np.ones_like(th), method="SLSQP", constraints=[cons],
                     bounds=[(0, None)] * (2 * Pd), options={"maxiter": 1000, "ftol": 1e-12})
        if P.err(P.qaoa(r.x[:Pd], r.x[Pd:])) <= eps * 1.001 and (best is None or r.x.sum() < best.sum()):
            best = r.x
    return best


def qaoa_cost(P, eps, depths=(8, 16, 24)):
    """The least total time found: SLSQP from eight discretised AQC(1.5) schedules and from the minimiser of <H1^2>
    found by BFGS from the schedule with T = 2 kappa, if its angles are nonnegative, at each depth."""
    f = P.sched(1.5); best = None; H1sq = P.H1 @ P.H1
    for Pd in depths:
        starts = [np.concatenate(P.trotter(f, T, Pd)) for T in np.geomspace(2, 4 * P.kappa + 10, 8)]
        obj = lambda th: (lambda ps: (ps.conj() @ H1sq @ ps).real)(P.qaoa(th[:Pd], th[Pd:]))
        xb = minimize(obj, np.concatenate(P.trotter(f, 2 * P.kappa, Pd)), method="BFGS", options={"gtol": 1e-10}).x
        if (xb >= 0).all(): starts.append(xb)
        th = mintime(P, Pd, eps, starts)
        if th is not None and (best is None or th.sum() < best[0]): best = (th.sum(), Pd, th)
    return best


def rm_cost(P, eps):
    """The least number q of steps of the randomization method with the error at most eps, and its time."""
    lo, hi = 1, 2
    while P.rm(hi)[0] > eps: lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if P.rm(mid)[0] <= eps: hi = mid
        else: lo = mid
    d, T, fj = P.rm(hi)
    return hi, T, fj


def walk_T(P, eps):
    f = P.sched(1.5)
    return int(np.ceil(first_T(lambda T: P.walk_err(P.walk(f, int(np.ceil(T)))[0])[0], eps, 2.0)))


def dam_cost(P, eps):
    """The walk to the error delta (robustly, as walk_T), then the filter of degree 2l with l from the bound
    2 exp(-2 l / kappa) <= eps sqrt(1 - delta^2) / delta, or no filter if delta = eps (tried for eps >= 0.01 only);
    the least expected number of queries (T_w + 2l)/p over the values of delta tried."""
    f = P.sched(1.5); best = None
    for delta in sorted(set(([eps] if eps >= 0.01 else []) + [d for d in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02) if d > eps])):
        Tw = walk_T(P, delta); Psi = P.walk(f, Tw)[0]
        if delta == eps:
            cand = (Tw, 0, 1.0, float(Tw), P.walk_err(Psi)[0], delta)
        else:
            l = int(np.ceil(P.kappa * np.log(2 * delta / (eps * np.sqrt(1 - delta**2))) / 2))
            p, d = P.filter(Psi, l)
            cand = (Tw, l, p, (Tw + 2 * l) / p, d, delta)
        assert cand[4] <= eps
        if best is None or cand[3] < best[3]: best = cand
    return best


def kr_cost(P, eps):
    ps, d, q = P.kr(P.normx, eps / np.sqrt(2))
    assert d <= eps
    return q / ps, ps, q


def cg_products(kappa, eps, n=10):
    """Conjugate gradients on the same family with n qubits, in the eigenbasis: products with A until D <= eps."""
    M = 2**n; lam = kappa ** (-np.arange(M) / (M - 1)); bh = np.ones(M) / np.sqrt(M)
    x = bh / lam; x /= np.linalg.norm(x)
    xk = np.zeros(M); r = bh.copy(); p = r.copy(); rr = r @ r
    for k in range(1, 5000):
        Ap = lam * p; a = rr / (p @ Ap); xk = xk + a * p; r = r - a * Ap
        if np.sqrt(max(0.0, 1 - (xk @ x)**2 / (xk @ xk))) <= eps: return k
        rn = r @ r; p = r + rn / rr * p; rr = rn
    return None


if __name__ == "__main__":
    import time
    t_start = time.time()
    P10 = Path(10.0)
    ev = np.linalg.eigvalsh(P10.A)
    fs = np.linspace(0, 1, 2001); xs = np.array([P10.null(f)[:N] for f in fs])
    Lpath = np.sum(np.linalg.norm(np.diff(xs, axis=0), axis=1))
    print(f"the example, kappa = 10: the eigenvalues of A {', '.join(f'{e:.4f}' for e in ev)}; <b|x> = {P10.b @ P10.x:.4f}, "
          f"so that D(b, x) = {np.sqrt(1 - (P10.b @ P10.x)**2):.4f}; |x| = {P10.normx:.4f}; the gap of H1 is "
          f"{P10.gap(1.0):.4f} (bound 1/kappa = 0.1); the path length is {Lpath:.4f} (bound ln kappa = {np.log(10):.4f})")
    assert abs(np.linalg.cond(P10.A) - 10) < 1e-9 and abs(np.linalg.norm(P10.A, 2) - 1) < 1e-12
    for f in np.linspace(0, 1, 11): assert P10.gap(f) >= P10.gapbound(f) - 1e-12
    # the Ising example of code/ch12_figures.py, n = 3, J = 0.1: |x> against |+++>, and the gap of H1 with |b> = |000>
    X1, Z1 = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
    def op(o, j): return np.kron(np.kron(np.eye(2**j), o), np.eye(2**(n - 1 - j)))
    Hi = sum(op(X1, j) for j in range(n)) + 0.1 * sum(op(Z1, j) @ op(Z1, j + 1) for j in range(n - 1))
    evi = np.linalg.eigvalsh(Hi)
    for k_ in (10.0, 100.0):
        eta = (evi[-1] - k_ * evi[0]) / (k_ - 1); Ai = (Hi + eta * np.eye(N)) / (evi[-1] + eta)
        plus = np.ones(N) / np.sqrt(N); xp = np.linalg.solve(Ai, plus); xp /= np.linalg.norm(xp)
        b0 = np.zeros(N); b0[0] = 1
        g1 = np.sort(np.linalg.svd((np.eye(N) - np.outer(b0, b0)) @ Ai, compute_uv=False))[1]
        print(f"  the Ising example, kappa = {k_:.0f}: with |+++>, <b|x> = {plus @ xp:.4f} and D(b, x) = "
              f"{np.sqrt(1 - (plus @ xp)**2):.4f}; with |000>, the gap of H1 is {g1:.4f}, against 1/kappa = {1 / k_:.3f}")
    kg = []
    for k_ in (2, 4, 8, 16, 32, 64, 128, 256):
        Pk = Path(float(k_)); kg.append(k_ * Pk.gap(1.0))
    print(f"  kappa times the gap of H1, kappa = 2, 4, ..., 256: {', '.join(f'{v:.3f}' for v in kg)}")
    print(f"  the arc from b to x: arccos <b|x> = {np.arccos(P10.b @ P10.x):.4f}")
    # the LCU of A: Pauli X-strings, A = sum_S c_S X^S
    c = np.array([np.trace(np.kron(np.kron(*[np.array([[0, 1], [1, 0]]) if (S >> (2 - j)) & 1 else np.eye(2) for j in range(2)]),
                                   np.array([[0, 1], [1, 0]]) if S & 1 else np.eye(2)) @ P10.A) / N for S in range(N)])
    print(f"  A = sum over the 8 strings of X and 1 with the coefficients {', '.join(f'{x:.4f}' for x in c)}")

    # ------------------------------------------------------------------- the gap along the path
    fg = np.linspace(0, 1, 201)
    with open(f"{OUT}/ad_gap.dat", "w") as fh:
        fh.write("f gap bound\n")
        for f in fg: fh.write(f"{f:.4f} {P10.gap(f):.6f} {P10.gapbound(f):.6f}\n")
    print(f"  the gap of H(f): {P10.gap(0):.4f} at f = 0, {P10.gap(0.5):.4f} at f = 1/2, {P10.gap(0.9):.4f} at f = 0.9, "
          f"{P10.gap(1):.4f} at f = 1; the bound 1 - f + f/kappa: 1, 0.55, 0.19, 0.1")
    # the walk normalisation: Ht = H/alpha stays below 1 in norm
    nh = max(np.abs(np.linalg.eigvalsh(P10.H(f) / np.sqrt(2 * ((1 - f)**2 + f**2)))).max() for f in fg)
    print(f"  max over f of |H(f)/alpha(f)| = {nh:.4f}")

    # ------------------------------------------------------------------- errors along the path, at the same time T
    Tc = 400
    tracks = {}
    for kind in ("vanilla", 1.5, "exp"):
        tr = []; psi = P10.evolve(P10.sched(kind), Tc, track=tr); tracks[kind] = tr
        print(f"  along the path, T = {Tc}, {kind}: the final error {P10.err(psi):.2e}, the largest {max(e for _, e in tr):.3f} "
              f"at s = {max(tr, key=lambda r: r[1])[0]:.2f}")
        a_ = np.array(tr)
        print(f"    at s = {a_[np.argmin(np.abs(a_[:, 0] - 0.1)), 0]:.3f}: {a_[np.argmin(np.abs(a_[:, 0] - 0.1)), 1]:.4f}; "
              f"for s >= 0.05 between {a_[a_[:, 0] >= 0.05, 1].min():.4f} and {a_[a_[:, 0] >= 0.05, 1].max():.4f}")
    Psi, trw = P10.walk(P10.sched(1.5), Tc, track=True); tracks["walk"] = trw
    print(f"  the walk, {Tc} steps: the final error {P10.walk_err(Psi)[0]:.2e}, the largest {max(e for _, e in trw):.3f}")
    with open(f"{OUT}/ad_err.dat", "w") as fh:
        fh.write("s van p15 exp walk\n")
        for i in range(min(len(v) for v in tracks.values())):
            fh.write(f"{tracks['vanilla'][i][0]:.4f} " + " ".join(f"{max(tracks[k][i][1], 1e-7):.4e}" for k in ("vanilla", 1.5, "exp", "walk")) + "\n")

    # ------------------------------------------------------------------- QAOA from the discretised schedule
    Pd = 8; f15 = P10.sched(1.5); H1sq = P10.H1 @ P10.H1
    obj = lambda th: (lambda ps: (ps.conj() @ H1sq @ ps).real)(P10.qaoa(th[:Pd], th[Pd:]))
    T0 = 20.0
    th0 = np.concatenate(P10.trotter(f15, T0, Pd))
    r = minimize(obj, th0, method="BFGS", options={"gtol": 1e-10})
    e0, e1 = P10.err(P10.qaoa(th0[:Pd], th0[Pd:])), P10.err(P10.qaoa(r.x[:Pd], r.x[Pd:]))
    print(f"QAOA, depth {Pd}, from the discretised AQC(1.5) schedule with T = {T0:.0f}: the error {e0:.4f} and "
          f"<H1^2> = {obj(th0):.2e}; after {r.nit} iterations of BFGS on <H1^2>: the error {e1:.1e}, <H1^2> = {r.fun:.1e}, "
          f"the total time {np.abs(r.x).sum():.2f}")
    print(f"  the angles: beta {np.round(r.x[:Pd], 3)}, gamma {np.round(r.x[Pd:], 3)}; "
          f"f_k = gamma/(beta + gamma) = {np.round(r.x[Pd:] / (r.x[:Pd] + r.x[Pd:]), 3)}")
    for Tx in (10.0, 15.0, 30.0, 40.0):
        thx = np.concatenate(P10.trotter(f15, Tx, Pd)); rx = minimize(obj, thx, method="BFGS", options={"gtol": 1e-10})
        print(f"  from T = {Tx:.0f}: the error {P10.err(P10.qaoa(rx.x[:Pd], rx.x[Pd:])):.1e}, the largest change of "
              f"beta_2..P, gamma_1..P-1 against the start from T = 20: "
              f"{max(np.abs(rx.x[1:Pd] - r.x[1:Pd]).max(), np.abs(rx.x[Pd:-1] - r.x[Pd:-1]).max()):.1e}")
    with open(f"{OUT}/ad_qaoa.dat", "w") as fh:
        fh.write("k beta0 gamma0 beta gamma f0 f\n")
        for k in range(Pd):
            fh.write(f"{k + 1} {th0[k]:.5f} {th0[Pd + k]:.5f} {r.x[k]:.5f} {r.x[Pd + k]:.5f} "
                     f"{th0[Pd + k] / (th0[k] + th0[Pd + k]):.5f} {r.x[Pd + k] / (r.x[k] + r.x[Pd + k]):.5f}\n")
    fq = r.x[Pd:] / (r.x[:Pd] + r.x[Pd:])

    # ------------------------------------------------------------------- the eigenphases of the walk
    with open(f"{OUT}/ad_circle.dat", "w") as fh:
        fh.write("s phase lam\n")
        for s in (0.0, 0.5, 1.0):
            fs_ = f15(s); al = np.sqrt(2 * ((1 - fs_)**2 + fs_**2)); w = np.linalg.eigvalsh(P10.H(fs_) / al)
            for lam in w:
                for sg in (1, -1): fh.write(f"{s:.2f} {sg * np.arccos(np.clip(lam, -1, 1)):.5f} {lam:.5f}\n")
            g = np.sort(np.abs(w))[2]
            print(f"  the walk at s = {s}: f = {fs_:.4f}, alpha = {al:.4f}, the gap of H/alpha {g:.4f}, on the circle "
                  f"arcsin = {np.arcsin(g):.4f} rad = {np.degrees(np.arcsin(g)):.2f} degrees")

    # ------------------------------------------------------------------- the filter
    xg = np.linspace(-1, 1, 801)
    with open(f"{OUT}/ad_filter.dat", "w") as fh:
        fh.write("x R10 R30\n")
        for x_ in xg: fh.write(f"{x_:.4f} {filt(10, x_, 0.1):.6f} {filt(30, x_, 0.1):.6f}\n")
    with open(f"{OUT}/ad_filter_ev.dat", "w") as fh:
        fh.write("lam\n")
        for lam in P10.w1: fh.write(f"{lam:.5f}\n")
    for l in (10, 30):
        m = np.abs(xg) >= 0.1
        print(f"  the filter, l = {l}: max |R| for |x| >= 0.1 is {np.abs(filt(l, xg[m], 0.1)).max():.4f}, "
              f"the bound 2 exp(-2 l Delta) = {2 * np.exp(-2 * l * 0.1):.4f}")
    print(f"  the eigenvalues of H1: {np.round(np.sort(P10.w1), 4)}")

    # ------------------------------------------------------------------- kernel reflection: success against t/|x|
    with open(f"{OUT}/ad_kr.dat", "w") as fh:
        fh.write("r kr theory kp\n")
        for rr in np.geomspace(1 / 16, 16, 81):
            t = rr * P10.normx
            if not (1 <= t <= 10): continue
            ps, d, q = P10.kr(t, 0.01 / np.sqrt(2))
            th = np.arctan(P10.normx / t)
            fh.write(f"{rr:.5f} {ps:.5f} {np.sin(2 * th)**2:.5f} {np.cos(th)**2:.5f}\n")
    for rr in (1.0, 2.0, 0.5):
        ps, d, q = P10.kr(rr * P10.normx, 0.01 / np.sqrt(2)); th = np.arctan(1 / rr)
        print(f"  kernel reflection, t = {rr} |x|: theta_t = {np.degrees(th):.2f} degrees, sin^2(2 theta) = {np.sin(2 * th)**2:.4f}, "
              f"the success probability {ps:.4f}, the error {d:.4f}, {q} queries")

    # ------------------------------------------------------------------- the costs against kappa, eps = 0.1
    eps = 0.1
    kappas = [2, 4, 8, 16, 32, 64, 128]
    rows = []
    ticks = None
    for kap in kappas:
        P = Path(float(kap)); t0 = time.time()
        Tv = first_T(lambda T: P.err(P.evolve(P.sched("vanilla"), T)), eps) if kap <= 64 else np.nan
        Tp = first_T(lambda T: P.err(P.evolve(P.sched(1.5), T)), eps)
        Te = first_T(lambda T: P.err(P.evolve(P.sched("exp"), T)), eps)
        q, Tr, fj = rm_cost(P, eps)
        qa = qaoa_cost(P, eps)
        Tw = walk_T(P, eps)
        dam = dam_cost(P, eps)
        kq, kps, kl = kr_cost(P, eps)
        cgk = cg_products(kap, eps)
        rows.append((kap, Tv, Tp, Te, Tr, qa[0], Tw, dam[3], kq, cgk, q, qa[1]))
        print(f"kappa = {kap}: to the error {eps}: vanilla T = {Tv:.1f}, AQC(1.5) T = {Tp:.1f}, AQC(exp) T = {Te:.1f}, "
              f"randomization q = {q}, T = {Tr:.1f}; QAOA T = {qa[0]:.2f} (depth {qa[1]}); walk {Tw} steps; walk to {dam[5]} and filter "
              f"{dam[0]} + 2 x {dam[1]}, success {dam[2]:.3f}, expected {dam[3]:.1f}; kernel reflection {kl} queries, success "
              f"{kps:.3f}, expected {kq:.1f}; conjugate gradients (n = 10) {cgk}  [{time.time() - t0:.0f}s]", flush=True)
    with open(f"{OUT}/ad_kappa.dat", "w") as fh:
        fh.write("kappa van p15 exp rm qaoa walk dam kr cg\n")
        for r_ in rows: fh.write(" ".join("nan" if (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}" for v in r_[:10]) + "\n")
    R = np.array([r_[:10] for r_ in rows], dtype=float)
    for j, nm in enumerate(["vanilla", "AQC(1.5)", "AQC(exp)", "randomization", "QAOA", "walk", "walk+filter", "kernel refl."], start=1):
        m = ~np.isnan(R[:, j]) & (R[:, 0] >= 8)
        sl = np.polyfit(np.log(R[m, 0]), np.log(R[m, j]), 1)[0]
        print(f"  slope against kappa (kappa >= 8), {nm}: {sl:.2f}; cost/kappa at kappa = 128: {R[-1, j] / 128:.2f}")

    # ------------------------------------------------------------------- the costs against eps, kappa = 10
    erows = []
    for e in (0.1, 0.03, 0.01, 0.003, 0.001):
        t0 = time.time()
        Tp = first_T(lambda T: P10.err(P10.evolve(P10.sched(1.5), T)), e)
        Te = first_T(lambda T: P10.err(P10.evolve(P10.sched("exp"), T)), e)
        q, Tr, _ = rm_cost(P10, e)
        qa = qaoa_cost(P10, e, depths=(8, 16))
        dam = dam_cost(P10, e)
        kq, kps, kl = kr_cost(P10, e)
        erows.append((1 / e, Tp, Te, Tr, qa[0] if qa else np.nan, dam[3], kq))
        print(f"eps = {e}: AQC(1.5) T = {Tp:.1f}, AQC(exp) T = {Te:.1f}, randomization T = {Tr:.1f} (q = {q}), QAOA "
              f"{'%.2f' % qa[0] if qa else 'none'}, walk to {dam[5]} and filter {dam[0]} + 2 x {dam[1]} -> {dam[3]:.1f}, kernel reflection "
              f"{kq:.1f}  [{time.time() - t0:.0f}s]", flush=True)
    for e in (1e-4, 1e-5, 1e-6):
        dam = dam_cost(P10, e); kq, kps, kl = kr_cost(P10, e)
        erows.append((1 / e, np.nan, np.nan, np.nan, np.nan, dam[3], kq))
        print(f"eps = {e}: walk to {dam[5]} and filter {dam[0]} + 2 x {dam[1]} -> {dam[3]:.1f}, kernel reflection {kq:.1f}")
    with open(f"{OUT}/ad_eps.dat", "w") as fh:
        fh.write("inveps p15 exp rm qaoa dam kr\n")
        for r_ in erows: fh.write(" ".join("nan" if np.isnan(v) else f"{v:.4f}" for v in r_) + "\n")

    # ------------------------------------------------------------------- the discretisation points, kappa = 10, eps = 0.01
    q, Tr, fj = rm_cost(P10, 0.01)
    Tw = walk_T(P10, 0.01)
    fw = f15(np.arange(Tw) / Tw)
    ftr = f15((np.arange(Pd) + 0.5) / Pd)
    with open(f"{OUT}/ad_ticks.dat", "w") as fh:
        fh.write("row f\n")
        for f in fj: fh.write(f"1 {f:.5f}\n")
        for f in fw: fh.write(f"2 {f:.5f}\n")
        for f in ftr: fh.write(f"3 {f:.5f}\n")
        for f in fq: fh.write(f"4 {f:.5f}\n")
    print(f"the points at kappa = 10, eps = 0.01: randomization q = {q} (half of them beyond f = {np.median(fj):.3f}), "
          f"the walk {Tw} steps (half beyond f = {np.median(fw):.3f}), the discretised AQC(1.5) with {Pd} layers "
          f"{np.round(ftr, 3)}, the optimised QAOA {np.round(fq, 3)}")
    print(f"total {time.time() - t_start:.0f}s")
