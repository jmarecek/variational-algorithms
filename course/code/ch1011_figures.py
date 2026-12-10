"""Numerical data for the figures and the numbers quoted in the merged lecture on warm starts (ch1011_warmstart.tex)
that code/ch10_figures.py and code/ch11_figures.py do not compute: the Markowitz frontier of the six assets of the
worked portfolio, and the moves that carry its warm state to the optimal portfolio.

The worked portfolio is the first instance (seed 0) of the generator of code/ch11_figures.py, repeated here: the prices
of n = 6 assets follow geometric Brownian motions for 250 days, with drifts uniform in [-5%, 5%] and volatilities
uniform in [-20%, 20%], and mu and Sigma are the mean and the covariance of the daily returns, both times 250. With
B = 3, q = 2 and lambda = 3 the QUBO is f(x) = x^T A x + b^T x + a_0, A = q Sigma + lambda 1 1^T, b = -mu - 2 lambda B 1,
a_0 = lambda B^2, with the relaxed minimiser c* over [0, 1]^6 and the optimal string d*.

Conventions of the Bloch sphere: R_Y(theta)|0> has the Bloch vector n = (sin theta, 0, cos theta); the cost layer
exp(-i gamma H_C) multiplies |1> of qubit i by exp(-i gamma Delta_i(y)) relative to |0> when the other qubits hold the
bits y, with Delta_i(y) = f(x_i = 1, y) - f(x_i = 0, y), and so turns the qubit about z by -gamma Delta_i(y); the mixer
exp(-i beta H_M,i) = cos beta + i sin beta n.sigma turns it about n by -2 beta (right-handed).

Writes, into figures/ch1011/:
  frontier.dat  for each return r, the least risk sqrt(w^T Sigma w) of a portfolio w >= 0 with 1^T w = 1 and
                mu^T w = r, and whether it is efficient (r at least the return of the minimum-variance portfolio)
  assets.dat    the risk and the return of each of the six assets
  sel.dat       the risk and the return of the 20 portfolios of three assets with equal weights, and whether it is d*
  moves.dat     the arcs in the x-z cross-sections of the six Bloch spheres from the warm states of qubits 1, 5 and 6
                to the poles of their optimal bits
  bloch.dat     the projected curves of the Bloch sphere of qubit 5: the equator, the meridian in the x-z plane, the
                latitude of the warm state, the turn of the cost layer along it, the orbit of the mixer from the turned
                state, and the arc of the mixer from the turned state to |1>, each split into front and back
and prints the numbers quoted in the text.
"""
import os, itertools
import numpy as np
from scipy.optimize import minimize

OUT = "figures/ch1011"
os.makedirs(OUT, exist_ok=True)
n, Bud, q, lam, Nd = 6, 3, 2.0, 3.0, 250
X = np.array([[(s >> (n - 1 - i)) & 1 for i in range(n)] for s in range(2**n)], float)

def instance(seed):                                             # as in code/ch11_figures.py
    g = np.random.default_rng(seed)
    mu, sg = g.uniform(-0.05, 0.05, n), g.uniform(-0.2, 0.2, n)
    W = np.cumsum(g.normal(size=(Nd, n)), 0) / np.sqrt(Nd)
    k = np.arange(1, Nd + 1)[:, None]
    S = np.vstack([np.ones(n), np.exp((mu - sg**2 / 2) * k / Nd + sg * W)])
    r = S[1:] / S[:-1] - 1
    return Nd * r.mean(0), Nd * np.cov(r.T)

def relax(A, b):
    """The minimiser of x^T A x + b^T x over [0, 1]^n, A positive definite, by enumerating the active sets."""
    for st in itertools.product((2, 0, 1), repeat=n):
        st = np.array(st); F = st == 2; x = np.where(st == 1, 1.0, 0.0)
        if F.any():
            x[F] = np.linalg.solve(A[np.ix_(F, F)], -(b[F] / 2 + A[np.ix_(F, ~F)] @ x[~F]))
            if np.any(x[F] < -1e-12) or np.any(x[F] > 1 + 1e-12): continue
        gr = 2 * A @ x + b
        if np.all(gr[st == 0] >= -1e-10) and np.all(gr[st == 1] <= 1e-10):
            return np.clip(x, 0, 1)
    raise RuntimeError("no KKT point")

mu, Sig = instance(0)
A = q * Sig + lam * np.ones((n, n)); b = -mu - 2 * lam * Bud * np.ones(n); a0 = lam * Bud**2
fx = np.einsum("si,ij,sj->s", X, A, X) + X @ b + a0
c = relax(A, b)
iopt = int(np.argmin(fx)); d = X[iopt]; F0 = fx[iopt]
assert np.allclose(np.round(c, 3), [0.569, 1, 0, 0, 0.878, 0.546]) and np.allclose(d, [0, 1, 0, 0, 1, 1])
sig = np.sqrt(np.diag(Sig))

# --------------------------------------------------------------------------- the Markowitz frontier, long only
def simplex_qp(qq, r=None):
    """The minimiser of qq w^T Sigma w - mu^T w (qq > 0), or, if r is given, of w^T Sigma w subject to mu^T w = r,
    over w >= 0 with 1^T w = 1: the unique point that satisfies the KKT conditions, found by enumerating the sets
    of positive weights."""
    for k in range(1, n + 1):
        for F in itertools.combinations(range(n), k):
            F = list(F); Z = [j for j in range(n) if j not in F]
            if r is None:                                        # 2 qq Sigma_FF w_F - mu_F - nu 1 = 0, 1^T w_F = 1
                K = np.block([[2 * qq * Sig[np.ix_(F, F)], -np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
                rhs = np.concatenate([mu[F], [1.0]])
            else:                                                # 2 Sigma_FF w_F - nu 1 - kappa mu_F = 0
                K = np.block([[2 * Sig[np.ix_(F, F)], -np.ones((k, 1)), -mu[F][:, None]],
                              [np.ones((1, k)), np.zeros((1, 2))], [mu[F][None, :], np.zeros((1, 2))]])
                rhs = np.concatenate([np.zeros(k), [1.0, r]])
            sol, *_ = np.linalg.lstsq(K, rhs, rcond=None)
            if np.linalg.norm(K @ sol - rhs) > 1e-9: continue
            w = np.zeros(n); w[F] = sol[:k]
            if np.any(w < -1e-12): continue
            if r is None: gr = 2 * qq * Sig @ w - mu - sol[k]
            else: gr = 2 * Sig @ w - sol[k] - sol[k + 1] * mu
            if np.all(gr[Z] >= -1e-10): return np.clip(w, 0, None)
    raise RuntimeError("no KKT point")

def rr(w): return np.sqrt(w @ Sig @ w), mu @ w
# the minimum-variance portfolio: the minimiser of w^T Sigma w alone
wmv = None
for k in range(1, n + 1):
    for F in itertools.combinations(range(n), k):
        F = list(F); Z = [j for j in range(n) if j not in F]
        K = np.block([[2 * Sig[np.ix_(F, F)], -np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
        sol = np.linalg.solve(K, np.concatenate([np.zeros(k), [1.0]]))
        w = np.zeros(n); w[F] = sol[:k]
        if np.all(w >= -1e-12) and np.all((2 * Sig @ w - sol[k])[Z] >= -1e-10): wmv = np.clip(w, 0, None); break
    if wmv is not None: break
smv, rmv = rr(wmv)
rs = np.linspace(mu.min(), mu.max(), 401)
front = [(np.sqrt(w @ Sig @ w), r) for r in rs for w in [simplex_qp(None, r)]]
with open(f"{OUT}/frontier.dat", "w") as fh:
    fh.write("risk ret eff\n")
    for s_, r_ in front: fh.write(f"{s_:.5f} {r_:.5f} {int(r_ >= rmv - 1e-12)}\n")
with open(f"{OUT}/assets.dat", "w") as fh:
    fh.write("i risk ret\n")
    for i in range(n): fh.write(f"{i + 1} {sig[i]:.5f} {mu[i]:.5f}\n")
qw = q * Bud                                                     # the risk aversion of the fractions w = x / B
w6 = simplex_qp(qw)
sel = X[X.sum(1) == Bud]
gsel = np.array([qw * (x / Bud) @ Sig @ (x / Bud) - mu @ (x / Bud) for x in sel])
assert np.array_equal(sel[np.argmin(gsel)], d)                   # the same ranking as q x^T Sigma x - mu^T x
with open(f"{OUT}/sel.dat", "w") as fh:
    fh.write("risk ret opt\n")
    for x in sel:
        s_, r_ = rr(x / Bud); fh.write(f"{s_:.5f} {r_:.5f} {int(np.array_equal(x, d))}\n")
sd, rd = rr(d / Bud); s6, r6 = rr(w6)
gx = np.einsum("si,ij,sj->s", X, q * Sig, X) - X @ mu
Dflip = max(abs(gx[s ^ (1 << k)] - gx[s]) for s in range(2**n) for k in range(n))
print("Markowitz, the six assets of the worked portfolio, annualised:")
print(f"  risks sqrt(Sigma_ii) = ({', '.join(f'{x:.3f}' for x in sig)}), returns mu = ({', '.join(f'{x:.3f}' for x in mu)})")
C_ = Sig / np.outer(sig, sig)
print(f"  correlations between {C_[np.triu_indices(n, 1)].min():.3f} and {C_[np.triu_indices(n, 1)].max():.3f}")
print(f"  the minimum-variance portfolio w = ({', '.join(f'{x:.3f}' for x in wmv)}): risk {smv:.4f}, return {rmv:.4f}; "
      f"the least risky asset {np.argmin(sig) + 1}, risk {sig.min():.4f}")
print(f"  the frontier: returns from {mu.min():.3f} to {mu.max():.3f}; the efficient part from the risk {smv:.4f} to "
      f"{sig[np.argmax(mu)]:.4f} (asset {np.argmax(mu) + 1} alone)")
print(f"  risk aversion q B = {qw} for the fractions: the long-only optimum w = ({', '.join(f'{x:.3f}' for x in w6)}), "
      f"risk {s6:.4f}, return {r6:.4f}, objective {qw * w6 @ Sig @ w6 - mu @ w6:.4f}")
print(f"  d*/3: risk {sd:.4f}, return {rd:.4f}, objective {gsel.min():.4f} = (q d*^T Sigma d* - mu^T d*)/3 = "
      f"{(q * d @ Sig @ d - mu @ d) / Bud:.4f}; the weighted mean of its risks {sig @ d / Bud:.4f}")
print(f"  the largest change of g = q x^T Sigma x - mu^T x under the flip of one bit: Delta = {Dflip:.4f} < lambda = {lam}")
fr = np.array(front); eff = fr[:, 1] >= rmv - 1e-12
print(f"  on the frontier at the risk of d*/3 the return is {np.interp(sd, fr[eff, 0], fr[eff, 1]):.4f}; "
      f"the 20 selections: risks {min(rr(x / Bud)[0] for x in sel):.3f} to {max(rr(x / Bud)[0] for x in sel):.3f}")

# --------------------------------------------------------------------------- the moves of the warm state
th = 2 * np.arcsin(np.sqrt(c))
pd = np.prod(np.where(d == 1, c, 1 - c))
print("the warm state of the worked portfolio:")
print(f"  theta = ({', '.join(f'{np.degrees(t):.1f}' for t in th)}) degrees; the optimum has probability {pd:.4f} "
      f"= (1 - c_1) c_5 c_6")
def rot(v, axis, a):
    axis = axis / np.linalg.norm(axis)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (axis @ v) * (1 - np.cos(a))
def Delta(i, y):
    x1, x0 = y.copy(), y.copy(); x1[i], x0[i] = 1, 0
    f_ = lambda x: x @ A @ x + b @ x + a0
    return f_(x1) - f_(x0)
moves = {}
for i in (0, 4, 5):
    tgt = np.array([0, 0, 1.0]) if d[i] == 0 else np.array([0, 0, -1.0])
    cc = c[i] if d[i] == 1 else 1 - c[i]                         # the probability of the right bit
    phi = np.arccos(1 - 1 / (2 * cc))                            # the turn after which the orbit meets the pole
    nv = np.array([np.sin(th[i]), 0, np.cos(th[i])])
    p1 = np.array([np.sin(th[i]) * np.cos(phi), np.sin(th[i]) * np.sin(phi), np.cos(th[i])])
    rho = np.arccos(np.clip(p1 @ nv, -1, 1))
    u1, u2 = p1 - (p1 @ nv) * nv, tgt - (tgt @ nv) * nv           # the right-handed angle about n from p1 to the pole
    al = np.arctan2(nv @ np.cross(u1, u2), u1 @ u2)
    assert np.allclose(rot(p1, nv, al), tgt, atol=1e-9)
    beta = (-al / 2) % np.pi                                     # the mixer turns by -2 beta
    De = Delta(i, d.copy())
    gam = -phi / De                                              # -gamma Delta = phi
    moves[i] = dict(phi=phi, rho=rho, al=al, beta=beta, De=De, gam=gam, p1=p1, nv=nv, tgt=tgt)
    print(f"  qubit {i + 1}: c = {c[i]:.3f}, theta = {np.degrees(th[i]):.1f}, to |{int(d[i])}>: a move of "
          f"{np.degrees(th[i] if d[i] == 0 else np.pi - th[i]):.1f} degrees; the turn about z phi = {phi:.4f} "
          f"({np.degrees(phi):.1f} deg) gives rho = {np.degrees(rho):.1f} deg; then the mixer turns by {np.degrees(al):.1f} "
          f"deg about n, beta = {beta:.4f}; Delta_i at d* = {De:.4f}, so gamma = {gam:.4f}")
for cc in (0.25, 0.5, 0.75):
    print(f"  c = {cc}: to |1> the turn arccos(1 - 1/(2c)) = {np.arccos(np.clip(1 - 1 / (2 * cc), -1, 1)):.4f}")
with open(f"{OUT}/moves.dat", "w") as fh:
    s_ = np.linspace(0, 1, 41)
    cols = {}
    for i in (0, 4, 5):
        t_end = 0.0 if d[i] == 0 else np.pi
        tt = th[i] + (t_end - th[i]) * s_
        cols[f"m{i + 1}x"], cols[f"m{i + 1}z"] = 2.7 * i + np.sin(tt), np.cos(tt)
    fh.write(" ".join(cols) + "\n")
    for j in range(len(s_)): fh.write(" ".join(f"{cols[k_][j]:.4f}" for k_ in cols) + "\n")

# the circuit of depth one on the worked portfolio, eps = 0, as in code/ch11_figures.py
def state(betas, gammas, thv=th):
    psi = np.ones(1)
    for t in thv: psi = np.kron(psi, [np.cos(t / 2), np.sin(t / 2)])
    psi = psi.astype(complex)
    for be, ga in zip(betas, gammas):
        psi = psi * np.exp(-1j * ga * fx)
        P = psi.reshape((2,) * n)
        for i, t in enumerate(thv):
            U = np.cos(be) * np.eye(2) + 1j * np.sin(be) * np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])
            P = np.moveaxis(np.tensordot(U, P, axes=([1], [i])), 0, i)
        psi = P.reshape(-1)
    return psi
def evaluate(x):
    pr = np.abs(state(x[:1], x[1:]))**2
    return pr @ fx - F0, pr[iopt]
Bg, Gg = np.linspace(0, np.pi, 61, endpoint=False), np.linspace(-np.pi / 3, np.pi / 3, 121)
L = np.array([[evaluate(np.array([be, ga]))[0] for ga in Gg] for be in Bg])
best = None
for ij in np.argsort(L, axis=None)[:5]:
    i, j = np.unravel_index(ij, L.shape)
    r = minimize(lambda x: evaluate(x)[0], np.array([Bg[i], Gg[j]]), method="Nelder-Mead",
                 options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 2000})
    if best is None or r.fun < best.fun: best = r
bb, gb = best.x
e1, p1b = evaluate(best.x)
pr = np.abs(state([bb], [gb]))**2
marg = [pr @ (X[:, i] == d[i]) for i in range(n)]
print(f"  the best depth-one angles beta = {bb % np.pi:.4f}, gamma = {gb:.4f}: F - F* = {e1:.4f}, the optimum with "
      f"probability {p1b:.4f}; qubits 1, 5, 6 read their optimal bits with probabilities "
      f"{marg[0]:.3f}, {marg[4]:.3f}, {marg[5]:.3f}")
feas = X.sum(1) == Bud
p0 = np.abs(state([0.0], [0.0]))**2
def bloch_red(psi, k):
    """The Bloch vector of the reduced state of qubit k: rho = (1 + r.sigma)/2, rho_01 = (r_x - i r_y)/2."""
    P = np.moveaxis(psi.reshape((2,) * n), k, 0).reshape(2, -1)
    rho_ = P @ P.conj().T
    return np.array([2 * rho_[0, 1].real, -2 * rho_[0, 1].imag, (rho_[0, 0] - rho_[1, 1]).real])
print(f"  the budget is met with probability {p0[feas].sum():.4f} in the warm state and {pr[feas].sum():.4f} at the best "
      f"angles; the reduced Bloch vectors of qubits 1, 5, 6 there have the lengths "
      f"{', '.join(f'{np.linalg.norm(bloch_red(state([bb], [gb]), k)):.3f}' for k in (0, 4, 5))}")
for y1, y6 in itertools.product((0, 1), repeat=2):
    y = d.copy(); y[0], y[5] = y1, y6
    print(f"  qubit 5, the other qubits holding x_1 = {y1}, x_6 = {y6} (k = {int(y.sum() - y[4])} other assets): "
          f"Delta_5 = {Delta(4, y):.4f}, probability {(c[0] if y1 else 1 - c[0]) * (c[5] if y6 else 1 - c[5]):.4f}")
for i in (0, 4, 5):
    m = moves[i]
    pe = np.abs(state([m['beta']], [m['gam']]))**2
    print(f"  at the angles of qubit {i + 1}, beta = {m['beta']:.4f}, gamma = {m['gam']:.4f}: the optimum with "
          f"probability {pe[iopt]:.4f}; qubits 1, 5, 6 read their bits with "
          f"{', '.join(f'{pe @ (X[:, k] == d[k]):.3f}' for k in (0, 4, 5))}")

# the Bloch sphere of qubit 5, orthographic, azimuth 30 degrees and elevation -15 degrees (from below, so that the warm
# state, the turned state and |1> are in front)
az, el = np.radians(30), np.radians(-15)
dv = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
eu = np.array([-np.sin(az), np.cos(az), 0.0])
ev = np.cross(dv, eu)
def proj(p): p = np.atleast_2d(p); return p @ eu, p @ ev, p @ dv
def split(pts):
    u, v, w = proj(pts)
    return np.where(w >= 0, u, np.nan), np.where(w >= 0, v, np.nan), np.where(w < 0, u, np.nan), np.where(w < 0, v, np.nan)
m = moves[4]; thq = th[4]
t = np.linspace(0, 2 * np.pi, 361); s_ = np.linspace(0, 1, 361)
curves = {"eq": np.stack([np.cos(t), np.sin(t), 0 * t], 1),
          "mer": np.stack([np.sin(t), 0 * t, np.cos(t)], 1),
          "lat": np.stack([np.sin(thq) * np.cos(t), np.sin(thq) * np.sin(t), np.cos(thq) + 0 * t], 1),
          "turn": np.stack([np.sin(thq) * np.cos(m['phi'] * s_), np.sin(thq) * np.sin(m['phi'] * s_), np.cos(thq) + 0 * s_], 1),
          "orb": np.array([rot(m['p1'], m['nv'], a) for a in t]),
          "mix": np.array([rot(m['p1'], m['nv'], m['al'] * a) for a in s_])}
with open(f"{OUT}/bloch.dat", "w") as fh:
    cols = []
    for k_ in curves: cols += [f"{k_}fu", f"{k_}fv", f"{k_}bu", f"{k_}bv"]
    fh.write(" ".join(cols) + "\n")
    data = [split(curves[k_]) for k_ in curves]
    for j in range(len(t)):
        fh.write(" ".join("nan" if np.isnan(a[j]) else f"{a[j]:.5f}" for d4 in data for a in d4) + "\n")
for k_, p_ in {"warm": m['nv'], "anti": -m['nv'], "p1": m['p1'], "one": [0, 0, -1.0], "zero": [0, 0, 1.0],
               "hgt": [0, 0, np.cos(thq)], "axisout": 1.25 * m['nv']}.items():
    u, v, w = proj(np.array(p_, float))
    print(f"  bloch point {k_}: ({u[0]:.5f}, {v[0]:.5f}), depth {w[0]:.3f}")
