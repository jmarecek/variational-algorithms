"""Numerical data for the last section of Lecture 13: a portfolio driven by a nonlinear stochastic process.

Three factors X = (X1, X2, X3) follow the stochastic Euler top, the simplest SDE of the class treated by Bravyi, Byrne,
Zayats and Zhuk (arXiv:2606.08349, arXiv:2612.04638):
    dX = (-lam X + f(X)) dt + sqrt(q) dW,    f(x) = g (a1 x2 x3, a2 x3 x1, a3 x1 x2),    a1 + a2 + a3 = 0,
with a = (-2, 1, 1), g = 1, lam = 1 and q = 2. The drift preserves the norm (x . f(x) = 0) and the volume (div f = 0),
so the standard Gaussian, of variance p = q / (2 lam) = 1, is stationary. The initial condition is X(0) = x + z with
z ~ N(0, p I), as in the papers, and x = (s a0, 0, 0) with a0 = 2 and s = +1 or -1, so that sum_i x_i^2 / p_i = 4.
Euler-Maruyama with the step 1e-3, 200000 paths, the horizon T = 0.4, generator seed 2061.

Writes, into figures/ch13/:
  sde_cloud_pos.dat, sde_cloud_neg.dat   1500 samples of (X2(T), X3(T)) for s = +1 and s = -1
  sde_ell_pos.dat, sde_ell_neg.dat       the ellipses of two standard deviations of (X2(T), X3(T)), from all paths
  sde_corr.dat                           t and the correlation of X2(t), X3(t) for s = +1, s = -1 and x = 0
and prints the numbers quoted in the text: the covariances of X(T), the correlations, the minimum-variance portfolios
w = Sigma^{-1} 1 / (1^T Sigma^{-1} 1) and their variances, against the equal weights of the stationary covariance.
"""
import os
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "figures", "ch13")
os.makedirs(OUT, exist_ok=True)

LAM, Q, G = 1.0, 2.0, 1.0
A = np.array([-2.0, 1.0, 1.0])
A0, T, DT, M = 2.0, 0.4, 1e-3, 200_000
P = Q / (2 * LAM)


def drift(x):
    f = np.empty_like(x)
    f[:, 0] = G * A[0] * x[:, 1] * x[:, 2]
    f[:, 1] = G * A[1] * x[:, 2] * x[:, 0]
    f[:, 2] = G * A[2] * x[:, 0] * x[:, 1]
    return -LAM * x + f


def run(x0, rng, record=50):
    x = x0[None, :] + np.sqrt(P) * rng.standard_normal((M, 3))
    steps = int(round(T / DT))
    corr = [(0.0, np.corrcoef(x[:, 1], x[:, 2])[0, 1])]
    for k in range(1, steps + 1):
        x = x + drift(x) * DT + np.sqrt(Q * DT) * rng.standard_normal((M, 3))
        if k % record == 0 or k == steps:
            corr.append((k * DT, np.corrcoef(x[:, 1], x[:, 2])[0, 1]))
    return x, np.array(corr)


def ellipse(cov, k=2.0, n=121):
    w, v = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n)
    pts = (v @ np.diag(k * np.sqrt(w)) @ np.vstack([np.cos(t), np.sin(t)])).T
    return pts, w, v


def minvar(cov):
    one = np.ones(len(cov))
    y = np.linalg.solve(cov, one)
    w = y / y.sum()
    return w, w @ cov @ w


def main():
    rng = np.random.default_rng(2061)
    res = {}
    for name, x0 in (("pos", np.array([A0, 0, 0])), ("neg", np.array([-A0, 0, 0])), ("zero", np.zeros(3))):
        xT, corr = run(x0, rng)
        res[name] = (xT, corr)
    eq = np.ones(3) / 3
    print(f"exp(sum x_i^2/p_i) = {np.exp(A0**2 / P):.1f}")
    for name in ("pos", "neg", "zero"):
        xT, corr = res[name]
        mean = xT.mean(axis=0)
        cov = np.cov(xT.T)
        r23 = cov[1, 2] / np.sqrt(cov[1, 1] * cov[2, 2])
        w, vw = minvar(cov)
        print(f"[{name}] mean {np.round(mean, 3)}")
        print(f"[{name}] cov\n{np.round(cov, 3)}")
        print(f"[{name}] corr(X2,X3) = {r23:.3f}; minvar w = {np.round(w, 3)}, variance {vw:.3f}; "
              f"equal weights variance {eq @ cov @ eq:.3f}")
        if name != "zero":
            c23 = cov[1:, 1:]
            pts, ev, v = ellipse(c23)
            print(f"[{name}] 2x2 eigenvalues {np.round(ev, 3)}, axes {np.round(v.T, 3)}")
            np.savetxt(os.path.join(OUT, f"sde_ell_{name}.dat"), pts, header="x2 x3", comments="", fmt="%.4f")
            np.savetxt(os.path.join(OUT, f"sde_cloud_{name}.dat"), xT[:1500, 1:], header="x2 x3", comments="",
                       fmt="%.4f")
            # the two-asset minimum-variance portfolio of assets 2 and 3, and the long-run one (1/2, 1/2)
            w2, v2 = minvar(c23)
            e2 = np.array([0.5, 0.5])
            print(f"[{name}] assets 2, 3: minvar w = {np.round(w2, 3)}, variance {v2:.3f}; "
                  f"(1/2, 1/2) variance {e2 @ c23 @ e2:.3f}")
        # the stationary covariance is the identity: the long-run Markowitz portfolio is (1/3, 1/3, 1/3)
    t = res["pos"][1][:, 0]
    np.savetxt(os.path.join(OUT, "sde_corr.dat"),
               np.column_stack([t, res["pos"][1][:, 1], res["neg"][1][:, 1], res["zero"][1][:, 1]]),
               header="t pos neg zero", comments="", fmt="%.4f")
    xz = res["zero"][0]
    print(f"[zero] check of stationarity: variances {np.round(xz.var(axis=0), 3)}")
    # a covariance estimated from a history that visits both states equally often: the pooled sample
    pooled = np.vstack([res["pos"][0], res["neg"][0]])
    cp = np.cov(pooled.T)
    wp, _ = minvar(cp)
    print(f"[pooled] corr(X2,X3) = {cp[1, 2] / np.sqrt(cp[1, 1] * cp[2, 2]):.3f}; minvar w = {np.round(wp, 3)}")
    for name in ("pos", "neg"):
        cov = np.cov(res[name][0].T)
        w, vw = minvar(cov)
        print(f"[pooled] in the state {name}: the pooled portfolio has the variance {wp @ cov @ wp:.3f}, "
              f"against {vw:.3f} for the minimum-variance portfolio of the state")


if __name__ == "__main__":
    main()
