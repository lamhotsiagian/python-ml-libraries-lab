"""Chapter 6 (SciPy) -- executes every listing printed in the chapter."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import constants, integrate, interpolate, linalg, optimize, signal, stats

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
BRONZE, DEEP, ROSE, TEAL, SAND, INK, GREY = (
    "#9C6239", "#6B3F22", "#9A5A5E", "#4E7C6B", "#C7A890", "#2A1E18", "#6E6259")
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": GREY, "ytick.color": GREY,
                     "grid.color": "#E0D5C9", "legend.frameon": False,
                     "savefig.dpi": 200, "figure.facecolor": "white"})

def sep(t): print("\n===== " + t + " =====")

sep("1. constants")
print("c    =", constants.c, "m/s")
print("h    =", constants.h, "J s")
print("g    =", constants.g, "m/s^2")
print("eV   =", constants.eV, "J")
print("mile =", constants.mile, "m ; day =", constants.day, "s")

sep("2. optimisation: unconstrained")
def rosenbrock(v):
    x, y = v
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

for method in ("Nelder-Mead", "Powell", "BFGS", "L-BFGS-B"):
    res = optimize.minimize(rosenbrock, x0=[-1.2, 1.0], method=method)
    print(f"{method:<12} x={np.round(res.x, 5)}  f={res.fun:.3e}  "
          f"nfev={res.nfev:<5} success={res.success}")

def rosen_grad(v):
    x, y = v
    return np.array([-2 * (1 - x) - 400 * x * (y - x ** 2), 200 * (y - x ** 2)])

res = optimize.minimize(rosenbrock, [-1.2, 1.0], jac=rosen_grad, method="BFGS")
print(f"BFGS + analytic gradient  x={np.round(res.x, 6)}  nfev={res.nfev}  njev={res.njev}")

sep("3. optimisation: constrained portfolio")
rng = np.random.default_rng(7)
n_assets = 5
mu = np.array([0.06, 0.10, 0.12, 0.08, 0.15])
A = rng.standard_normal((n_assets, n_assets))
cov = (A @ A.T) / 20 + np.eye(n_assets) * 0.01
print("expected returns:", mu)
print("cov diag        :", np.diag(cov).round(4))

def portfolio_variance(w):
    return float(w @ cov @ w)

constraints = [
    {"type": "eq", "fun": lambda w: w.sum() - 1.0},          # fully invested
    {"type": "ineq", "fun": lambda w: w @ mu - 0.10},        # >= 10% return
]
bounds = [(0.0, 0.6)] * n_assets                              # long only, capped
res = optimize.minimize(portfolio_variance, x0=np.repeat(1 / n_assets, n_assets),
                        method="SLSQP", bounds=bounds, constraints=constraints)
print("success  :", res.success, "|", res.message)
print("weights  :", res.x.round(4), "sum =", round(float(res.x.sum()), 6))
print("return   :", round(float(res.x @ mu), 4))
print("variance :", round(res.fun, 6), " std =", round(float(np.sqrt(res.fun)), 4))

sep("4. curve fitting")
def michaelis(s, vmax, km):
    return vmax * s / (km + s)

s = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
true = michaelis(s, 2.5, 1.2)
obs = true + rng.normal(0, 0.05, s.size)
popt, pcov = optimize.curve_fit(michaelis, s, obs, p0=[1.0, 1.0])
perr = np.sqrt(np.diag(pcov))
print("fitted vmax, km :", popt.round(4))
print("std errors      :", perr.round(4))
print("true            : [2.5 1.2]")

sep("5. root finding")
f = lambda x: x ** 3 - 2 * x - 5
print("brentq root :", round(optimize.brentq(f, 1, 3), 10))
print("newton root :", round(optimize.newton(f, x0=2.0), 10))
sol = optimize.root(lambda v: [v[0] ** 2 + v[1] ** 2 - 4, v[0] - v[1]], [1.0, 1.0])
print("2-D root    :", sol.x.round(6), "success:", sol.success)

sep("6. numerical integration")
val, err = integrate.quad(lambda x: np.exp(-x ** 2), -np.inf, np.inf)
print(f"gaussian integral = {val:.10f}  (sqrt(pi) = {np.sqrt(np.pi):.10f})  err={err:.2e}")
val2, err2 = integrate.quad(lambda x: np.sin(x) / x, 1e-12, np.inf, limit=200)
print(f"Si-like integral  = {val2:.6f}  err={err2:.2e}")
grid = np.linspace(0, 1, 1001)
print("trapezoid of x^2  :", round(float(integrate.trapezoid(grid ** 2, grid)), 8))
print("simpson   of x^2  :", round(float(integrate.simpson(grid ** 2, x=grid)), 8))

sep("7. interpolation")
xs = np.linspace(0, 10, 11)
ys = np.sin(xs)
fine = np.linspace(0, 10, 201)
lin = interpolate.interp1d(xs, ys, kind="linear")
cub = interpolate.CubicSpline(xs, ys)
pch = interpolate.PchipInterpolator(xs, ys)
for name, f_ in (("linear", lin), ("cubic", cub), ("pchip", pch)):
    err = np.abs(f_(fine) - np.sin(fine)).max()
    print(f"{name:<7} max abs error = {err:.5f}")

sep("8. signal processing")
fs = 500.0
t = np.arange(0, 2.0, 1 / fs)
clean = np.sin(2 * np.pi * 3 * t) + 0.5 * np.sin(2 * np.pi * 12 * t)
noisy = clean + rng.normal(0, 0.6, t.size)
b, a = signal.butter(4, 20 / (fs / 2), btype="low")
filtered = signal.filtfilt(b, a, noisy)
print("rmse noisy vs clean   :", round(float(np.sqrt(np.mean((noisy - clean) ** 2))), 4))
print("rmse filtered vs clean:", round(float(np.sqrt(np.mean((filtered - clean) ** 2))), 4))
freqs, psd = signal.welch(noisy, fs=fs, nperseg=256)
peaks, _ = signal.find_peaks(psd, height=psd.max() * 0.10)
print("PSD peak frequencies  :", np.round(freqs[peaks], 2))

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), constrained_layout=True)
axes[0].plot(t[:400], noisy[:400], color=SAND, lw=0.8, label="noisy")
axes[0].plot(t[:400], clean[:400], color=DEEP, lw=1.4, label="clean")
axes[0].plot(t[:400], filtered[:400], color=TEAL, lw=1.4, ls="--", label="filtfilt")
axes[0].set_title("Zero-phase low-pass filter"); axes[0].set_xlabel("time (s)")
axes[0].legend(fontsize=7); axes[0].grid(True, alpha=0.6)
axes[1].semilogy(freqs, psd, color=BRONZE, lw=1.2)
axes[1].plot(freqs[peaks], psd[peaks], "v", color=ROSE, ms=6)
axes[1].set_title("Welch power spectral density")
axes[1].set_xlabel("frequency (Hz)"); axes[1].set_xlim(0, 60); axes[1].grid(True, alpha=0.6)
fig.savefig(f"{OUT}/ch06_signal.pdf", bbox_inches="tight")
plt.close(fig)

sep("9. probability distributions")
norm = stats.norm(loc=100, scale=15)
print("pdf(115)      :", round(float(norm.pdf(115)), 6))
print("cdf(115)      :", round(float(norm.cdf(115)), 6))
print("ppf(0.975)    :", round(float(norm.ppf(0.975)), 4))
print("mean, var     :", norm.mean(), norm.var())
sample = norm.rvs(size=1000, random_state=1)
print("sample mean/sd:", round(float(sample.mean()), 4), round(float(sample.std(ddof=1)), 4))
shape, loc_, scale_ = stats.lognorm.fit(stats.lognorm(0.9).rvs(2000, random_state=2), floc=0)
print("lognorm fit   : shape=%.4f loc=%.1f scale=%.4f" % (shape, loc_, scale_))

sep("10. hypothesis testing on the penguins")
penguins = pd.read_csv("data/penguins.csv").dropna()
gentoo = penguins.loc[penguins["species"] == "Gentoo", "body_mass_g"]
adelie = penguins.loc[penguins["species"] == "Adelie", "body_mass_g"]
print("n:", len(gentoo), len(adelie))
print("means:", round(float(gentoo.mean()), 1), round(float(adelie.mean()), 1))

sh_g = stats.shapiro(gentoo); sh_a = stats.shapiro(adelie)
print(f"shapiro gentoo p={sh_g.pvalue:.4f}  adelie p={sh_a.pvalue:.4f}")
lev = stats.levene(gentoo, adelie)
print(f"levene equal-variance p={lev.pvalue:.3e}")
t_eq = stats.ttest_ind(gentoo, adelie, equal_var=True)
t_w = stats.ttest_ind(gentoo, adelie, equal_var=False)
u = stats.mannwhitneyu(gentoo, adelie)
print(f"student t   = {t_eq.statistic:.3f}  p = {t_eq.pvalue:.3e}")
print(f"welch  t    = {t_w.statistic:.3f}  p = {t_w.pvalue:.3e}  df = {t_w.df:.2f}")
print(f"mann-whitney U = {u.statistic:.1f}  p = {u.pvalue:.3e}")

pooled = np.sqrt(((len(gentoo) - 1) * gentoo.var(ddof=1) +
                  (len(adelie) - 1) * adelie.var(ddof=1)) /
                 (len(gentoo) + len(adelie) - 2))
d = (gentoo.mean() - adelie.mean()) / pooled
print("cohen's d   :", round(float(d), 3))
ci = stats.ttest_ind(gentoo, adelie, equal_var=False).confidence_interval(0.95)
print("95% CI of the mean difference:", (round(float(ci.low), 1), round(float(ci.high), 1)))

sep("11. more tests")
ct = pd.crosstab(penguins["species"], penguins["sex"])
chi2, p, dof, exp = stats.chi2_contingency(ct)
print("chi2 species x sex:", round(chi2, 4), "p =", round(p, 4), "dof =", dof)
groups = [g["body_mass_g"].to_numpy() for _, g in penguins.groupby("species")]
f_stat, p_anova = stats.f_oneway(*groups)
print("one-way ANOVA     : F =", round(f_stat, 2), " p =", f"{p_anova:.3e}")
kw = stats.kruskal(*groups)
print("kruskal-wallis    : H =", round(kw.statistic, 2), " p =", f"{kw.pvalue:.3e}")
ks = stats.ks_2samp(gentoo, adelie)
print("KS two-sample     : D =", round(ks.statistic, 4), " p =", f"{ks.pvalue:.3e}")

sep("12. drift detection with KS")
rng2 = np.random.default_rng(3)
reference = rng2.normal(0, 1, 5000)
same = rng2.normal(0, 1, 1000)
shifted = rng2.normal(0.15, 1, 1000)
for name, sample_ in (("no drift", same), ("mean +0.15", shifted)):
    ks_ = stats.ks_2samp(reference, sample_)
    print(f"{name:<12} D = {ks_.statistic:.4f}  p = {ks_.pvalue:.4f}")

sep("13. multiple comparisons")
rng3 = np.random.default_rng(5)
pvals = [stats.ttest_ind(rng3.normal(size=30), rng3.normal(size=30)).pvalue
         for _ in range(100)]
raw_sig = sum(p < 0.05 for p in pvals)
rej_bonf = sum(p < 0.05 / 100 for p in pvals)
print(f"100 tests on pure noise: {raw_sig} 'significant' at 0.05, "
      f"{rej_bonf} survive Bonferroni")

sep("14. linear algebra and decompositions")
rng4 = np.random.default_rng(11)
M = rng4.standard_normal((6, 4))
S = M.T @ M
print("cond(S)          :", round(float(np.linalg.cond(S)), 3))
L = linalg.cholesky(S, lower=True)
print("cholesky check   :", np.allclose(L @ L.T, S))
Q, R = linalg.qr(M, mode="economic")
print("QR check         :", np.allclose(Q @ R, M), " Q orthonormal:", np.allclose(Q.T @ Q, np.eye(4)))
U, sv, Vt = linalg.svd(M, full_matrices=False)
print("singular values  :", sv.round(4))
print("cond from svd    :", round(float(sv[0] / sv[-1]), 4))
w, V = linalg.eigh(S)
print("eigenvalues      :", w.round(4))
print("variance captured by top 2 :", round(float(w[::-1][:2].sum() / w.sum()), 4))

sep("15. solving: cho_solve vs inv")
b = rng4.standard_normal(4)
c_and_low = linalg.cho_factor(S)
x_cho = linalg.cho_solve(c_and_low, b)
x_inv = np.linalg.inv(S) @ b
print("cho_solve == inv :", np.allclose(x_cho, x_inv))
print("residual cho     :", f"{np.linalg.norm(S @ x_cho - b):.3e}")
print("residual inv     :", f"{np.linalg.norm(S @ x_inv - b):.3e}")

import time
n = 3000
G = rng4.standard_normal((n, n)); G = G @ G.T + n * np.eye(n)   # SPD
B = rng4.standard_normal((n, 20))                               # 20 right-hand sides
t0 = time.perf_counter(); X_inv = np.linalg.inv(G) @ B; t1 = time.perf_counter()
X_cho = linalg.cho_solve(linalg.cho_factor(G), B); t2 = time.perf_counter()
print(f"n=3000, 20 rhs: inv+matmul {t1-t0:.4f}s  cho_factor+solve {t2-t1:.4f}s "
      f"({(t1-t0)/(t2-t1):.2f}x)")
print("   residual inv %.3e   cho %.3e" % (np.linalg.norm(G @ X_inv - B),
                                           np.linalg.norm(G @ X_cho - B)))

sep("16. LAB: A/B test then optimise")
def analyse_ab(control, treatment, alpha=0.05):
    res = stats.ttest_ind(treatment, control, equal_var=False)
    ci = res.confidence_interval(1 - alpha)
    pooled_sd = np.sqrt((np.var(control, ddof=1) + np.var(treatment, ddof=1)) / 2)
    return {
        "n": (len(control), len(treatment)),
        "means": (float(np.mean(control)), float(np.mean(treatment))),
        "t": float(res.statistic), "p": float(res.pvalue),
        "ci": (float(ci.low), float(ci.high)),
        "cohens_d": float((np.mean(treatment) - np.mean(control)) / pooled_sd),
    }

rng5 = np.random.default_rng(2024)
control = rng5.normal(50.0, 12.0, 800)
treatment = rng5.normal(52.0, 12.0, 800)
result = analyse_ab(control, treatment)
for k, v in result.items():
    print(f"  {k:<9}: {np.round(v, 4) if isinstance(v, (tuple, list)) else round(v, 4) if isinstance(v, float) else v}")

power = stats.norm.sf(stats.norm.isf(0.025) - 2.0 / (12.0 * np.sqrt(2 / 800)))
print("  approx power for a +2.0 effect:", round(float(power), 4))
n_needed = 2 * ((stats.norm.isf(0.025) + stats.norm.isf(0.2)) * 12.0 / 2.0) ** 2
print("  n per arm for 80% power       :", int(np.ceil(n_needed)))

print("\nfigures:", sorted(f for f in os.listdir(OUT) if f.startswith("ch06")))
import scipy
print("scipy version:", scipy.__version__)
