"""Chapter 1 (NumPy) -- executes every listing printed in the chapter."""
import time
import numpy as np

def sep(t): print("\n===== " + t + " =====")

sep("1. array vs list")
py_list = [1, 2, 3, 4]
arr = np.array([1, 2, 3, 4])
print(type(arr), arr.dtype, arr.shape, arr.ndim, arr.size, arr.itemsize, arr.nbytes)
print(py_list * 2)
print(arr * 2)

sep("2. dtype and overflow")
a8 = np.array([100, 27], dtype=np.int8)
print(a8 + np.int8(28))
print(np.array([1, 2, 3]).dtype, np.array([1, 2.5]).dtype, np.array([1, "2"]).dtype)
f32 = np.float32(1e-8); print(np.float32(1.0) + f32 == np.float32(1.0))

sep("3. memory footprint")
n = 1_000_000
lst = list(range(n))
arrn = np.arange(n, dtype=np.int64)
import sys
print("list payload bytes  :", sys.getsizeof(lst) + sum(sys.getsizeof(i) for i in lst[:1000]) // 1000 * n)
print("ndarray bytes       :", arrn.nbytes)

sep("4. creation")
print(np.zeros((2, 3)))
print(np.full((2, 2), 7.0))
print(np.eye(3, dtype=np.int8))
print(np.linspace(0, 1, 5))
print(np.arange(0, 10, 3))

sep("5. indexing / slicing / views")
X = np.arange(12).reshape(3, 4)
print(X)
print(X[1, 2], X[:, 1], X[0:2, 1:3], sep="\n")
view = X[:, 1]
view[0] = 99
print("base mutated:", X[0, 1], "| view.base is X:", view.base is X)
copy = X[:, 1].copy(); copy[0] = -1
print("after copy write:", X[0, 1])

sep("6. fancy + boolean indexing")
X = np.arange(12).reshape(3, 4)
print(X[[0, 2]])
print(X[X % 3 == 0])
print(np.where(X > 6, X, 0))

sep("7. reshape / transpose / contiguity")
X = np.arange(12).reshape(3, 4)
print(X.reshape(4, 3).flags["C_CONTIGUOUS"], X.T.flags["C_CONTIGUOUS"], X.T.flags["F_CONTIGUOUS"])
print(X.reshape(-1).shape, X.ravel().base is not None, X.flatten().base is None)
print(X.strides, X.T.strides)

sep("8. broadcasting")
Xf = np.arange(12, dtype=np.float64).reshape(3, 4)
mu = Xf.mean(axis=0)
sd = Xf.std(axis=0)
print("mu", mu, "sd", sd)
print(((Xf - mu) / sd).round(3))
try:
    np.zeros((3, 4)) + np.zeros((3,))
except ValueError as e:
    print("ValueError:", e)
print((np.zeros((3, 4)) + np.zeros((3, 1))).shape)

sep("9. vectorization benchmark")
rng = np.random.default_rng(42)
big = rng.standard_normal(2_000_000)
t0 = time.perf_counter(); s1 = sum(x * x for x in big); t1 = time.perf_counter()
s2 = float(big @ big); t2 = time.perf_counter()
print(f"python loop : {t1 - t0:.4f} s  -> {s1:.4f}")
print(f"numpy dot   : {t2 - t1:.4f} s  -> {s2:.4f}")
print(f"speedup     : {(t1 - t0) / (t2 - t1):.1f}x")

sep("10. aggregation and axis")
A = np.arange(1, 13, dtype=float).reshape(3, 4)
print(A.sum(), A.sum(axis=0), A.sum(axis=1))
print(A.mean(axis=0), A.std(axis=0, ddof=1).round(4))
print(A.argmax(axis=1), np.median(A, axis=0))
B = A.copy(); B[1, 2] = np.nan
print("mean with nan   :", B.mean())
print("nanmean         :", np.nanmean(B, axis=0))
print("keepdims shape  :", A.sum(axis=1, keepdims=True).shape)

sep("11. matrix ops and linear algebra")
rng = np.random.default_rng(0)
Xd = rng.standard_normal((6, 3))
w_true = np.array([2.0, -1.0, 0.5])
y = Xd @ w_true + rng.normal(scale=0.05, size=6)
w_hat, *_ = np.linalg.lstsq(Xd, y, rcond=None)
print("w_hat      :", w_hat.round(4))
G = Xd.T @ Xd
print("cond(G)    :", round(float(np.linalg.cond(G)), 3))
ev = np.linalg.eigvalsh(G)
print("eigvals(G) :", ev.round(4))
print("det, rank  :", round(float(np.linalg.det(G)), 4), np.linalg.matrix_rank(Xd))

sep("12. normal equations vs lstsq on ill-conditioned data")
rng = np.random.default_rng(7)
n_s = 200
x1 = rng.standard_normal(n_s)
Xill = np.column_stack([x1, x1 + 1e-6 * rng.standard_normal(n_s), np.ones(n_s)])
yill = 3 * x1 + 1.0 + rng.normal(scale=0.01, size=n_s)
print("cond(X)          :", f"{np.linalg.cond(Xill):.3e}")
w_ne = np.linalg.inv(Xill.T @ Xill) @ Xill.T @ yill
w_ls, *_ = np.linalg.lstsq(Xill, yill, rcond=None)
print("normal equations :", w_ne.round(4))
print("lstsq (SVD)      :", w_ls.round(4))
print("||Xw-y|| ne, ls  :", round(float(np.linalg.norm(Xill @ w_ne - yill)), 6),
      round(float(np.linalg.norm(Xill @ w_ls - yill)), 6))

sep("13. random generation, reproducibility")
rng1 = np.random.default_rng(2024)
rng2 = np.random.default_rng(2024)
print(rng1.normal(size=3).round(4))
print(rng2.normal(size=3).round(4))
print(np.random.default_rng(2024).integers(0, 10, 5))
print(np.random.default_rng(2024).choice(5, 3, replace=False))
child_a, child_b = np.random.default_rng(2024).spawn(2)
print(child_a.normal(size=2).round(4), child_b.normal(size=2).round(4))

sep("14. memory layout timing")
M = np.ascontiguousarray(rng.standard_normal((4000, 4000)))
t0 = time.perf_counter(); M.sum(axis=1); t1 = time.perf_counter()
M.sum(axis=0); t2 = time.perf_counter()
print(f"sum(axis=1) row-major : {t1 - t0:.4f} s")
print(f"sum(axis=0) row-major : {t2 - t1:.4f} s")

sep("15. LAB: standardize + pairwise distance + ridge")
from dataclasses import dataclass

@dataclass(frozen=True)
class Standardizer:
    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        if X.ndim != 2:
            raise ValueError(f"expected a 2-D feature matrix, got shape {X.shape}")
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
        return cls(mean, scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"expected {self.mean_.shape[0]} columns, got {X.shape[1]}")
        return (X - self.mean_) / self.scale_

rng = np.random.default_rng(11)
Xr = rng.normal(loc=[10.0, 0.5, 100.0], scale=[2.0, 0.1, 25.0], size=(1000, 3))
Xr[:, 2] += 5.0 * Xr[:, 0]
std = Standardizer.fit(Xr)
Z = std.transform(Xr)
print("raw  mean/std :", Xr.mean(0).round(3), Xr.std(0).round(3))
print("std  mean/std :", Z.mean(0).round(12), Z.std(0).round(6))

def pairwise_sq_dists(A, B):
    return (A * A).sum(1)[:, None] - 2 * A @ B.T + (B * B).sum(1)[None, :]

Q = Z[:5]
D = np.maximum(pairwise_sq_dists(Q, Z[:8]), 0.0)
print("squared distances (5x8):\n", D.round(3))
naive = np.array([[np.sum((q - z) ** 2) for z in Z[:8]] for q in Q])
print("matches naive loop:", np.allclose(D, naive))

def ridge_fit(X, y, alpha):
    n_f = X.shape[1]
    A = X.T @ X + alpha * np.eye(n_f)
    return np.linalg.solve(A, X.T @ y)

w_true = np.array([1.5, -2.0, 0.7])
y = Z @ w_true + rng.normal(scale=0.2, size=Z.shape[0])
for alpha in (0.0, 1.0, 100.0):
    w = ridge_fit(Z, y, alpha)
    rmse = float(np.sqrt(np.mean((Z @ w - y) ** 2)))
    print(f"alpha={alpha:6.1f}  w={np.round(w, 4)}  train RMSE={rmse:.4f}")
