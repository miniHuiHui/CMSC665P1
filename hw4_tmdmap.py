"""
HW4: TMDmap committor for the Face potential (beta = 3) on the FEM mesh.
dn- vs knn-sparsification, MAE vs eps, and the Ksum test (Berry & Harlim 2016).

Usage:  python hw4_tmdmap.py   (FEM_pts_comm.npz in the same folder)
Writes: mae_dn.csv, mae_knn.csv, ksum_dn.csv, ksum_knn.csv
"""
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from pathlib import Path

HERE = Path(__file__).resolve().parent
beta = 3


def Vpot(xy):
    xa, ya, xb, yb = -3, 3, 0, 4.5
    x, y = xy[:, 0], xy[:, 1]
    f = (1 - x)**2 + (y - 0.25 * x**2)**2 + 1
    g1 = 1 - np.exp(-0.125 * ((x - xa)**2 + (y - ya)**2))
    g2 = 1 - np.exp(-0.25 * ((x - xb)**2 + (y - yb)**2))
    g3 = 1.2 - np.exp(-2 * (x**2 + (y - 2)**2))
    g4 = 1 + np.exp(-2 * (x + 1.5)**2 - (y - 3.5)**2 - (x + 1) * (y - 3.5))
    return f * g1 * g2 * g3 * g4


# ---------------- data ----------------
dd = np.load(HERE / "FEM_pts_comm.npz")
pts, qfem = dd["pts"], dd["comm"]
N = len(pts)
ca, cb, r = np.array([-3, 3]), np.array([0, 4.5]), 0.5
da = np.linalg.norm(pts - ca, axis=1)
db = np.linalg.norm(pts - cb, axis=1)
indA = np.where(da <= r + 1e-6)[0]          # closed disc: boundary nodes carry q=0
indB = np.where(db <= r + 1e-6)[0]          # closed disc: boundary nodes carry q=1
indAB = np.setdiff1d(np.arange(N), np.union1d(indA, indB))
mu = np.exp(-beta * Vpot(pts))
tree = cKDTree(pts)


# ---------------- kernels ----------------
def K_dn(eps):
    """dn-sparsification: keep (i,j) with |xi-xj|^2 < 9 eps."""
    pr = tree.query_pairs(3 * np.sqrt(eps), output_type="ndarray")
    w = np.exp(-np.sum((pts[pr[:, 0]] - pts[pr[:, 1]])**2, axis=1) / eps)
    I = np.r_[pr[:, 0], pr[:, 1], np.arange(N)]
    J = np.r_[pr[:, 1], pr[:, 0], np.arange(N)]
    return sp.csr_matrix((np.r_[w, w, np.ones(N)], (I, J)), shape=(N, N))


_knn = {}
def K_knn(eps, k):
    """knn-sparsification: k largest kernel values per row (= k nearest
    neighbours, self included), then symmetrise by (K + K^T)/2."""
    if k not in _knn:
        d, j = tree.query(pts, k=k)
        _knn[k] = (d**2, j)
    d2, j = _knn[k]
    K = sp.csr_matrix((np.exp(-d2 / eps).ravel(),
                       (np.repeat(np.arange(N), k), j.ravel())), shape=(N, N))
    return 0.5 * (K + K.T)


# ---------------- TMDmap (same steps as make_generator) ----------------
def tmd_committor(K, eps):
    rho = np.asarray(K.sum(axis=1)).ravel() / (N * 2 * np.pi * eps)   # KDE
    K = K @ sp.diags(np.sqrt(mu) / rho)                              # right-normalise
    P = sp.diags(1 / np.asarray(K.sum(axis=1)).ravel()) @ K          # left-normalise
    L = ((P - sp.eye(N)) / eps).tocsr()
    q = np.zeros(N); q[indB] = 1.0
    rhs = -np.asarray(L[:, indB].sum(axis=1)).ravel()
    q[indAB] = spla.spsolve(L[indAB][:, indAB].tocsc(), rhs[indAB])
    return q


def mae(q):
    return np.mean(np.abs(q[indAB] - qfem[indAB]))


def safe_mae(K, eps):
    try:
        with np.errstate(all="ignore"):
            q = tmd_committor(K, eps)
        return mae(q) if np.all(np.isfinite(q)) else np.nan
    except Exception:
        return np.nan


def ksum_eps_star(eps_grid, S):
    slope = np.gradient(np.log(S), np.log(eps_grid))
    i = np.argmax(slope)
    return eps_grid[i], slope


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    eps_grid = np.logspace(-3.6, 0, 28)
    ks_eps = np.logspace(-4, 2, 121)

    # 1. dn: MAE vs eps
    dn = pd.DataFrame([dict(eps=e, mae=safe_mae(K_dn(e), e)) for e in eps_grid])
    dn.to_csv(HERE / "mae_dn.csv", index=False)
    print(dn.to_string())

    # 2. Ksum test, dn kernel
    d2 = np.sort(pdist(pts, "sqeuclidean"))
    S = np.array([(N + 2 * np.exp(-d2[:np.searchsorted(d2, 9 * e)] / e).sum()) / N**2
                  for e in ks_eps])
    eps_star, slope = ksum_eps_star(ks_eps, S)
    pd.DataFrame(dict(eps=ks_eps, S=S, slope=slope)).to_csv(HERE / "ksum_dn.csv", index=False)
    print("dn: eps* = %.3g, max slope %.3f (dim ~ %.2f), MAE(eps*) = %.4g"
          % (eps_star, slope.max(), 2 * slope.max(), safe_mae(K_dn(eps_star), eps_star)))

    # 3. knn, k = 2^p
    rows, krows = [], []
    for k in [32, 64, 128, 256, 512]:
        t0 = time.time()
        for e in eps_grid:
            rows.append(dict(k=k, eps=e, mae=safe_mae(K_knn(e, k), e)))
        d2k = _knn[k][0]
        Sk = np.array([np.exp(-d2k / e).sum() / N**2 for e in ks_eps])
        ek, sl = ksum_eps_star(ks_eps, Sk)
        krows += [dict(k=k, eps=a, S=b, slope=c) for a, b, c in zip(ks_eps, Sk, sl)]
        sub = pd.DataFrame([x for x in rows if x["k"] == k])
        i = sub.mae.idxmin()
        print("k=%d: min MAE %.4g at eps=%.3g | Ksum eps*=%.3g, MAE(eps*)=%.4g | %.0f s"
              % (k, sub.mae[i], sub.eps[i], ek, safe_mae(K_knn(ek, k), ek), time.time() - t0))
    pd.DataFrame(rows).to_csv(HERE / "mae_knn.csv", index=False)
    pd.DataFrame(krows).to_csv(HERE / "ksum_knn.csv", index=False)
