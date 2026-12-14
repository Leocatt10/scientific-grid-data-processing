"""
buoc2_giai_pmedian.py - BUOC 2: giai p-median lien tuc (ma tran r^2) chinh xac bang HiGHS.

Mo hinh (I = o ung vien, J = moi o can tai tao, w_j = phuong sai di thuong cua o j, a_ij = R2[i,j]):
    max   sum_j w_j * sum_i a_ij * z_ij
    s.t.  sum_i z_ij <= 1         moi o j chi duoc tai tao boi MOT tram
          z_ij <= x_i             chi tai tao boi o da dat tram
          sum_i x_i = K           x_i binary, z_ij lien tuc trong [0,1] (z tu dong thanh 0/1)
Ket qua = % tong phuong sai di thuong cua ca vung duoc tai tao.

Doc: r2_matrix.npy, r2_cells.csv (tu buoc 1). Can: numpy, pandas, scipy (>= 1.9, co HiGHS).
Ghi: ket_qua_pmedian.csv
"""
import itertools
import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack, identity

BASE_DIR = os.environ.get("DT_DIR", os.path.dirname(os.path.abspath(__file__)))
K_LIST = [1, 2, 3, 4, 5]
CAND_COL = "is_candidate"      # "is_candidate" (<= 60 m) hoac "is_cand50" (<= 50 m)
EPS_R2 = 0.0                   # bo cac cap co r^2 < EPS_R2 (0 = giu tat ca, chinh xac). Tang len 0.02-0.05 neu giai qua cham
TIME_LIMIT_S = 900             # moi K
VERIFY_ENUM_MAX_K = 3          # duyet toan bo to hop de doi chieu voi HiGHS (K <= gia tri nay)


def objective(A, w, sel):
    """Phuong sai duoc tai tao (ty le) neu dat tram o cac hang sel cua A (A: ung_vien x o)."""
    return float(np.max(A[list(sel)], axis=0) @ w)


def solve_pmedian(A, w, K):
    nI, nJ = A.shape
    ii, jj = np.nonzero(A > EPS_R2)                 # cac cap (i, j) giu lai
    nP = len(ii)
    c = np.concatenate([np.zeros(nI), -(w[jj] * A[ii, jj])])      # toi thieu -objective
    # (1) sum_i z_ij <= 1
    A1 = coo_matrix((np.ones(nP), (jj, np.arange(nP))), shape=(nJ, nP))
    A1 = hstack([csr_matrix((nJ, nI)), A1]).tocsr()
    # (2) z_ij - x_i <= 0
    rows = np.concatenate([np.arange(nP), np.arange(nP)])
    cols = np.concatenate([nI + np.arange(nP), ii])
    vals = np.concatenate([np.ones(nP), -np.ones(nP)])
    A2 = coo_matrix((vals, (rows, cols)), shape=(nP, nI + nP)).tocsr()
    # (3) sum x = K
    A3 = csr_matrix(np.concatenate([np.ones(nI), np.zeros(nP)])[None, :])
    cons = [LinearConstraint(A1, -np.inf, 1.0), LinearConstraint(A2, -np.inf, 0.0), LinearConstraint(A3, K, K)]
    integrality = np.concatenate([np.ones(nI), np.zeros(nP)])
    t0 = time.time()
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": TIME_LIMIT_S, "mip_rel_gap": 1e-9, "disp": False})
    dt = time.time() - t0
    if res.x is None:
        return None, res, dt, nP
    sel = np.where(res.x[:nI] > 0.5)[0]
    return sel, res, dt, nP


def enumerate_best(A, w, K):
    best, arg = -1.0, None
    combos = itertools.combinations(range(A.shape[0]), K)
    while True:
        chunk = list(itertools.islice(combos, 20000))
        if not chunk:
            break
        idx = np.array(chunk)
        val = A[idx].max(axis=1) @ w
        k = int(val.argmax())
        if val[k] > best:
            best, arg = float(val[k]), idx[k]
    return best, arg


def greedy(A, w, Kmax):
    cur, chosen, out = np.zeros(A.shape[1]), [], []
    for _ in range(Kmax):
        val, k = max((np.maximum(cur, A[i]) @ w, i) for i in range(A.shape[0]) if i not in chosen)
        chosen.append(k)
        cur = np.maximum(cur, A[k])
        out.append(val)
    return out


def main():
    R2 = np.nan_to_num(np.load(os.path.join(BASE_DIR, "r2_matrix.npy")).astype(float), nan=0.0)
    cells = pd.read_csv(os.path.join(BASE_DIR, "r2_cells.csv"))
    w = cells["sig2"].values / cells["sig2"].sum()
    cand = np.where(cells[CAND_COL].values)[0]
    A = R2[cand]                                     # hang = o ung vien, cot = o can tai tao
    print(f"[b2] Ung vien ({CAND_COL}): {len(cand)} | o can tai tao: {R2.shape[1]} | EPS_R2 = {EPS_R2}")
    gr = greedy(A, w, max(K_LIST))

    rows = []
    for K in K_LIST:
        sel, res, dt, nP = solve_pmedian(A, w, K)
        if sel is None:
            print(f"[b2] K={K}: HiGHS khong tra nghiem (status {res.status}: {res.message})")
            continue
        val = objective(A, w, sel)
        gap = getattr(res, "mip_gap", np.nan)
        line = (f"[b2] K={K}: {100 * val:5.2f}% | tham lam {100 * gr[K - 1]:5.2f}% | "
                f"HiGHS: {res.message.strip()[:40]} | gap {gap:.1e} | {dt:.1f}s | {nP:,} cap (i,j)")
        if K <= VERIFY_ENUM_MAX_K:
            bv, _ = enumerate_best(A, w, K)
            line += f" | duyet toan bo: {100 * bv:5.2f}% " + ("(KHOP)" if abs(bv - val) < 1e-6 else "(LECH!)")
        print(line)
        for r, k in enumerate(sel):
            c = cells.iloc[cand[k]]
            print(f"       tram {r + 1}: ({c.lat:.3f}N, {c.lon:.3f}E)  cach bo {c.dist_coast_km:5.1f} km  sau {c.depth_m:4.0f} m")
            rows.append({"K": K, "tram": r + 1, "idx": int(c.idx), "lat": c.lat, "lon": c.lon,
                         "dist_coast_km": c.dist_coast_km, "depth_m": c.depth_m,
                         "pct_giai_thich": 100 * val, "pct_tham_lam": 100 * gr[K - 1], "thoi_gian_s": dt})
    pd.DataFrame(rows).to_csv(os.path.join(BASE_DIR, "ket_qua_pmedian_2.csv"), index=False)
    print("[b2] Da luu ket_qua_pmedian.csv")


if __name__ == "__main__":
    main()