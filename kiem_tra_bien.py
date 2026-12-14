"""
buoc4_kiem_tra_bien.py - BUOC 4a: KIEM TRA HIEU UNG BIEN KHUNG.
Cau hoi: tram o goc Dong Bac (10.875N, 109.0E) xuat hien o moi loi giai K>=2. Day la vi tri tot that,
hay la hieu ung bien (o sat bien khung co di thuong lon vi tru trung binh khung)?
Cach lam: loai khoi tap UNG VIEN cac o cach bien khung < MARGIN (do), GIU NGUYEN 526 o can tai tao va ma tran R2.
Giai lai chinh xac K=1..5 voi moi MARGIN, so sanh voi MARGIN = 0 (khong loai).
Doc: r2_matrix.npy, r2_cells.csv (tu chuan_bi_r2.py), giai_pmedian.py (cung thu muc). Khong sua file nao.
Ghi: ket_qua_bien.csv
"""
import os
import sys
import numpy as np
import pandas as pd

BASE_DIR = os.environ.get("DT_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
try:
    import giai_pmedian as B2
except ImportError:
    import buoc2_giai_pmedian as B2

MARGINS_DEG = [0.0, 0.125, 0.25, 0.5]     # 0.25 do ~ 28 km ~ ban kinh tuong quan r^2=0.6 do duoc tu du lieu
K_LIST = [1, 2, 3, 4, 5]
CAND_COL = "is_candidate"
CORNER = (10.875, 109.0)                  # tram nghi van


def main():
    cells = pd.read_csv(os.path.join(BASE_DIR, "r2_cells.csv"))
    R2 = np.nan_to_num(np.load(os.path.join(BASE_DIR, "r2_matrix.npy")).astype(float))
    w = cells["sig2"].values / cells["sig2"].sum()
    la0, la1, lo0, lo1 = cells.lat.min(), cells.lat.max(), cells.lon.min(), cells.lon.max()
    cells["d_bien_deg"] = np.minimum.reduce([cells.lat - la0, la1 - cells.lat, cells.lon - lo0, lo1 - cells.lon])
    print(f"[b4] Khung cac o: lat {la0}-{la1}, lon {lo0}-{lo1} | o dang xet 526 -> {len(cells)}")
    base_cand = cells[CAND_COL].values.astype(bool)

    rows, base_sets = [], {}
    for m in MARGINS_DEG:
        ok = base_cand & (cells["d_bien_deg"].values >= m - 1e-9)
        cand = np.where(ok)[0]
        A = R2[cand]
        print(f"\n[b4] MARGIN {m:.3f} do: {len(cand)} o ung vien (bo {int(base_cand.sum()) - len(cand)})")
        for K in K_LIST:
            sel, res, dt, _ = B2.solve_pmedian(A, w, K)
            pct = 100 * B2.objective(A, w, sel)
            idx = cand[sel]
            pts = [(float(cells.lat[i]), float(cells.lon[i])) for i in idx]
            if m == 0.0:
                base_sets[K] = (pct, set(idx))
            has_corner = any(abs(a - CORNER[0]) < 1e-6 and abs(b - CORNER[1]) < 1e-6 for a, b in pts)
            same = set(idx) == base_sets[K][1]
            rows.append({"margin_deg": m, "n_ung_vien": len(cand), "K": K, "pct_giai_thich": pct,
                         "giam_so_voi_margin0": base_sets[K][0] - pct, "tram_goc_DB": has_corner,
                         "giong_margin0": same,
                         "tram": ";".join(f"({a:.3f},{b:.3f})" for a, b in pts),
                         "d_bien_min_tram_deg": float(cells.d_bien_deg[idx].min())})
            print(f"   K={K}: {pct:6.2f}% (giam {base_sets[K][0] - pct:4.2f} diem) | goc DB: {'co' if has_corner else 'khong'} | "
                  f"giong margin 0: {'co' if same else 'khong'} | tram: " + " ".join(f"({a:.3f},{b:.3f})" for a, b in pts))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE_DIR, "ket_qua_bien.csv"), index=False)
    print("\n[b4] Da ghi ket_qua_bien.csv")
    print("     Cach doc: neu giam <~1 diem va tram chi dich nhe khi loai o rieng -> vi tri ben, khong phai hieu ung bien.")


if __name__ == "__main__":
    main()