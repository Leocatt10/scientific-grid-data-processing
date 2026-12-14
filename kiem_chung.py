"""
buoc3_kiem_chung.py - BUOC 3: kiem chung NGOAI MAU cua p-median lien tuc.

Y tuong: chon tram bang du lieu cua mot nua, roi cham diem tren nua con lai (khong dung de chon).
Bon bo du lieu, hai cap huan luyen -> kiem tra:
    thang le   -> thang chan   (va nguoc lai)      : khat khe vua, cung nam
    mua NE     -> mua SW       (va nguoc lai)      : khat khe nhat, che do gio khac nhau (bo thang chuyen mua)
Voi moi K = 1..5:
    diem_test   = % phuong sai nua kiem tra duoc tai tao boi bo tram chon tu nua huan luyen
    toi_uu_test = % toi da dat duoc tren chinh nua kiem tra (nghiem toi uu cua nua do)
    hieu_suat   = diem_test / toi_uu_test   (1.00 = bo tram chon o nua kia van toi uu o nua nay)
    ngau_nhien  = trung vi cua 2000 bo tram chon ngau nhien tu tap ung vien (de thay gia tri cua toi uu hoa)
    lech_km     = khoang cach trung binh tu moi tram cua bo huan luyen toi tram gan nhat cua bo toi uu o nua kiem tra

Can cung thu muc: buoc1_chuan_bi_r2.py, buoc2_giai_pmedian.py, r2_cells.csv, dia_ly_ung_vien.csv,
file cache gio obs_long_<khung>_rain0.csv. Can scipy. Ghi: ket_qua_kiem_chung.csv
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import chuan_bi_r2 as B1
    import giai_pmedian as B2
except ImportError as exc:
    raise SystemExit(f"Thieu file buoc1_chuan_bi_r2.py hoac buoc2_giai_pmedian.py cung thu muc ({exc}).")

K_LIST = [1, 2, 3, 4, 5]
CAND_COL = "is_candidate"
N_RANDOM = 2000
SEASONS = {"NE": [11, 12, 1, 2, 3], "SW": [6, 7, 8, 9]}      # bo thang chuyen mua 4, 5, 10
DATASETS = {
    "thang_le": [1, 3, 5, 7, 9, 11],
    "thang_chan": [2, 4, 6, 8, 10, 12],
    "NE": SEASONS["NE"],
    "SW": SEASONS["SW"],
}
PAIRS = [("thang_le", "thang_chan"), ("thang_chan", "thang_le"), ("NE", "SW"), ("SW", "NE")]


def swaths_with_month(o):
    sid = (o["time"].diff().dt.total_seconds().fillna(0.0) > B1.SWATH_GAP_SEC).cumsum()
    sw = o.assign(swath=sid.values).groupby(["swath", "lat", "lon"], as_index=False).agg(
        u=("u", "mean"), v=("v", "mean"), time=("time", "min"))
    sw = sw[sw.groupby("swath")["lat"].transform("count") >= B1.MIN_CELLS_PER_SWATH].copy()
    ref = sw.groupby("swath")[["u", "v"]].transform("mean")
    sw["du"], sw["dv"] = sw["u"] - ref["u"], sw["v"] - ref["v"]
    sw["month"] = sw.groupby("swath")["time"].transform("min").dt.month      # thang cua ca luot quet
    return sw


def r2_and_weights(sw_sub, cells):
    """R2[i, j] va trong so w_j (ty le phuong sai) tinh rieng tu mot tap luot quet."""
    Xu, Xv = B1.to_matrix(sw_sub, "du", cells), B1.to_matrix(sw_sub, "dv", cells)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        su, sv = np.nanvar(Xu, axis=0), np.nanvar(Xv, axis=0)
        r2u, r2v = B1.pair_r2(Xu), B1.pair_r2(Xv)
        sig2 = np.nan_to_num(su + sv, nan=0.0)
        R2 = (su[None, :] * r2u + sv[None, :] * r2v) / np.where(sig2 > 0, sig2, 1.0)[None, :]
    R2 = np.nan_to_num(R2, nan=0.0)
    np.fill_diagonal(R2, 1.0)
    return R2, sig2 / sig2.sum()


def near_km(cells, a, b):
    """Khoang cach trung binh tu moi tram trong a toi tram gan nhat trong b (km)."""
    la, lo = np.radians(cells.lat.values), np.radians(cells.lon.values)
    out = []
    for i in a:
        dx = (lo[b] - lo[i]) * np.cos((la[b] + la[i]) / 2)
        out.append(6371.0 * np.min(np.hypot(dx, la[b] - la[i])))
    return float(np.mean(out))


def main():
    t0 = time.time()
    cells = pd.read_csv(os.path.join(B1.BASE_DIR, "r2_cells.csv"))
    geo = pd.read_csv(B1.GEO_CSV, encoding="utf-8-sig")
    sw = swaths_with_month(B1.load_obs(geo))
    cand = np.where(cells[CAND_COL].values)[0]
    print(f"[b3] Ung vien {len(cand)} | o can tai tao {len(cells)} | luot quet {sw['swath'].nunique()}")

    data = {}
    for name, months in DATASETS.items():
        sub = sw[sw["month"].isin(months)]
        R2, w = r2_and_weights(sub, cells)
        data[name] = (R2[cand], w, sub["swath"].nunique())
        print(f"[b3] Bo '{name}': {sub['swath'].nunique()} luot quet")

    # giai toi uu tren tung bo, tung K
    sols = {}
    for name, (A, w, _) in data.items():
        for K in K_LIST:
            sel, res, dt, _ = B2.solve_pmedian(A, w, K)
            if sel is None:
                raise SystemExit(f"HiGHS khong giai duoc bo {name}, K={K}: {res.message}")
            sols[(name, K)] = sel
            print(f"[b3]   giai '{name}' K={K}: {100 * B2.objective(A, w, sel):5.2f}% ({dt:.0f}s)")

    rng = np.random.default_rng(0)
    rows = []
    for tr, te in PAIRS:
        A_te, w_te, _ = data[te]
        for K in K_LIST:
            s_tr, s_te = sols[(tr, K)], sols[(te, K)]
            score = B2.objective(A_te, w_te, s_tr)
            best = B2.objective(A_te, w_te, s_te)
            idx = np.array([rng.choice(len(cand), K, replace=False) for _ in range(N_RANDOM)])
            rnd = A_te[idx].max(axis=1) @ w_te
            rows.append({"huan_luyen": tr, "kiem_tra": te, "K": K,
                         "diem_test_pct": 100 * score, "toi_uu_test_pct": 100 * best,
                         "hieu_suat": score / best, "ngau_nhien_trung_vi_pct": 100 * np.median(rnd),
                         "ngau_nhien_p90_pct": 100 * np.quantile(rnd, 0.9),
                         "lech_km": near_km(cells, cand[s_tr], cand[s_te]),
                         "tram_huan_luyen": ";".join(f"({cells.lat[cand[k]]:.3f},{cells.lon[cand[k]]:.3f})" for k in s_tr)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(B1.BASE_DIR, "ket_qua_kiem_chung.csv"), index=False)

    print("\n[b3] === KET QUA NGOAI MAU ===")
    show = out[["huan_luyen", "kiem_tra", "K", "diem_test_pct", "toi_uu_test_pct", "hieu_suat",
                "ngau_nhien_trung_vi_pct", "lech_km"]].round(2)
    print(show.to_string(index=False))
    print("\n[b3] Hieu suat trung binh theo K (4 cap):")
    print(out.groupby("K")[["hieu_suat", "diem_test_pct", "ngau_nhien_trung_vi_pct", "lech_km"]].mean().round(2).to_string())
    print(f"\n[b3] Xong sau {time.time() - t0:.0f}s -> ket_qua_kiem_chung_2.csv")


if __name__ == "__main__":
    main()