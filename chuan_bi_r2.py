"""
buoc1_chuan_bi_r2.py - BUOC 1 cua mo hinh p-median lien tuc: CHUAN BI DAU VAO.
Chua giai mo hinh. Chi tinh va luu:
    r2_matrix.npy   R2[i, j] = ty le phuong sai di thuong cua o j duoc giai thich boi tram dat o i
                    (di thuong dong thoi = tru gio TB khu vuc cung luot quet; u va v gop theo phuong sai cua j)
    r2_cells.csv    1 dong / o, thu tu khop voi chi so hang/cot cua ma tran:
                    idx, lat, lon, dist_coast_km, depth_m, n_swaths, sig2 (phuong sai di thuong = trong so), is_candidate, is_cand50
Doc: dia_ly_ung_vien.csv + file cache gio obs_long_<khung>_rain0.csv (do xu_ly_gio_ascat sinh ra) o cung thu muc.
Cuoi cung in vai con so de DOI CHIEU (kiem tra ma tran dung): K=1 tot nhat giai thich ~22.8%, tham lam K=1..5 ~ 22.8/30.4/36.3/40.0/43.1 %.
"""
import os
import time
import numpy as np
import pandas as pd

BASE_DIR = os.environ.get("DT_DIR", os.path.dirname(os.path.abspath(__file__)))
GEO_CSV = os.path.join(BASE_DIR, "dia_ly_ung_vien.csv")
FILTER_RAIN = False            # phai trung voi gia tri da dung khi tao cache gio

SWATH_GAP_SEC = 1800           # cach nhau > 30 phut = luot quet moi
MIN_CELLS_PER_SWATH = 50
MIN_SWATHS_PER_CELL = 50       # giong xu_ly_gio_ascat de cung tap 526 o
MIN_PAIR = 60                  # cap o can >= so luot chung moi tinh r^2
DEPTH_MAX_M = 60.0
DIST_CAP_KM = 150.0


def load_obs(geo):
    box = (geo.lat.min(), geo.lat.max(), geo.lon.min(), geo.lon.max())
    p = os.path.join(BASE_DIR, f"obs_long_{box[0]:.3f}_{box[1]:.3f}_{box[2]:.3f}_{box[3]:.3f}_rain{int(FILTER_RAIN)}.csv")
    if not os.path.exists(p):
        raise SystemExit(f"Khong thay cache gio: {p}\nHay chay xu_ly_gio_ascat truoc (no tao file nay).")
    o = pd.read_csv(p, parse_dates=["time"]).merge(geo[["lat", "lon"]], on=["lat", "lon"], how="inner")
    o = o.sort_values("time").reset_index(drop=True)
    th = np.radians(o["dir_to"].values)           # wind_to_direction, 0 = thoi ve Bac
    o["u"], o["v"] = o["speed"] * np.sin(th), o["speed"] * np.cos(th)
    return o


def concurrent_anomalies(o):
    sid = (o["time"].diff().dt.total_seconds().fillna(0.0) > SWATH_GAP_SEC).cumsum()
    sw = o.assign(swath=sid.values).groupby(["swath", "lat", "lon"], as_index=False)[["u", "v"]].mean()
    sw = sw[sw.groupby("swath")["lat"].transform("count") >= MIN_CELLS_PER_SWATH].copy()
    ref = sw.groupby("swath")[["u", "v"]].transform("mean")
    sw["du"], sw["dv"] = sw["u"] - ref["u"], sw["v"] - ref["v"]
    print(f"[b1] Luot quet giu lai: {sw['swath'].nunique()} | quan sat (luot, o): {len(sw):,}")
    return sw


def to_matrix(sw, col, cells):
    key = {(a, b): k for k, (a, b) in enumerate(zip(cells["lat"], cells["lon"]))}
    ci = np.array([key.get((a, b), -1) for a, b in zip(sw["lat"], sw["lon"])])
    ok = ci >= 0
    pid = sw["swath"].astype("category").cat.codes.values
    X = np.full((pid.max() + 1, len(cells)), np.nan)
    X[pid[ok], ci[ok]] = sw[col].values[ok]
    return X


def pair_r2(X):
    """r^2 theo cap, chi dung cac luot ma ca hai o cung co du lieu."""
    M = ~np.isnan(X)
    Xz, Mf = np.where(M, X, 0.0), M.astype(float)
    n = Mf.T @ Mf
    Sx = Xz.T @ Mf
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = Xz.T @ Xz - Sx * Sx.T / n
        vx = (Xz ** 2).T @ Mf - Sx ** 2 / n
        r = cov / np.sqrt(vx * vx.T)
        r = np.where(r < 0, 0.0, r)      # chan tuong quan am: tram khong dung duoc quan he nghich (can biet TB khu vuc)
        r2 = r ** 2
    r2[n < MIN_PAIR] = np.nan
    return r2


def main():
    t0 = time.time()
    geo = pd.read_csv(GEO_CSV, encoding="utf-8-sig")
    sw = concurrent_anomalies(load_obs(geo))

    cnt = sw.groupby(["lat", "lon"]).size().rename("n_swaths").reset_index()
    cells = geo.merge(cnt, on=["lat", "lon"])
    cells = cells[cells["n_swaths"] >= MIN_SWATHS_PER_CELL].sort_values(["lat", "lon"]).reset_index(drop=True)

    Xu, Xv = to_matrix(sw, "du", cells), to_matrix(sw, "dv", cells)
    su, sv = np.nanvar(Xu, axis=0), np.nanvar(Xv, axis=0)
    sig2 = su + sv
    r2u, r2v = pair_r2(Xu), pair_r2(Xv)
    R2 = (su[None, :] * r2u + sv[None, :] * r2v) / sig2[None, :]      # cot j: o duoc tai tao; hang i: o dat tram
    np.fill_diagonal(R2, 1.0)

    cells["idx"] = np.arange(len(cells))
    cells["sig2"] = sig2
    cells["is_candidate"] = (cells["depth_m"] <= DEPTH_MAX_M) & (cells["dist_coast_km"] <= DIST_CAP_KM)
    cells["is_cand50"] = (cells["depth_m"] <= 50.0) & (cells["dist_coast_km"] <= DIST_CAP_KM)
    cols = ["idx", "lat", "lon", "dist_coast_km", "depth_m", "n_swaths", "sig2", "is_candidate", "is_cand50"]
    cells[cols].to_csv(os.path.join(BASE_DIR, "r2_cells.csv"), index=False)
    np.save(os.path.join(BASE_DIR, "r2_matrix.npy"), R2.astype(np.float32))

    # ---- chan doan va doi chieu ----
    n = len(cells)
    nan_frac = float(np.isnan(R2).mean())
    iu = np.triu_indices(n, 1)
    v = R2[iu]
    v = v[~np.isnan(v)]
    print(f"[b1] O dung duoc: {n} | ung vien (<= {DEPTH_MAX_M:.0f} m, <= {DIST_CAP_KM:.0f} km): {int(cells.is_candidate.sum())} "
          f"(<= 50 m: {int(cells.is_cand50.sum())})")
    print(f"[b1] Ma tran {n}x{n}: o thieu (cap it luot chung) {100 * nan_frac:.2f}% | "
          f"r^2 phan vi 10/50/90%: " + " / ".join(f"{x:.2f}" for x in np.quantile(v, [0.1, 0.5, 0.9])))
    print(f"[b1] Bat doi xung trung binh |R2[i,j]-R2[j,i]| = {np.nanmean(np.abs(R2 - R2.T)):.3f} (binh thuong: tai tao o j khac o i vi phuong sai khac nhau)")

    cand = np.where(cells["is_candidate"].values)[0]
    A = np.nan_to_num(R2[cand])
    w = sig2 / sig2.sum()
    cur, chosen, out = np.zeros(n), [], []
    for _ in range(5):
        gains = [(np.maximum(cur, A[k]) @ w, k) for k in range(len(cand)) if k not in chosen]
        val, k = max(gains)
        chosen.append(k)
        cur = np.maximum(cur, A[k])
        out.append(val)
    print("[b1] DOI CHIEU (tham lam, trong so = phuong sai): " + " | ".join(f"K={i + 1}: {100 * x:.1f}%" for i, x in enumerate(out)))
    print("     Mong doi tren du lieu hien tai: 22.8 | 30.4 | 36.3 | 40.0 | 43.1 (%). Lech nhieu = co loi o buoc chuan bi.")
    print("[b1] 3 tram dau tien (lat, lon, cach bo km): " +
          ", ".join(f"({cells.lat[cand[k]]:.3f}, {cells.lon[cand[k]]:.3f}, {cells.dist_coast_km[cand[k]]:.0f})" for k in chosen[:3]))
    print(f"[b1] Da luu r2_matrix.npy, r2_cells.csv ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()