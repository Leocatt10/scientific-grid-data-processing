# ==============================================================================
# FILE 2: XU LY GIO ASCAT -> CHI SO "DIEM NONG" THEO LUOT QUET DONG THOI
# Doc truc tiep .nc (hoac cache), ghep voi dia_ly_ung_vien.csv, xuat bang chi so cho mo hinh.
#   1) fluct, bias_vec, sd_dspd : lech so voi gio TB khu vuc CUNG luot quet (khu dao chieu mua)
#   2) spd_std_m, spd_p95, wind_mean : chi so phu (spd_std_m kem tin cay -> chi de phan tich nhay)
#   3) z-score tren TAP UNG VIEN (mac dinh) + diem score_w (w=1 la chi dung fluct)
#   4) Kiem tra do tin cay chia doi: theo luot quet CHAN/LE va theo thang CHAN/LE
#   5) Ban kinh tuong quan R(tau): khoang cach tai do r^2 trung vi giam xuong tau (0.6, 0.5, 0.4)
# Khung nghien cuu LAY TU dia_ly_ung_vien.csv (khong khai bao lai o day).
# Dau ra: chi_so_gio.csv, r2_theo_khoang_cach.csv
# ==============================================================================

import glob
import itertools  # noqa: F401  (de san cho buoc sau)
import os
import time
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# 1. CAU HINH
# ------------------------------------------------------------------------------
BASE_DIR = os.environ.get("DT_DIR", os.path.dirname(os.path.abspath(__file__)))
ASCAT_DIR = os.path.join(BASE_DIR, "data_ascat_l2_2024")
if not os.path.exists(ASCAT_DIR):
    ASCAT_DIR = r"D:\data_ascat_l2_2024"
GEO_CSV = os.path.join(BASE_DIR, "dia_ly_ung_vien.csv")
OUT_CSV = os.path.join(BASE_DIR, "chi_so_gio.csv")
OUT_DECORR = os.path.join(BASE_DIR, "r2_theo_khoang_cach.csv")

GRID_STEP = 0.125
CRITICAL_FLAGS = 8192 | 32768 | 131072 | 4194304   # co loi nghiem trong (KNMI OSI SAF)
RAIN_FLAG = 512
FILTER_RAIN = False        # True = loại các quan sát có mưa(da quyet dinh False; doi thanh True de thu nhay)
SPD_MIN, SPD_MAX = 0.2, 30.0

SWATH_GAP_SEC = 1800       # cach nhau > 30 phut = luot quet moi
MIN_CELLS_PER_SWATH = 50   # luot quet phai phu >= so o nay
MIN_SWATHS_PER_CELL = 50   # o phai co >= so luot hop le
MIN_N_MONTH = 5            # mau toi thieu trong mot (o, thang) cho spd_std_m
MIN_PAIR = 60              # cap o phai co >= so luot chung moi tinh r^2

DEPTH_MAX_M = 60.0         # tap ung vien = do sau <= DEPTH_MAX_M va <= DIST_CAP_KM
DIST_CAP_KM = 150.0
Z_REFERENCE = "candidate"  # "candidate": z-score tren tap ung vien | "all": tren toan bo o
W_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]   # w=1: chi fluct (ket qua chinh); cac w khac: phan tich nhay

TAU_LIST = (0.6, 0.5, 0.4)
R_BIN_KM, R_MAX_KM = 10, 200


# ------------------------------------------------------------------------------
# 2. DOC DU LIEU
# ------------------------------------------------------------------------------
def cache_path(box):
    la0, la1, lo0, lo1 = box
    return os.path.join(BASE_DIR, f"obs_long_{la0:.3f}_{la1:.3f}_{lo0:.3f}_{lo1:.3f}_rain{int(FILTER_RAIN)}.csv")


def read_raw_ascat(box) -> pd.DataFrame:
    """Doc .nc -> bang quan sat trong khung. Luu cache de lan sau khong phai doc lai."""
    cp = cache_path(box)
    if os.path.exists(cp):
        print(f"[gio] Doc cache {os.path.basename(cp)}")
        return pd.read_csv(cp, parse_dates=["time"])

    import netCDF4 as nc
    la0, la1, lo0, lo1 = box
    files = glob.glob(os.path.join(ASCAT_DIR, "**", "*.nc"), recursive=True)
    if not files:
        raise SystemExit(f"[gio] Khong co file .nc trong {ASCAT_DIR} va khong co cache {cp}")
    print(f"[gio] {len(files)} file .nc trong {ASCAT_DIR}")
    bad_flags = CRITICAL_FLAGS | (RAIN_FLAG if FILTER_RAIN else 0)
    ch = {k: [] for k in ("time", "lat", "lon", "speed", "dir_to")}
    bad = 0
    for i, fp in enumerate(files, 1):
        if i % 200 == 0 or i == len(files):
            print(f"[gio] doc {i}/{len(files)}")
        try:
            with nc.Dataset(fp, "r") as ds:
                lat = np.ma.filled(ds.variables["lat"][:], np.nan)
                lon = np.ma.filled(ds.variables["lon"][:], np.nan)
                spd = np.ma.filled(ds.variables["wind_speed"][:], np.nan)
                dr = np.ma.filled(ds.variables["wind_dir"][:], np.nan)
                tm = np.ma.filled(ds.variables["time"][:], np.nan)
                fl = np.ma.filled(ds.variables["wvc_quality_flag"][:], bad_flags).astype(np.int64)
            m = ((lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
                 & ((fl & bad_flags) == 0) & (spd >= SPD_MIN) & (spd <= SPD_MAX)
                 & np.isfinite(dr) & (dr >= 0) & (dr <= 360) & np.isfinite(tm))
            if m.any():
                ch["lat"].append(np.round(np.round(lat[m] / GRID_STEP) * GRID_STEP, 3))
                ch["lon"].append(np.round(np.round(lon[m] / GRID_STEP) * GRID_STEP, 3))
                ch["speed"].append(spd[m]); ch["dir_to"].append(dr[m]); ch["time"].append(tm[m])
        except Exception as exc:
            bad += 1
            if bad <= 3:
                print(f"[gio] bo qua file loi {os.path.basename(fp)}: {exc}")
    print(f"[gio] file loi/bo qua: {bad}/{len(files)}")
    if not ch["lat"]:
        raise SystemExit("[gio] Khong co quan sat hop le trong khung.")
    df = pd.DataFrame({
        "time": pd.to_datetime(np.concatenate(ch["time"]), unit="s", origin="1990-01-01"),
        "lat": np.concatenate(ch["lat"]), "lon": np.concatenate(ch["lon"]),
        "speed": np.concatenate(ch["speed"]), "dir_to": np.concatenate(ch["dir_to"]),
    })
    df.to_csv(cp, index=False)
    print(f"[gio] Da luu cache {os.path.basename(cp)} ({len(df):,} dong)")
    return df


def prepare_obs(df: pd.DataFrame, geo: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(geo[["lat", "lon"]], on=["lat", "lon"], how="inner")
    df = df.sort_values("time").reset_index(drop=True)
    th = np.radians(df["dir_to"].values)          # wind_to_direction: 0 = thoi ve Bac
    df["u"] = df["speed"].values * np.sin(th)
    df["v"] = df["speed"].values * np.cos(th)
    df["month"] = df["time"].dt.month
    return df


# ------------------------------------------------------------------------------
# 3. CHI SO
# ------------------------------------------------------------------------------
def build_swaths(df: pd.DataFrame) -> pd.DataFrame:
    """Gom luot quet, gop trung (luot, o), tru gio TB khu vuc cung luot quet."""
    sid = (df["time"].diff().dt.total_seconds().fillna(0.0) > SWATH_GAP_SEC).cumsum()
    d = df.assign(swath=sid.values)
    n_all = d["swath"].nunique()
    sw = d.groupby(["swath", "lat", "lon"], as_index=False).agg(
        speed=("speed", "mean"), u=("u", "mean"), v=("v", "mean"), time=("time", "min"))
    n_dup = len(d) - len(sw)
    sw = sw[sw.groupby("swath")["lat"].transform("count") >= MIN_CELLS_PER_SWATH].copy()
    ref = sw.groupby("swath")[["speed", "u", "v"]].transform("mean")
    sw["du"], sw["dv"], sw["dspd"] = sw["u"] - ref["u"], sw["v"] - ref["v"], sw["speed"] - ref["speed"]
    sw["month"] = sw["time"].dt.month
    print(f"[gio] Luot quet giu {sw['swath'].nunique()}/{n_all} | gop trung bo {n_dup:,} dong | "
          f"o/luot trung vi {sw.groupby('swath').size().median():.0f}")
    return sw


def swath_indices(sw: pd.DataFrame) -> pd.DataFrame:
    g = sw.groupby(["lat", "lon"])
    return pd.DataFrame({
        "n_swaths": g["du"].count(),
        "fluct": np.sqrt(g["du"].var() + g["dv"].var()),
        "bias_vec": np.hypot(g["du"].mean(), g["dv"].mean()),
        "sd_dspd": g["dspd"].std(),
        "wind_mean": g["speed"].mean(),
    }).reset_index()


def monthly_spd_std(df: pd.DataFrame) -> pd.DataFrame:
    """Do lech chuan toc do TRONG thang, trung binh co trong so theo so mau (da bo chenh lech giua cac thang)."""
    m = df.groupby(["lat", "lon", "month"], as_index=False).agg(n=("speed", "count"), s=("speed", "std"))
    m = m[m["n"] >= MIN_N_MONTH]
    m["ws"] = m["n"] * m["s"]
    o = m.groupby(["lat", "lon"], as_index=False).agg(n=("n", "sum"), ws=("ws", "sum"))
    o["spd_std_m"] = o["ws"] / o["n"]
    return o[["lat", "lon", "spd_std_m"]]


def zscore(s: pd.Series, ref: pd.Series) -> pd.Series:
    """z-score voi trung binh/do lech tinh tren cac dong ref=True; dong ngoai ref = NaN neu ref khong phai toan bo."""
    x = s[ref]
    sd = x.std(ddof=0)
    z = (s - x.mean()) / sd if sd and np.isfinite(sd) else pd.Series(np.nan, index=s.index)
    return z.where(ref)


# ------------------------------------------------------------------------------
# 4. DO TIN CAY CHIA DOI
# ------------------------------------------------------------------------------
def reliability(df: pd.DataFrame, sw: pd.DataFrame, cand_keys: set) -> None:
    def halves(parity_sw, parity_df, with_month_std):
        out = []
        for p in (0, 1):
            s = sw[parity_sw(sw) == p]
            h = swath_indices(s).set_index(["lat", "lon"])[["n_swaths", "fluct", "bias_vec", "sd_dspd"]]
            if with_month_std:
                d = df[parity_df(df) == p]
                h = h.join(monthly_spd_std(d).set_index(["lat", "lon"]))
            out.append(h)
        idx = out[0].index.intersection(out[1].index)
        idx = idx[(out[0].loc[idx, "n_swaths"] >= 15) & (out[1].loc[idx, "n_swaths"] >= 15)]
        return out[0].loc[idx], out[1].loc[idx]

    print("\n[gio] === DO TIN CAY CHIA DOI (tuong quan Spearman | Pearson giua hai nua) ===")
    for title, ps, pd_, ms in (
        ("luot quet chan/le (lac quan: luot lien tiep cung tinh huong synop)", lambda s: s["swath"] % 2, None, False),
        ("thang chan/le (khat khe hon, nen dung so nay trong bao cao)", lambda s: s["month"] % 2, lambda d: d["month"] % 2, True),
    ):
        a, b = halves(ps, pd_, ms)
        keys = list(zip(a.index.get_level_values(0), a.index.get_level_values(1)))
        sh = np.array([k in cand_keys for k in keys])
        print(f"  -- chia theo {title}")
        for col in a.columns:
            if col == "n_swaths":
                continue
            row = []
            for name, sel in (("toan vung", np.ones(len(a), bool)), ("ung vien", sh)):
                if sel.sum() > 5:
                    sp = a.loc[sel, col].corr(b.loc[sel, col], method="spearman")
                    pe = a.loc[sel, col].corr(b.loc[sel, col])
                    row.append(f"{name} {sp:.2f}|{pe:.2f} ({sel.sum()} o)")
            print(f"     {col:10s}: " + "   ".join(row))


# ------------------------------------------------------------------------------
# 5. BAN KINH TUONG QUAN R(tau)
# ------------------------------------------------------------------------------
def to_matrix(sw: pd.DataFrame, col: str, cells: pd.DataFrame) -> np.ndarray:
    key = {(a, b): k for k, (a, b) in enumerate(zip(cells["lat"], cells["lon"]))}
    ci = np.array([key.get((a, b), -1) for a, b in zip(sw["lat"], sw["lon"])])
    ok = ci >= 0
    pid = sw["swath"].astype("category").cat.codes.values
    X = np.full((pid.max() + 1, len(cells)), np.nan)
    X[pid[ok], ci[ok]] = sw[col].values[ok]
    return X


def pair_r2(X: np.ndarray) -> np.ndarray:
    M = ~np.isnan(X)
    Xz, Mf = np.where(M, X, 0.0), M.astype(float)
    n = Mf.T @ Mf
    Sx = Xz.T @ Mf
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = Xz.T @ Xz - Sx * Sx.T / n
        vx = (Xz ** 2).T @ Mf - Sx ** 2 / n
        r2 = cov ** 2 / (vx * vx.T)
    r2[n < MIN_PAIR] = np.nan
    return r2


def dist_km(lat, lon):
    la = np.radians(lat)
    dx = (np.radians(lon)[:, None] - np.radians(lon)[None, :]) * np.cos((la[:, None] + la[None, :]) / 2)
    dy = la[:, None] - la[None, :]
    return 6371.0 * np.sqrt(dx ** 2 + dy ** 2)


def decorrelation(sw: pd.DataFrame, cells: pd.DataFrame, is_cand: np.ndarray) -> None:
    Xu, Xv = to_matrix(sw, "du", cells), to_matrix(sw, "dv", cells)
    su, sv = np.nanvar(Xu, axis=0), np.nanvar(Xv, axis=0)
    r2u, r2v = pair_r2(Xu), pair_r2(Xv)
    R2 = (su[None, :] * r2u + sv[None, :] * r2v) / (su + sv)[None, :]      # ty le phuong sai o j (u,v gop) giai thich boi o i
    R2 = 0.5 * (R2 + R2.T)                                                   # doi xung hoa de dung cho ca hai chieu
    D = dist_km(cells["lat"].values, cells["lon"].values)
    iu = np.triu_indices(len(cells), 1)
    d, r = D[iu], R2[iu]
    both_cand = (is_cand[:, None] & is_cand[None, :])[iu]
    edges = np.arange(0, R_MAX_KM + R_BIN_KM, R_BIN_KM)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (d >= lo) & (d < hi) & np.isfinite(r)
        sc = s & both_cand
        rows.append({"bin_lo": lo, "bin_hi": hi,
                     "r2_trung_vi_toan_vung": np.median(r[s]) if s.sum() >= 20 else np.nan, "n_toan_vung": int(s.sum()),
                     "r2_trung_vi_ung_vien": np.median(r[sc]) if sc.sum() >= 20 else np.nan, "n_ung_vien": int(sc.sum())})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT_DECORR, index=False)

    print("\n[gio] === r^2 TRUNG VI THEO KHOANG CACH (di thuong dong thoi) ===")
    print(tab.dropna(subset=["r2_trung_vi_toan_vung"]).round(2).to_string(index=False))
    for col, name in (("r2_trung_vi_toan_vung", "toan vung"), ("r2_trung_vi_ung_vien", "tap ung vien")):
        t = tab.dropna(subset=[col]).reset_index(drop=True)
        mid, val = (t.bin_lo + t.bin_hi).values / 2.0, t[col].values
        res = []
        for tau in TAU_LIST:
            below = np.where(val < tau)[0]
            if len(below) == 0:
                res.append(f"R({tau})>{R_MAX_KM} km")
            elif below[0] == 0:
                res.append(f"R({tau})<{mid[0]:.0f} km")
            else:
                k = below[0]
                res.append(f"R({tau})={mid[k-1] + (val[k-1]-tau) / (val[k-1]-val[k]) * (mid[k]-mid[k-1]):.0f} km")
        print(f"[gio] Ban kinh tuong quan ({name}): " + " | ".join(res))
    print("      Luu y: khoang cach xa (>150 km) co the tang tro lai do ta tru gio TB khu vuc; R(tau) chi lay lan giam DAU TIEN.")


# ------------------------------------------------------------------------------
# 6. MAIN
# ------------------------------------------------------------------------------
def main():
    t0 = time.time()
    if not os.path.exists(GEO_CSV):
        raise SystemExit(f"Khong thay {GEO_CSV}. Chay xu_ly_dia_ly.py truoc.")
    geo = pd.read_csv(GEO_CSV, encoding="utf-8-sig")
    box = (geo.lat.min(), geo.lat.max(), geo.lon.min(), geo.lon.max())
    print(f"[gio] Khung (lay tu file dia ly): {box[0]}-{box[1]}N, {box[2]}-{box[3]}E | loc co mua: {FILTER_RAIN}")

    df = prepare_obs(read_raw_ascat(box), geo)
    print(f"[gio] Quan sat tren bien hop le: {len(df):,}")
    m2s = {**{m: "NE" for m in (11, 12, 1, 2, 3)}, **{m: "SW" for m in (6, 7, 8, 9)}, **{m: "TRANS" for m in (4, 5, 10)}}
    print("[gio] Toc do TB theo mua (mo ta, m/s): " +
          ", ".join(f"{k} {v:.2f}" for k, v in df.groupby(df['month'].map(m2s))["speed"].mean().items()))

    sw = build_swaths(df)
    idx = swath_indices(sw)
    idx = idx[idx["n_swaths"] >= MIN_SWATHS_PER_CELL]
    extra = monthly_spd_std(df).merge(
        df.groupby(["lat", "lon"], as_index=False).agg(obs_count=("speed", "count"), spd_p95=("speed", lambda x: np.percentile(x, 95))),
        on=["lat", "lon"])
    out = geo.merge(idx, on=["lat", "lon"], how="inner").merge(extra, on=["lat", "lon"], how="left")
    out = out.sort_values(["lat", "lon"]).reset_index(drop=True)
    out.insert(0, "station_id", [f"s_{i:03d}" for i in range(len(out))])

    out["is_candidate"] = (out["depth_m"] <= DEPTH_MAX_M) & (out["dist_coast_km"] <= DIST_CAP_KM)
    ref = out["is_candidate"] if Z_REFERENCE == "candidate" else pd.Series(True, index=out.index)
    out["z_fluct"] = zscore(out["fluct"], ref)
    out["z_spd_std_m"] = zscore(out["spd_std_m"], ref)
    for w in W_WEIGHTS:
        out[f"score_w{int(round(w * 100)):03d}"] = w * out["z_fluct"] + (1 - w) * out["z_spd_std_m"]
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    cand = out[out["is_candidate"]]
    print(f"\n[gio] O dung duoc: {len(out)} | ung vien (<= {DEPTH_MAX_M:.0f} m va <= {DIST_CAP_KM:.0f} km): {len(cand)} "
          f"(<= 50 m: {int((cand.depth_m <= 50).sum())}) | z-score tren: {Z_REFERENCE}")
    bands = pd.cut(out["dist_coast_km"], [0, 30, 60, 100, 150, 1e9])
    print("[gio] So o theo khoang cach bo (km):", out.groupby(bands, observed=False).size().to_dict())
    print("[gio] Tuong quan trong tap ung vien:")
    print(cand[["fluct", "bias_vec", "sd_dspd", "spd_std_m", "spd_p95", "wind_mean", "dist_coast_km", "depth_m"]]
          .corr().round(2).to_string())

    keys = set(zip(cand["lat"], cand["lon"]))
    reliability(df, sw, keys)
    decorrelation(sw, out[["lat", "lon"]], out["is_candidate"].values)
    print(f"\n[gio] Xong sau {time.time() - t0:.1f}s -> {OUT_CSV}, {OUT_DECORR}")


if __name__ == "__main__":
    main()