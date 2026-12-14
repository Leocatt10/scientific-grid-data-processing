# ==============================================================================
# FILE 1: XU LY DU LIEU DIA LY - KHOANG CACH BO, DO SAU, DANH DAU O UNG VIEN
# Dau ra: dia_ly_ung_vien.csv
# Can: geopandas, shapely, netCDF4 ; ne_10m_land/ne_10m_land.shp ; gebco_khu_vuc.nc phu KHUNG MOI
# ==============================================================================

import os
import time
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# 1. CAU HINH
# ------------------------------------------------------------------------------
# khung nghiên cứu: 8-11N, 105.5-109.5E
LAT_MIN, LAT_MAX = 8.0, 11.0    
LON_MIN, LON_MAX = 105.5, 109.5
GRID_STEP = 0.125 # bước lưới 0.125 độ (~13.9 km) mỗi ô

BASE_DIR = os.environ.get("DT_DIR", os.path.dirname(os.path.abspath(__file__)))
LAND_PATH = os.path.join(BASE_DIR, "ne_10m_land", "ne_10m_land.shp")
GEBCO_PATH = os.path.join(BASE_DIR, "gebco_2026.nc")
OUT_CSV = os.path.join(BASE_DIR, "dia_ly_ung_vien.csv")

LAND_BBOX = (102.0, 5.0, 116.0, 18.0)      # shapefile đất liền, đọc rộng hơn khung nghiên cứu tránh lỗi đường bờ giả
CRS_PROJ = "+proj=aeqd +lat_0=9.5 +lon_0=107.5 +datum=WGS84 +units=m"   # tâm khung
# khoảng cách bờ chỉ tính tới đất liền (> MAINLAND_MIN_KM2)
MAINLAND_ONLY = True      # False(khi tính cả đảo lớn như Côn Đảo, Phú Quý,...)
MAINLAND_MIN_KM2 = 1000.0

DEPTH_LIMITS_M = (50.0, 60.0)               # tao hai cot co: is_shallow_50m, is_shallow_60m
DIST_CAP_KM = 150.0                         # gioi han khoang cach bo da chot

# Tram hien huu (toa do xap xi) - de lam moc "tram co dinh" va nhan biet o nhiem dao
EXISTING_STATIONS = {"phu_quy": (10.52, 108.93), "con_dao": (8.69, 106.61)}


# ------------------------------------------------------------------------------
# 2. HAM
# ------------------------------------------------------------------------------

# KHOANG CACH BO

def build_sea_grid() -> pd.DataFrame:
    import geopandas as gpd
    from shapely.geometry import box
    from shapely.ops import unary_union

    # Tạo lưới đều 0.125 độ
    lats = np.round(np.arange(LAT_MIN, LAT_MAX + 1e-9, GRID_STEP), 3)
    lons = np.round(np.arange(LON_MIN, LON_MAX + 1e-9, GRID_STEP), 3)
    glat, glon = np.meshgrid(lats, lons, indexing="ij")
    df_grid = pd.DataFrame({"lat": glat.ravel(), "lon": glon.ravel()})

    land = gpd.read_file(LAND_PATH, bbox=LAND_BBOX)
    land = land.clip(box(*LAND_BBOX))
    land_p = land.to_crs(CRS_PROJ).explode(index_parts=False)
    land_p["area_km2"] = land_p.geometry.area / 1e6

    land_all = unary_union(land_p.geometry)
    coast_src = land_p[land_p.area_km2 > MAINLAND_MIN_KM2] if MAINLAND_ONLY else land_p
    coast_line = unary_union(coast_src.geometry).boundary

    pts = gpd.GeoDataFrame(
        df_grid, geometry=gpd.points_from_xy(df_grid["lon"], df_grid["lat"]), crs="EPSG:4326"
    ).to_crs(CRS_PROJ)

    on_land = pts.geometry.within(land_all).values
    out = df_grid.copy()
    out["dist_coast_km"] = pts.geometry.distance(coast_line).values / 1000.0
    out["dist_land_any_km"] = pts.geometry.distance(land_all).values / 1000.0   # ke ca dao nho
    for name, (la, lo) in EXISTING_STATIONS.items():
        p = gpd.GeoSeries(gpd.points_from_xy([lo], [la]), crs="EPSG:4326").to_crs(CRS_PROJ).iloc[0]
        out[f"dist_{name}_km"] = pts.geometry.distance(p).values / 1000.0

    out = out[~on_land].reset_index(drop=True)
    print(f"[dia_ly] Luoi {len(df_grid)} diem | tren dat lien/dao: {int(on_land.sum())} | tren bien: {len(out)}")
    return out

# DO SAU

def median_depth_grid(g_lat, g_lon, g_elev, lats, lons, half):
    """Do sau (m, duong) trung vi trong o [lat-half, lat+half] x [lon-half, lon+half]. g_lat, g_lon tang dan."""
    depth = np.full(len(lats), np.nan)
    for k, (la, lo) in enumerate(zip(lats, lons)):
        i0, i1 = np.searchsorted(g_lat, la - half, "left"), np.searchsorted(g_lat, la + half, "right")
        j0, j1 = np.searchsorted(g_lon, lo - half, "left"), np.searchsorted(g_lon, lo + half, "right")
        if i1 > i0 and j1 > j0:
            depth[k] = -np.nanmedian(g_elev[i0:i1, j0:j1])
    return depth


def attach_gebco_depth(df_sea: pd.DataFrame) -> pd.DataFrame:
    import netCDF4 as nc
    half = GRID_STEP / 2.0
    with nc.Dataset(GEBCO_PATH, "r") as ds:
        vname = next((v for v in ("elevation", "z", "Band1") if v in ds.variables), None)
        if vname is None:
            raise KeyError(f"Khong thay bien do cao GEBCO. Cac bien co: {list(ds.variables)}")
        g_lat = np.ma.filled(ds.variables["lat"][:], np.nan).astype(float)
        g_lon = np.ma.filled(ds.variables["lon"][:], np.nan).astype(float)
        g_elev = np.ma.filled(ds.variables[vname][:], np.nan).astype(float)
    if g_lat[0] > g_lat[-1]:
        g_lat, g_elev = g_lat[::-1], g_elev[::-1, :]

    if (g_lat.min() > LAT_MIN - half or g_lat.max() < LAT_MAX + half
            or g_lon.min() > LON_MIN - half or g_lon.max() < LON_MAX + half):
        raise SystemExit(
            f"[dia_ly] GEBCO chi phu lat {g_lat.min():.2f}-{g_lat.max():.2f}, lon {g_lon.min():.2f}-{g_lon.max():.2f}, "
            f"khong du cho khung {LAT_MIN}-{LAT_MAX}N, {LON_MIN}-{LON_MAX}E. Hay tai lai GEBCO cho khung moi.")

    depth = median_depth_grid(g_lat, g_lon, g_elev, df_sea["lat"].values, df_sea["lon"].values, half)
    if np.isnan(depth).any():
        raise SystemExit("[dia_ly] Co diem bien khong lay duoc do sau GEBCO.")
    out = df_sea.copy()
    out["depth_m"] = np.clip(depth, 0.0, None)
    for d in DEPTH_LIMITS_M:
        out[f"is_shallow_{int(d)}m"] = out["depth_m"] <= d
    out["trong_150km"] = out["dist_coast_km"] <= DIST_CAP_KM
    return out


def report(df: pd.DataFrame) -> None:
    print(f"[dia_ly] Khoang cach bo: {df.dist_coast_km.min():.1f} - {df.dist_coast_km.max():.1f} km | "
          f"do sau: trung vi {df.depth_m.median():.0f} m, max {df.depth_m.max():.0f} m")
    print("[dia_ly] So o ung vien (nong va trong 150 km bo):")
    for d in DEPTH_LIMITS_M:
        s = df[df[f"is_shallow_{int(d)}m"]]
        c = s[s.trong_150km]
        print(f"    <= {d:.0f} m: {len(s):4d} o | trong 150 km: {len(c):4d} o | "
              f"cach bo {c.dist_coast_km.min():.0f}-{c.dist_coast_km.max():.0f} km")
    # hieu ung cat khung: o ung vien nam o hang/cot ngoai cung cua khung
    d = DEPTH_LIMITS_M[-1]
    c = df[df[f"is_shallow_{int(d)}m"] & df.trong_150km]
    edges = {"bien Nam": (c.lat == LAT_MIN).sum(), "bien Bac": (c.lat == LAT_MAX).sum(),
             "bien Tay": (c.lon == LON_MIN).sum(), "bien Dong": (c.lon == LON_MAX).sum()}
    print(f"[dia_ly] O ung vien <= {d:.0f} m nam SAT BIEN khung: " + ", ".join(f"{k} {v}" for k, v in edges.items()))
    print("         (so lon = them nong van keo dai ra ngoai khung -> hieu ung cat khung, ghi vao han che)")


def main():
    t0 = time.time()
    df = attach_gebco_depth(build_sea_grid())
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    report(df)
    print(f"[dia_ly] Xong sau {time.time() - t0:.1f}s -> {OUT_CSV}")


if __name__ == "__main__":
    main()
