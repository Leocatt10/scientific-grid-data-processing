"""
ve_ban_do.py - VE BAN DO KET QUA TU DU LIEU THAT (khong dung anh AI).

Doc (cung thu muc, hoac thu muc DT_DIR):
    gebco_2026.nc (hoac gebco*.nc)    do sau / do cao
    r2_cells.csv, r2_matrix.npy        tu chuan_bi_r2.py (ma tran r^2 da chan r < 0)
    ket_qua_pmedian_2.csv | ket_qua_pmedian.csv   tu giai_pmedian.py (cac tram toi uu K = 1..5)
    chi_so_gio.csv                     tu xu_ly_gio_ascat.py (wind_mean, fluct)
    dia_ly_ung_vien.csv                (khong bat buoc) de ve duong cach bo va o thieu du lieu
    obs_long_*_rain0.csv               (khong bat buoc) de ve gio theo mua
    ne_10m_land/ne_10m_land.shp        (khong bat buoc, can geopandas) cho ban do dinh vi

Ghi vao thu muc ban_do/:
    ban_do_1_khu_vuc.png      khu vuc nghien cuu: do sau, o ung vien, duong cach bo, tram dao hien huu
    ban_do_2_truong_gio.png   toc do gio TB va bien dong di thuong dong thoi (fluct)
    ban_do_3_ket_qua_K3.png   ket qua K = 3 (vung tai tao theo tung tram)
    ban_do_4_so_sanh_K.png    K = 2..5
    hinh_5_duong_cong_K.png   % phuong sai tai tao theo K va do tang them (khong phai ban do)
    ban_do_6_gio_theo_mua.png toc do + huong gio TB mua Dong Bac / Tay Nam

Can: numpy, pandas, matplotlib, va netCDF4 HOAC scipy (neu file GEBCO la NetCDF cu).
"""
import glob
import os
import traceback

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap, to_rgb
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator

# ------------------------------------------------------------------------------
# CAU HINH
# ------------------------------------------------------------------------------
BASE_DIR = os.environ.get("DT_DIR", os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "ban_do")
DPI = int(os.environ.get("DPI", 300))

LAT0, LAT1, LON0, LON1 = 8.0, 11.0, 105.5, 109.5      # khung nghien cuu (tam o o luoi)
STEP = 0.125                                          # buoc luoi ASCAT (do)
EXTENT = [LON0 - STEP / 2, LON1 + STEP / 2, LAT0 - STEP / 2, LAT1 + STEP / 2]   # de ve tron cac o ngoai cung

DEPTH_MAX_M, DIST_CAP_KM = 60.0, 150.0
K_MAIN = 3
K_PANELS = [2, 3, 4, 5]
EXISTING = {"Phú Quý": (10.52, 108.93), "Côn Đảo": (8.69, 106.61)}     # tram dao hien huu (xap xi)
PLACES = [("Cần Thơ", 105.78, 10.03), ("Bạc Liêu", 105.72, 9.29), ("TP. HCM", 106.70, 10.78),
          ("Vũng Tàu", 107.08, 10.35), ("Phan Thiết", 108.10, 10.93)]
SEASONS = {"NE": ("Mùa gió Đông Bắc (tháng 11–3)", [11, 12, 1, 2, 3]),
           "SW": ("Mùa gió Tây Nam (tháng 6–9)", [6, 7, 8, 9])}

R2_MIN_SHOW, R2_FULL = 0.15, 0.60        # o chi duoc to mau neu r^2 voi tram gan nhat >= R2_MIN_SHOW; dam nhat khi >= R2_FULL
STATION_COLORS = ["#d7301f", "#e6850e", "#7b3fb0", "#14967a", "#1f5fa8"]
DAU_PHAY = False                          # True: so thap phan dung dau phay (1,5) thay vi dau cham (1.5)

SEA_BOUNDS = [0, 20, 40, 60, 100, 200, 500, 1000, 4000]
SEA_COLORS = ["#eaf6fb", "#d6eef8", "#bde3f3", "#98cfe8", "#6fb4da", "#4d93c6", "#2f6cab", "#1c4a85"]
SEA_LABELS = ["0", "20", "40", "60", "100", "200", "500", "1000", ">1000"]
LAND_BOUNDS = [0, 5, 20, 50, 100, 200, 500, 3000]
LAND_COLORS = ["#cfe3b4", "#bcd99c", "#d9e0a0", "#e8dca3", "#dcc58c", "#c8a876", "#ab8a68"]


def fmt(x, d=2):
    s = f"{x:.{d}f}"
    return s.replace(".", ",") if DAU_PHAY else s


def find(*names):
    for n in names:
        p = os.path.join(BASE_DIR, n)
        if os.path.exists(p):
            return p
    return None


def find_glob(pattern):
    g = sorted(glob.glob(os.path.join(BASE_DIR, pattern)))
    return g[-1] if g else None


# ------------------------------------------------------------------------------
# DOC DU LIEU
# ------------------------------------------------------------------------------
def load_gebco(path):
    try:
        import netCDF4 as nc
        with nc.Dataset(path, "r") as ds:
            vn = next((v for v in ("elevation", "z", "Band1") if v in ds.variables), None)
            lat = np.ma.filled(ds.variables["lat"][:], np.nan).astype(float)
            lon = np.ma.filled(ds.variables["lon"][:], np.nan).astype(float)
            z = np.ma.filled(ds.variables[vn][:], np.nan).astype(float)
    except ImportError:
        from scipy.io import netcdf_file          # du phong: file GEBCO dang NetCDF3
        with netcdf_file(path, mmap=False) as ds:
            vn = next((v for v in ("elevation", "z", "Band1") if v in ds.variables), None)
            lat = np.array(ds.variables["lat"][:], dtype=float)
            lon = np.array(ds.variables["lon"][:], dtype=float)
            z = np.array(ds.variables[vn][:], dtype=float)
        z[z <= -32767] = np.nan
    if lat[0] > lat[-1]:
        lat, z = lat[::-1], z[::-1, :]
    m = 0.3
    ii = np.where((lat >= LAT0 - m) & (lat <= LAT1 + m))[0]
    jj = np.where((lon >= LON0 - m) & (lon <= LON1 + m))[0]
    z = np.nan_to_num(z[np.ix_(ii, jj)], nan=-1.0)
    return {"lat": lat[ii], "lon": lon[jj], "elev": z}


def elev_at(gb, la, lo):
    return gb["elev"][np.abs(gb["lat"] - la).argmin(), np.abs(gb["lon"] - lo).argmin()]


def grid_axes():
    lats = np.round(np.arange(LAT0, LAT1 + 1e-9, STEP), 3)
    lons = np.round(np.arange(LON0, LON1 + 1e-9, STEP), 3)
    return lats, lons


def grid_index(df):
    ii = np.rint((df["lat"].values - LAT0) / STEP).astype(int)
    jj = np.rint((df["lon"].values - LON0) / STEP).astype(int)
    return ii, jj


def to_grid(df, col):
    lats, lons = grid_axes()
    Z = np.full((len(lats), len(lons)), np.nan)
    ii, jj = grid_index(df)
    Z[ii, jj] = df[col].values
    return np.ma.masked_invalid(Z)


# ------------------------------------------------------------------------------
# NEN BAN DO
# ------------------------------------------------------------------------------
def make_rgb(gb, mode):
    """mode 'full': do sau theo dai mau; 'muted': nen nhat de noi bat du lieu ve len tren."""
    lat, lon, elev = gb["lat"], gb["lon"], gb["elev"]
    land = elev > 0
    land_cmap, land_norm = ListedColormap(LAND_COLORS), BoundaryNorm(LAND_BOUNDS, len(LAND_COLORS))
    land_rgb = land_cmap(land_norm(np.clip(elev, 0, 2999)))[..., :3]
    if mode == "full":
        sea_cmap, sea_norm = ListedColormap(SEA_COLORS), BoundaryNorm(SEA_BOUNDS, len(SEA_COLORS))
        sea_rgb = sea_cmap(sea_norm(np.clip(-elev, 0, 3999)))[..., :3]
    else:
        sea_rgb = np.broadcast_to(np.array(to_rgb("#edf4f8")), land_rgb.shape)
        land_rgb = 0.45 * land_rgb + 0.55 * np.ones(3)
    dx = float(np.median(np.diff(lon))) * 111320.0 * np.cos(np.radians(0.5 * (LAT0 + LAT1)))
    dy = float(np.median(np.diff(lat))) * 110574.0
    shaded = LightSource(azdeg=315, altdeg=40).shade_rgb(land_rgb, np.where(land, elev, 0.0),
                                                         vert_exag=4, dx=dx, dy=dy, blend_mode="soft")
    rgb = np.where(land[..., None], shaded, sea_rgb)
    return np.clip(rgb, 0, 1)


def draw_base(ax, gb, mode="full"):
    lat, lon, elev = gb["lat"], gb["lon"], gb["elev"]
    ax.imshow(make_rgb(gb, mode), extent=[lon.min(), lon.max(), lat.min(), lat.max()], origin="lower",
              interpolation="bilinear", aspect="auto", zorder=1)
    ax.contour(lon, lat, elev, levels=[0], colors="black", linewidths=0.6, zorder=6)
    full = mode == "full"
    c60 = ax.contour(lon, lat, elev, levels=[-DEPTH_MAX_M], colors="#0b3c6e", linewidths=1.0 if full else 0.5,
                     alpha=1.0 if full else 0.55, zorder=5)
    ax.contour(lon, lat, elev, levels=[-200], colors="#35618f", linewidths=0.5 if full else 0.35,
               alpha=1.0 if full else 0.5, zorder=5)
    if full:
        ax.clabel(c60, fmt=lambda v: f"{-v:.0f} m", fontsize=6.5, inline=True)


def setup_axes(ax):
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_aspect(1.0 / np.cos(np.radians(0.5 * (LAT0 + LAT1))))
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}°E"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}°N"))
    ax.tick_params(labelsize=8.5)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#7f8c95", alpha=0.6, zorder=7)


def halo(txt, lw=2.2):
    txt.set_path_effects([pe.withStroke(linewidth=lw, foreground="white")])


def add_places(ax):
    for name, x, y in PLACES:
        ax.plot(x, y, "o", color="black", markersize=3, zorder=12)
        halo(ax.text(x + 0.04, y + 0.03, name, fontsize=8, zorder=12))


def add_existing(ax, size=9):
    for name, (la, lo) in EXISTING.items():
        ax.plot(lo, la, "D", color="#0b7ab8", mec="white", mew=1.0, markersize=size, zorder=13)
        halo(ax.text(lo + 0.06, la + 0.05, name, fontsize=8, fontweight="bold", color="#0a4f78", zorder=13))


def add_scalebar(ax, lon=105.62, lat=10.33, km=100):
    seg = (km / 2) / (111.32 * np.cos(np.radians(lat)))
    ax.add_patch(Rectangle((lon - 0.06, lat - 0.07), 2 * seg + 0.42, 0.22, fc="white", alpha=0.75, ec="none", zorder=14))
    ax.add_patch(Rectangle((lon, lat), seg, 0.045, fc="black", ec="black", lw=0.8, zorder=15))
    ax.add_patch(Rectangle((lon + seg, lat), seg, 0.045, fc="white", ec="black", lw=0.8, zorder=15))
    for k, lab in enumerate(["0", f"{km // 2}", f"{km} km"]):
        ax.text(lon + k * seg, lat + 0.07, lab, ha="left" if k == 2 else "center", fontsize=7, zorder=15)


def add_north(ax, lon=105.78, lat=10.55):
    ax.annotate("", xy=(lon, lat + 0.27), xytext=(lon, lat), zorder=15,
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4))
    ax.text(lon, lat + 0.31, "B", ha="center", va="bottom", fontsize=9, fontweight="bold", zorder=15)


def decorate(ax, places=True):
    if places:
        add_places(ax)
    add_scalebar(ax)
    add_north(ax)


def depth_colorbar(fig, ax, shrink=0.8):
    cmap, norm = ListedColormap(SEA_COLORS), BoundaryNorm(SEA_BOUNDS, len(SEA_COLORS))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, ticks=SEA_BOUNDS, fraction=0.035, pad=0.02,
                      shrink=shrink, spacing="uniform")
    cb.ax.set_yticklabels(SEA_LABELS, fontsize=8)
    cb.ax.invert_yaxis()
    cb.set_label("Độ sâu đáy biển (m)", fontsize=9)
    return cb


def credit(fig, text="Nguồn: ASCAT L2 Coastal 2024 (MetOp-B/-C, 12.5 km), GEBCO_2026, Natural Earth. Khoảng cách bờ chỉ tính tới đất liền."):
    """Dat dong nguon NGAY DUOI cung cua moi thu da ve (goi cuoi cung, truoc save)."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    fig.text((bb.x0 + bb.x1) / 2 / w, (bb.y0 - 0.06) / h, text, ha="center", va="top", fontsize=7, color="#555555")


def add_inset(ax):
    """Ban do dinh vi (can geopandas + ne_10m_land). Khong co thi bo qua."""
    try:
        import geopandas as gpd
        shp = os.path.join(BASE_DIR, "ne_10m_land", "ne_10m_land.shp")
        if not os.path.exists(shp):
            print("[ban_do] Bo ban do dinh vi: khong thay ne_10m_land/ne_10m_land.shp")
            return
        land = gpd.read_file(shp, bbox=(98, 2, 120, 26))
        ia = ax.inset_axes([0.70, 0.03, 0.28, 0.33])
        ia.set_facecolor("#eaf3f8")
        land.plot(ax=ia, color="#d5dcc6", edgecolor="#7a8570", linewidth=0.3)
        ia.add_patch(Rectangle((LON0, LAT0), LON1 - LON0, LAT1 - LAT0, fill=False, ec="red", lw=1.3))
        ia.set_xlim(98, 120); ia.set_ylim(2, 26); ia.set_aspect("auto")
        ia.set_xticks([]); ia.set_yticks([])
        ia.text(113, 14, "BIỂN ĐÔNG", fontsize=6.5, style="italic", color="#35618f", ha="center")
        ia.text(104, 21, "VIỆT NAM", fontsize=6, color="#555555", ha="center")
    except Exception as exc:
        print(f"[ban_do] Bo ban do dinh vi ({exc})")


# ------------------------------------------------------------------------------
# TINH TOAN PHU TRO
# ------------------------------------------------------------------------------
def stations_for(pm, K):
    d = pm[pm["K"] == K].sort_values("lat").reset_index(drop=True)
    return d


def reconstruct(R, w, idxs):
    M = R[list(idxs)]
    assign, best = M.argmax(axis=0), M.max(axis=0)
    contrib = np.array([(best * w)[assign == k].sum() / w.sum() for k in range(len(idxs))])
    return assign, best, contrib


def rgba_assign(cells, assign, best, colors):
    lats, lons = grid_axes()
    A = np.zeros((len(lats), len(lons), 4))
    ii, jj = grid_index(cells)
    for n in range(len(cells)):
        if best[n] < R2_MIN_SHOW:
            continue
        al = 0.25 + 0.65 * np.clip((best[n] - R2_MIN_SHOW) / (R2_FULL - R2_MIN_SHOW), 0, 1)
        A[ii[n], jj[n]] = (*to_rgb(colors[assign[n]]), al)
    return A


def plot_stars(ax, st, colors, labels=None, size=17):
    for k, r in st.iterrows():
        ax.plot(r["lon"], r["lat"], "*", mfc="white", mec="black", mew=1.2, markersize=size, zorder=16)
        if labels is not None:
            t = ax.annotate(labels[k], (r["lon"], r["lat"]), xytext=(9, -3), textcoords="offset points",
                            fontsize=7.5, fontweight="bold", zorder=17)
            halo(t)


# ------------------------------------------------------------------------------
# HINH 1: KHU VUC NGHIEN CUU
# ------------------------------------------------------------------------------
def fig1(gb, cells, geo):
    fig, ax = plt.subplots(figsize=(10.5, 8))
    draw_base(ax, gb, "full")
    setup_axes(ax)
    # phan lop cac o
    usable = set(zip(cells["lat"].round(3), cells["lon"].round(3)))
    lats, lons = grid_axes()
    cls = np.full((len(lats), len(lons)), np.nan)
    if geo is not None:
        ii, jj = grid_index(geo)
        for n, (la, lo, dep) in enumerate(zip(geo["lat"], geo["lon"], geo["depth_m"])):
            if (round(la, 3), round(lo, 3)) not in usable and elev_at(gb, la, lo) <= 0:
                cls[ii[n], jj[n]] = 1            # khong du du lieu ASCAT (sat bo / sat dao)
        # duong cach bo
        D = to_grid(geo, "dist_coast_km")
        cs = ax.contour(lons, lats, D, levels=[50, 100, 150], colors="#4a4a4a", linestyles="--", linewidths=0.8, zorder=8)
        ax.clabel(cs, fmt=lambda v: f"{v:.0f} km", fontsize=6.5)
    ii, jj = grid_index(cells)
    shallow_far = (cells["depth_m"].values <= DEPTH_MAX_M) & (~cells["is_candidate"].values)
    cls[ii[shallow_far], jj[shallow_far]] = 2
    cls[ii[cells["is_candidate"].values], jj[cells["is_candidate"].values]] = 3
    cmap = ListedColormap([(0.55, 0.55, 0.55, 0.30), (0.45, 0.50, 0.55, 0.40), (0.93, 0.50, 0.08, 0.65)])
    ax.imshow(np.ma.masked_invalid(cls), cmap=cmap, vmin=0.5, vmax=3.5, extent=EXTENT, origin="lower",
              interpolation="nearest", aspect="auto", zorder=4)
    add_existing(ax)
    decorate(ax)
    ax.add_patch(Rectangle((LON0, LAT0), LON1 - LON0, LAT1 - LAT0, fill=False, ec="#c0392b", lw=1.4, ls="--", zorder=9))
    add_inset(ax)
    depth_colorbar(fig, ax)
    n_c = int(cells["is_candidate"].sum())
    n_f = int(shallow_far.sum())
    handles = [Patch(fc=(0.93, 0.50, 0.08, 0.65), ec="none", label=f"Ô ứng viên (≤ {DEPTH_MAX_M:.0f} m và ≤ {DIST_CAP_KM:.0f} km từ bờ): {n_c} ô"),
               Patch(fc=(0.45, 0.50, 0.55, 0.40), ec="none", label=f"Nông ≤ {DEPTH_MAX_M:.0f} m nhưng xa bờ > {DIST_CAP_KM:.0f} km: {n_f} ô"),
               Patch(fc=(0.55, 0.55, 0.55, 0.30), ec="none", label="Ô biển không đủ dữ liệu ASCAT (sát bờ/sát đảo)"),
               Line2D([], [], color="#0b3c6e", lw=1.0, label=f"Đường đẳng sâu {DEPTH_MAX_M:.0f} m"),
               Line2D([], [], color="#4a4a4a", lw=0.8, ls="--", label="Khoảng cách tới bờ đất liền (50/100/150 km)"),
               Line2D([], [], marker="D", color="#0b7ab8", mec="white", ls="", markersize=8, label="Trạm đảo hiện hữu (Phú Quý, Côn Đảo)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=8, frameon=False)
    ax.set_title(f"Khu vực nghiên cứu và tập ô ứng viên đặt trạm ({LAT0}–{LAT1}°N, {LON0}–{LON1}°E)", fontsize=12, fontweight="bold")
    credit(fig)
    save(fig, "ban_do_1_khu_vuc.png")


# ------------------------------------------------------------------------------
# HINH 2: TRUONG GIO
# ------------------------------------------------------------------------------
def fig2(gb, idx_df, st_main):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    spec = [("wind_mean", "A. Tốc độ gió trung bình năm 2024", "YlOrRd", "Tốc độ gió trung bình (m/s)"),
            ("fluct", "B. Biến động gió dị thường đồng thời (fluct)", "viridis", "fluct = √(σ²u + σ²v) (m/s)")]
    for ax, (col, title, cmap, lab) in zip(axes, spec):
        draw_base(ax, gb, "muted")
        setup_axes(ax)
        im = ax.imshow(to_grid(idx_df, col), cmap=cmap, extent=EXTENT, origin="lower", interpolation="nearest",
                       aspect="auto", zorder=4, alpha=0.95)
        add_existing(ax, 8)
        decorate(ax)
        if st_main is not None:
            ax.plot(st_main["lon"], st_main["lat"], "*", mfc="white", mec="black", mew=1.1, markersize=15, zorder=16)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, shrink=0.85)
        cb.set_label(lab, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
    axes[1].set_yticklabels([])
    fig.legend(handles=[Line2D([], [], marker="*", mfc="white", mec="black", ls="", markersize=12, label=f"Trạm tối ưu K = {K_MAIN}"),
                        Line2D([], [], marker="D", color="#0b7ab8", mec="white", ls="", markersize=8, label="Trạm đảo hiện hữu")],
               loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, -0.055, "Lưu ý: fluct lớn ở gần bờ có thể một phần do nhiễu ven bờ của ASCAT, không hoàn toàn là biến động khí tượng.",
             ha="center", fontsize=8, style="italic", color="#7a2a2a")
    credit(fig)
    save(fig, "ban_do_2_truong_gio.png")


# ------------------------------------------------------------------------------
# HINH 3 + 4: KET QUA P-MEDIAN
# ------------------------------------------------------------------------------
def result_panel(ax, gb, cells, R, w, st, detail):
    draw_base(ax, gb, "full")
    setup_axes(ax)
    colors = STATION_COLORS[:len(st)]
    assign, best, contrib = reconstruct(R, w, st["idx"].values)
    ax.imshow(rgba_assign(cells, assign, best, colors), extent=EXTENT, origin="lower", interpolation="nearest",
              aspect="auto", zorder=4)
    add_existing(ax, 8)
    decorate(ax, places=detail)
    if detail:
        labels = None
        plot_stars(ax, st, colors, labels=None)
        mid_lon, mid_lat = 0.5 * (LON0 + LON1), 0.5 * (LAT0 + LAT1)
        for k, r in st.iterrows():
            txt = (f"T{k + 1}: {r['lat']:.3f}°N, {r['lon']:.3f}°E\nsâu {r['depth_m']:.0f} m · cách bờ {r['dist_coast_km']:.0f} km"
                   f"\nđóng góp {fmt(100 * contrib[k], 1)}% phương sai")
            dx = 22 if r["lon"] < mid_lon else -22
            dy = 26 if r["lat"] < mid_lat else -34
            ax.annotate(txt, (r["lon"], r["lat"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, zorder=18,
                        ha="left" if dx > 0 else "right", va="center",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=colors[k], lw=1.4, alpha=0.93),
                        arrowprops=dict(arrowstyle="-", color=colors[k], lw=1.2))
    else:
        for k, r in st.iterrows():
            ax.plot(r["lon"], r["lat"], "*", mfc="white", mec="black", mew=1.1, markersize=13, zorder=16)
            halo(ax.annotate(f"{r['depth_m']:.0f} m", (r["lon"], r["lat"]), xytext=(8, -9), textcoords="offset points",
                             fontsize=7, fontweight="bold", zorder=17))
    return colors


def legend_result(ax, colors, n, loc="upper center", anchor=(0.5, -0.07)):
    hs = [Patch(fc=colors[k], alpha=0.75, label=f"Vùng được tái tạo tốt nhất bởi trạm T{k + 1}") for k in range(n)]
    hs.append(Line2D([], [], marker="*", mfc="white", mec="black", ls="", markersize=12, label="Vị trí trạm tối ưu"))
    hs.append(Patch(fc="#888888", alpha=0.3, label=f"Độ đậm tăng theo r² (hiện từ {fmt(R2_MIN_SHOW)}, đậm nhất ≥ {fmt(R2_FULL)}); ô không tô: r² < {fmt(R2_MIN_SHOW)}"))
    hs.append(Line2D([], [], marker="D", color="#0b7ab8", mec="white", ls="", markersize=8, label="Trạm đảo hiện hữu (không đưa vào mô hình)"))
    ax.legend(handles=hs, loc=loc, bbox_to_anchor=anchor, ncol=1, fontsize=8, frameon=False)


def fig3(gb, cells, R, w, pm):
    st = stations_for(pm, K_MAIN)
    pct = float(st["pct_giai_thich"].iloc[0])
    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    colors = result_panel(ax, gb, cells, R, w, st, detail=True)
    legend_result(ax, colors, len(st))
    depth_colorbar(fig, ax)
    ax.set_title(f"Vị trí tối ưu K = {K_MAIN} trạm (p-median liên tục)\nTái tạo {fmt(pct)}% tổng phương sai dị thường của {len(cells)} ô",
                 fontsize=12, fontweight="bold")
    credit(fig)
    save(fig, "ban_do_3_ket_qua_K3.png")


def fig4(gb, cells, R, w, pm):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11.5))
    for ax, K in zip(axes.ravel(), K_PANELS):
        st = stations_for(pm, K)
        result_panel(ax, gb, cells, R, w, st, detail=False)
        ax.set_title(f"K = {K} trạm — tái tạo {fmt(float(st['pct_giai_thich'].iloc[0]))}% phương sai", fontsize=11, fontweight="bold")
    for ax in axes[0]:
        ax.set_xticklabels([])
    for ax in axes[:, 1]:
        ax.set_yticklabels([])
    fig.legend(handles=[Patch(fc="#888888", alpha=0.35, label=f"Màu = trạm tái tạo ô đó tốt nhất; độ đậm tăng theo r² (từ {fmt(R2_MIN_SHOW)} đến ≥ {fmt(R2_FULL)})"),
                        Line2D([], [], marker="*", mfc="white", mec="black", ls="", markersize=12, label="Trạm tối ưu (nhãn: độ sâu đáy biển)"),
                        Line2D([], [], marker="D", color="#0b7ab8", mec="white", ls="", markersize=8, label="Trạm đảo hiện hữu")],
               loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.965, "So sánh phân bố trạm tối ưu khi tăng số trạm K", ha="center", fontsize=13, fontweight="bold")
    fig.text(0.5, -0.005, "Màu của từng panel chỉ phân biệt các trạm trong panel đó; không phải cùng một trạm giữa các panel.",
             ha="center", fontsize=7.5, style="italic", color="#555555")
    save(fig, "ban_do_4_so_sanh_K.png")


# ------------------------------------------------------------------------------
# HINH 5: DUONG CONG THEO K (khong phai ban do)
# ------------------------------------------------------------------------------
def fig5(pm):
    t = pm.groupby("K")["pct_giai_thich"].first().sort_index()
    ks, vals = t.index.values, t.values
    gains = np.diff(np.concatenate([[0.0], vals]))
    drops = gains[:-1] - gains[1:]
    elbow = int(ks[int(np.argmax(drops))]) if len(drops) else None      # K sau do muc tang them giam manh nhat
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bottoms = np.concatenate([[0.0], vals[:-1]])
    ax.bar(ks, gains, bottom=bottoms, width=0.55, color="#4d93c6", edgecolor="white")
    ax.plot(ks, vals, "o-", color="#1c4a85", lw=1.6)
    for k, v, g in zip(ks, vals, gains):
        ax.text(k, v + 0.9, f"{fmt(v, 1)}%", ha="center", fontsize=9, fontweight="bold")
        ax.text(k, v - g / 2, f"+{fmt(g, 1)}", ha="center", va="center", fontsize=8, color="white")
    if elbow:
        ax.axvline(elbow + 0.5, color="#c0392b", ls="--", lw=1.0)
        ax.text(elbow + 0.55, 2, f"mức tăng thêm\ngiảm mạnh nhất\nsau K = {elbow}", color="#c0392b", fontsize=8, va="bottom")
    ax.set_xticks(ks)
    ax.set_xlabel("Số trạm K")
    ax.set_ylabel("% phương sai dị thường được tái tạo")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.set_title("Hiệu quả tái tạo theo số trạm (nghiệm tối ưu chính xác)", fontsize=11, fontweight="bold")
    credit(fig, "Cột = phần tăng thêm khi thêm 1 trạm. Các nghiệm theo K không lồng nhau (không phải thêm 1 trạm vào bộ cũ).")
    save(fig, "hinh_5_duong_cong_K.png")


# ------------------------------------------------------------------------------
# HINH 6: GIO THEO MUA
# ------------------------------------------------------------------------------
def fig6(gb, cells, st_main):
    path = find_glob("obs_long_*_rain0.csv")
    if path is None:
        print("[ban_do] Bo hinh 6: khong thay obs_long_*_rain0.csv")
        return
    o = pd.read_csv(path, usecols=["time", "lat", "lon", "speed", "dir_to"], parse_dates=["time"])
    o["lat"], o["lon"] = o["lat"].round(3), o["lon"].round(3)
    keys = set(zip(cells["lat"].round(3), cells["lon"].round(3)))
    o = o[[k in keys for k in zip(o["lat"], o["lon"])]]
    th = np.radians(o["dir_to"].values)
    o = o.assign(u=o["speed"] * np.sin(th), v=o["speed"] * np.cos(th), m=o["time"].dt.month)
    stats = {}
    for key, (_, months) in SEASONS.items():
        s = o[o["m"].isin(months)].groupby(["lat", "lon"]).agg(spd=("speed", "mean"), u=("u", "mean"), v=("v", "mean"),
                                                              n=("speed", "size")).reset_index()
        stats[key] = s[s["n"] >= 30]
    allv = np.concatenate([s["spd"].values for s in stats.values()])
    vmin, vmax = np.floor(np.percentile(allv, 1)), np.ceil(np.percentile(allv, 99))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    for ax, (key, (title, _)) in zip(axes, SEASONS.items()):
        s = stats[key]
        draw_base(ax, gb, "muted")
        setup_axes(ax)
        im = ax.imshow(to_grid(s, "spd"), cmap="YlOrRd", vmin=vmin, vmax=vmax, extent=EXTENT, origin="lower",
                       interpolation="nearest", aspect="auto", zorder=4, alpha=0.95)
        ii, jj = grid_index(s)
        sel = (ii % 2 == 0) & (jj % 2 == 0)                          # thua luoi 0.25 do
        V = np.hypot(s["u"].values, s["v"].values)
        ax.quiver(s["lon"].values[sel], s["lat"].values[sel], (s["u"].values / V)[sel], (s["v"].values / V)[sel],
                  angles="uv", scale=26, scale_units="width", width=0.0024, color="#1b2a38", zorder=9)
        add_existing(ax, 8)
        decorate(ax)
        if st_main is not None:
            ax.plot(st_main["lon"], st_main["lat"], "*", mfc="white", mec="black", mew=1.1, markersize=15, zorder=16)
        ax.set_title(title, fontsize=11, fontweight="bold")
    axes[1].set_yticklabels([])
    fig.subplots_adjust(right=0.9)
    cax = fig.add_axes([0.915, 0.22, 0.012, 0.56])
    cb = fig.colorbar(ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap="YlOrRd"), cax=cax)
    cb.set_label("Tốc độ gió trung bình theo mùa (m/s) — cùng thang màu hai mùa", fontsize=9)
    fig.legend(handles=[Line2D([], [], marker=r"$\rightarrow$", color="#1b2a38", ls="", markersize=14, label="Hướng gió thổi tới (trung bình vector; độ dài mũi tên cố định)"),
                        Line2D([], [], marker="*", mfc="white", mec="black", ls="", markersize=12, label=f"Trạm tối ưu K = {K_MAIN}"),
                        Line2D([], [], marker="D", color="#0b7ab8", mec="white", ls="", markersize=8, label="Trạm đảo hiện hữu")],
               loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.46, -0.02))
    fig.text(0.46, 0.965, "Gió mặt biển ASCAT 2024 theo hai mùa gió chính (bỏ các tháng chuyển mùa 4, 5, 10)", ha="center",
             fontsize=13, fontweight="bold")
    credit(fig)
    save(fig, "ban_do_6_gio_theo_mua.png")


# ------------------------------------------------------------------------------
def save(fig, name):
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[ban_do] Da luu {p}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gp = find_glob("gebco*.nc")
    if gp is None:
        raise SystemExit("[ban_do] Khong thay file GEBCO (gebco*.nc) trong thu muc.")
    gb = load_gebco(gp)
    cp, mp = find("r2_cells.csv"), find("r2_matrix.npy")
    pp = find("ket_qua_pmedian_2.csv", "ket_qua_pmedian.csv")
    ip, gpth = find("chi_so_gio.csv"), find("dia_ly_ung_vien.csv")
    if None in (cp, mp, pp):
        raise SystemExit("[ban_do] Thieu r2_cells.csv / r2_matrix.npy / ket_qua_pmedian*.csv.")
    cells = pd.read_csv(cp)
    R = np.nan_to_num(np.load(mp).astype(float))
    w = cells["sig2"].values
    pm = pd.read_csv(pp)
    chk = pm.merge(cells[["idx", "lat", "lon"]], on="idx", suffixes=("", "_c"))
    if not (np.allclose(chk["lat"], chk["lat_c"]) and np.allclose(chk["lon"], chk["lon_c"])):
        raise SystemExit("[ban_do] ket_qua_pmedian khong khop r2_cells (khac lan chay?). Chay lai buoc 1 va 2 cung nhau.")
    geo = pd.read_csv(gpth, encoding="utf-8-sig") if gpth else None
    idx_df = pd.read_csv(ip, encoding="utf-8-sig") if ip else None
    st_main = stations_for(pm, K_MAIN)
    print(f"[ban_do] GEBCO {os.path.basename(gp)} | o {len(cells)} | K co trong ket qua: {sorted(pm['K'].unique())}")

    jobs = [("1", lambda: fig1(gb, cells, geo)),
            ("2", lambda: fig2(gb, idx_df, st_main) if idx_df is not None else print("[ban_do] Bo hinh 2: khong co chi_so_gio.csv")),
            ("3", lambda: fig3(gb, cells, R, w, pm)),
            ("4", lambda: fig4(gb, cells, R, w, pm)),
            ("5", lambda: fig5(pm)),
            ("6", lambda: fig6(gb, cells, st_main))]
    for name, fn in jobs:
        try:
            fn()
        except Exception:
            print(f"[ban_do] LOI o hinh {name}:")
            traceback.print_exc()


if __name__ == "__main__":
    main()