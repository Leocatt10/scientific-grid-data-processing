# ==============================================================================
# BẢN ĐỒ ĐỊA HÌNH - ĐỘ SÂU KHU VỰC (8.0°N–11.0°N, 105.5°E–109.5°E)
# Kiểu Atlat: đất liền xanh -> vàng -> đỏ, biển xanh lam đậm dần theo độ sâu.
# Dữ liệu: GEBCO_2026 Grid (gebco_2026_n11.5_s7.5_w105.0_e110.0.nc)
# Đầu ra: ban_do_dia_hinh_8_11.png (không ghi đè ban_do_dia_hinh.png cũ)
# ==============================================================================
import os
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, BoundaryNorm, LightSource
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GEBCO_PATH = os.path.join(BASE_DIR, "gebco_2026.nc")

# Khu vực nghiên cứu mới
LAT_MIN, LAT_MAX = 8.0, 11.0
LON_MIN, LON_MAX = 105.5, 109.5
PAD = 0.0

W0, W1 = LON_MIN - PAD, LON_MAX + PAD
S0, S1 = LAT_MIN - PAD, LAT_MAX + PAD

# ------------------------------------------------------------------------------
# 1. Đọc GEBCO (độ cao > 0: đất liền, < 0: biển)
# ------------------------------------------------------------------------------
with nc.Dataset(GEBCO_PATH) as ds:
    vname = next((v for v in ("elevation", "z", "Band1") if v in ds.variables), None)
    if vname is None:
        raise KeyError(f"Không thấy biến độ cao. Các biến có: {list(ds.variables)}")
    lat = np.ma.filled(ds.variables["lat"][:], np.nan).astype(float)
    lon = np.ma.filled(ds.variables["lon"][:], np.nan).astype(float)
    elev = np.ma.filled(ds.variables[vname][:], np.nan).astype(float)

if lat[0] > lat[-1]:
    lat = lat[::-1]
    elev = elev[::-1, :]

m = 0.05
ilat = np.where((lat >= S0 - m) & (lat <= S1 + m))[0]
ilon = np.where((lon >= W0 - m) & (lon <= W1 + m))[0]
lat, lon = lat[ilat], lon[ilon]
elev = elev[np.ix_(ilat, ilon)]
elev = np.nan_to_num(elev, nan=-1.0)
print(f"Độ cao lớn nhất: {elev.max():.0f} m | độ sâu lớn nhất: {-elev.min():.0f} m")

# ------------------------------------------------------------------------------
# 2. Thang màu kiểu Atlat
# ------------------------------------------------------------------------------
land_bounds = [0, 200, 500, 1000, 1500, 2000, 3000]
land_colors = ["#79b55b", "#c2dc8b", "#f3e69a", "#f0b565", "#dd7a3f", "#b23a2c"]
sea_bounds = [0, 50, 100, 200, 1000, 2000, 4000]
sea_colors = ["#e3f5fb", "#bde6f5", "#93d0ec", "#5fb0dc", "#3a80c2", "#1f4f96"]

land_cmap, land_norm = ListedColormap(land_colors), BoundaryNorm(land_bounds, len(land_colors))
sea_cmap, sea_norm = ListedColormap(sea_colors), BoundaryNorm(sea_bounds, len(sea_colors))

land_mask = elev > 0
land_rgb = land_cmap(land_norm(np.clip(elev, 0, 2999)))[..., :3]
sea_rgb = sea_cmap(sea_norm(np.clip(-elev, 0, 3999)))[..., :3]
rgb = np.where(land_mask[..., None], land_rgb, sea_rgb)

# Đổ bóng địa hình (hillshade) cho đất liền
dlon = float(np.median(np.abs(np.diff(lon))))
dlat = float(np.median(np.abs(np.diff(lat))))
dx = dlon * 111320.0 * np.cos(np.radians(0.5 * (S0 + S1)))
dy = dlat * 110574.0
ls = LightSource(azdeg=315, altdeg=40)
shaded = ls.shade_rgb(rgb, np.where(land_mask, elev, 0.0), vert_exag=4, dx=dx, dy=dy,
                      blend_mode="soft")
final = np.where(land_mask[..., None], shaded, rgb)

# ------------------------------------------------------------------------------
# 3. Vẽ bản đồ
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10.5, 8.0))
ax.imshow(final, extent=[lon.min(), lon.max(), lat.min(), lat.max()], origin="lower",
          interpolation="bilinear", zorder=1)

ax.contour(lon, lat, elev, levels=[0], colors="black", linewidths=0.8, zorder=3)
cs = ax.contour(lon, lat, -elev, levels=[50, 200, 1000], colors="#173f73", linewidths=0.6,
                alpha=0.85, zorder=2)
ax.clabel(cs, fmt="%d m", fontsize=7)

if PAD > 0:
    ax.add_patch(Rectangle((LON_MIN, LAT_MIN), LON_MAX - LON_MIN, LAT_MAX - LAT_MIN,
                           fill=False, edgecolor="red", linewidth=2.0, linestyle="--", zorder=5))

# Nhãn địa danh trong khung 8-11°N, 105.5-109.5°E
places = [
    ("Cần Thơ", 105.78, 10.03),
    ("Bạc Liêu", 105.72, 9.29),
    ("TP. HCM", 106.70, 10.78),
    ("Vũng Tàu", 107.08, 10.35),
    ("Côn Đảo", 106.61, 8.69),
    ("Phan Thiết", 108.10, 10.93),
    ("Phú Quý", 108.93, 10.52),
]
for name, x, y in places:
    if W0 <= x <= W1 and S0 <= y <= S1:
        ax.plot(x, y, "o", color="black", markersize=3.5, zorder=6)
        ax.text(x + 0.04, y + 0.03, name, fontsize=8.5, zorder=6,
                bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.8))

ax.set_xlim(W0, W1)
ax.set_ylim(S0, S1)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Kinh độ (°E)", fontsize=11)
ax.set_ylabel("Vĩ độ (°N)", fontsize=11)
ax.grid(True, linestyle=":", color="white", alpha=0.5, zorder=4)
ax.set_title("Bản đồ đường bờ biển và độ sâu đáy biển (8.0°N–11.0°N, 105.5°E–109.5°E)",
             fontsize=12.5, fontweight="bold")

divider = make_axes_locatable(ax)
cax2 = divider.append_axes("right", size="3%", pad=0.15)
cb2 = fig.colorbar(ScalarMappable(sea_norm, sea_cmap), cax=cax2, ticks=sea_bounds)
cb2.ax.set_yticklabels(["0", "50", "100", "200", "1000", "2000", ">2000"])
cb2.ax.invert_yaxis()
cb2.set_label("Độ sâu biển (m)")

ax.annotate("Dữ liệu: GEBCO_2026 Grid (độ phân giải 15 giây cung)", xy=(1.0, -0.14),
            xycoords="axes fraction", ha="right", fontsize=8, color="#444444")
out = os.path.join(BASE_DIR, "ban_do_dia_hinh_8_11.png")
plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close()
print("Đã lưu:", out)
