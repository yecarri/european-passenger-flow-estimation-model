# World great-circle map colored by AverageQuantity (Hue 230→0, constant L & S)
# Requires: pandas, sqlalchemy, matplotlib, cartopy
# Assumes: db_engine.get_db_engine() returns a valid SQLAlchemy engine

import os
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import colorsys
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from db_engine import get_db_engine
from pyfonts import load_google_font

# --- Color mapping (constant luminosity & saturation; hue decreases 230→0) ---
def hls_hue_deg_to_rgb(h_deg: float, L: float = 0.5, S: float = 0.9):
    h = (h_deg % 360) / 360.0
    r, g, b = colorsys.hls_to_rgb(h, L, S)  # NOTE: colorsys uses HLS (not HSL)
    return (r, g, b)

def make_hue_colormap(L: float = 0.5, S: float = 0.9, N: int = 256):
    hues = np.linspace(230.0, 0.0, num=N)  # strictly decreasing (no shortest wrap)
    rgb = [hls_hue_deg_to_rgb(h, L=L, S=S) for h in hues]
    return LinearSegmentedColormap.from_list("Hue230to0_constLS", rgb, N=N)

def quantity_to_color(q: float, qmin: float, qmax: float, cmap):
    if qmax == qmin:
        return cmap(0.0)
    t = (q - qmin) / (qmax - qmin)         # 0 at min, 1 at max
    hue_deg = 230.0 * (1.0 - t)            # 230 at min → 0 at max (decreasing)
    # Use the same mapping as the colormap via a Normalize for consistency:
    return cmap(t)
import numpy as np
import pandas as pd
from math import ceil

def filter_routes_exponential(
    df: pd.DataFrame,
    quantity_col: str = "AverageQuantity",
    top_frac: float = 0.01,
    p_top: float = 0.01,
    alpha: float = 3.0,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """
    Filter routes to reduce overcrowding:
      1) Always keep the top `top_frac` fraction by `quantity_col`.
      2) From the remaining 99% (or whatever is left), sample each route independently
         with an exponentially *decreasing* probability from high to low quantity.

    Exponential rule (for remaining items, sorted desc by quantity):
        Let x ∈ [0,1] be the normalized position (0 at top of the remaining set, 1 at bottom).
        Keep with probability: p(x) = min(1, p_top) * exp(-alpha * x)
        - So p(0) = p_top (max at top of remaining)
        - p(1) = p_top * exp(-alpha) (smallest at bottom)

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe. Must include `quantity_col`.
    quantity_col : str
        Column name with the numeric quantity used for ranking/sampling.
    top_frac : float
        Fraction of rows to keep deterministically from the top (default 0.01 = top 1%).
    p_top : float
        Sampling probability at the *top* of the remaining set (clamped to [0,1]). Default 0.5.
    alpha : float
        Exponential decay rate. Larger alpha -> faster decrease toward the bottom. Default 3.0.
    random_state : int | None
        Random seed for reproducibility. Set to None for non-deterministic runs.

    Returns
    -------
    pd.DataFrame
        Filtered dataframe with the same columns as `df`.
    """
    if quantity_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{quantity_col}' column.")

    n = len(df)
    if n == 0:
        return df.copy()

    # Rank by quantity (desc), stable order
    order = df[quantity_col].rank(method="first", ascending=False)
    # Number of top items to keep (at least 1 if there is any data)
    k_top = max(1, ceil(n * float(top_frac)))

    # Indices of rows sorted by rank ascending (1..n)
    sorted_idx = order.sort_values().index.to_numpy()

    # Split into top and remaining
    top_idx = sorted_idx[:k_top]
    rem_idx = sorted_idx[k_top:]

    if len(rem_idx) == 0:
        return df.loc[top_idx].copy()

    # Compute exponentially decreasing sampling probabilities for remaining
    # Normalize position: x in [0,1], 0 = top of remaining, 1 = bottom
    m = len(rem_idx)
    if m == 1:
        x = np.array([0.0])
    else:
        x = np.linspace(0.0, 1.0, num=m)

    p_top = float(np.clip(p_top, 0.0, 1.0))
    probs = p_top * np.exp(-alpha * x)

    rng = np.random.default_rng(random_state)
    draws = rng.random(m)
    keep_mask = draws < probs
    sampled_idx = rem_idx[keep_mask]

    # Combine and return filtered frame (preserve original column set/order)
    selected = np.concatenate([top_idx, sampled_idx])
    return df.loc[selected].sort_values(by="AverageQuantity", ascending=True, kind="mergesort").copy()

# --- Query data ---
engine = get_db_engine()

sql = """
select
    d."DepartureAirportId",
    d."DepartureIcaoCode",
    d."DepartureIataCode",
    d."ArrivalAirportId",
    d."ArrivalIcaoCode",
    d."ArrivalIataCode",
    AVG(d."Quantity") as "AverageQuantity",
    adep."Latitude"  as "DepLat",
    adep."Longitude" as "DepLon",
    aarr."Latitude"  as "ArrLat",
    aarr."Longitude" as "ArrLon"
from "vw_flt_Demand" d
join "flt_Airport" adep on adep."AirportId" = d."DepartureAirportId"
join "flt_Airport" aarr on aarr."AirportId" = d."ArrivalAirportId"
where d."Month" is not null
  and adep."Latitude"  is not null and adep."Longitude" is not null
  and aarr."Latitude"  is not null and aarr."Longitude" is not null
group by
    d."DepartureAirportId",
    d."DepartureIcaoCode",
    d."DepartureIataCode",
    d."ArrivalAirportId",
    d."ArrivalIcaoCode",
    d."ArrivalIataCode",
    adep."Latitude", adep."Longitude",
    aarr."Latitude", aarr."Longitude"
order by "AverageQuantity";
"""

df = filter_routes_exponential(pd.read_sql(sql, engine))

# --- Prepare color scaling ---
qmin = float(df["AverageQuantity"].min())
qmax = float(df["AverageQuantity"].max())
cmap = make_hue_colormap(L=0.5, S=0.9, N=512)      # constant luminosity & saturation
norm = Normalize(vmin=qmin, vmax=qmax)

font = load_google_font("Roboto Mono", weight="extra-light")

base_size: int = 6
matplotlib.rcParams.update({
        "font.size": base_size,
        "axes.titlesize": base_size + 1,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size,
        "ytick.labelsize": base_size,
        "legend.fontsize": base_size,
        "figure.titlesize": base_size + 1,
        "font.family": font.get_family(),
        "font.weight": "ultralight",
        "axes.titleweight": "ultralight",
})

# --- Plot ---
fig = plt.figure(figsize=(1200/150, 400/150), dpi=150)
ax = plt.axes(projection=ccrs.Robinson())
ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="#F0F0F0")
ax.add_feature(cfeature.OCEAN, facecolor="#DCE6F1")
ax.add_feature(cfeature.COASTLINE, linewidth=0.05)
ax.gridlines(draw_labels=False, linewidth=0.05, alpha=0.4)


# Draw great-circle arcs colored by AverageQuantity
for row in df.itertuples(index=False):
    dep_lon, dep_lat = float(row.DepLon), float(row.DepLat)
    arr_lon, arr_lat = float(row.ArrLon), float(row.ArrLat)
    q = float(row.AverageQuantity)
    color = cmap(norm(q))
    ax.plot(
        [dep_lon, arr_lon],
        [dep_lat, arr_lat],
        transform=ccrs.Geodetic(),   # great-circle (on the ellipsoid)
        color=color,
        linewidth=0.5,
        alpha=0.85,
        zorder=3,
    )

# Colorbar keyed to AverageQuantity (Hue 230 → 0)
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", pad=0.03, fraction=0.04)
for t in cbar.ax.get_xticklabels():
    t.set_fontproperties(font)

for t in cbar.ax.get_yticklabels():
    t.set_fontproperties(font)

# Also set the sci-notation offset, if present
cbar.ax.xaxis.get_offset_text().set_fontproperties(font)
cbar.ax.yaxis.get_offset_text().set_fontproperties(font)

# (size stays from your rcParams; keep if you like)
cbar.ax.tick_params(labelsize=matplotlib.rcParams["font.size"])

cbar.set_label("Average Number of Passengers",
    font=font,
    fontsize=8)

ax.set_title(
    "Average Number of Passengers Carried\nin European Routes per month (sampled)",
    font=font    
)

plt.tight_layout()

OUTPUT = "europe_routes.png"
plt.savefig(OUTPUT, dpi=150, bbox_inches="tight")