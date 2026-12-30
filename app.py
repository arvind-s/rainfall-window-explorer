#!/usr/bin/env python3
"""Rainfall Window Explorer -- JAXA GSMaP + IMD May-Dec analysis for field staff.

A clean, one-view-at-a-time dashboard. Choose a rainfall source at the top:
    * JAXA GSMaP -- satellite estimate, gauge-calibrated, ~11 km
    * IMD        -- rain-gauge gridded, ~28 km (ground reference for India)

Then, per block, over the historical record:
    * Rainy days per week (> 1 mm)      -- weekly heatmap
    * Cumulative rainfall per week (mm) -- weekly heatmap
    * A map of all blocks, and the raw weekly data table.

Pure data -- no scoring or 'suitability' judgement.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os

import branca.colormap as cm
import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from rainfall import metrics
from rainfall import weathernext as wnx

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RAINFALL_OUT", os.path.join(HERE, "data", "out"))

st.set_page_config(page_title="Rainfall Window Explorer",
                   page_icon="🌧️", layout="wide",
                   initial_sidebar_state="expanded")

# ---- rainfall sources -----------------------------------------------------
SOURCES = {
    "🛰️ JAXA GSMaP": {"key": "gsmap", "res": "satellite estimate, gauge-calibrated · ~11 km"},
    "🌧️ IMD gauge grid": {"key": "imd", "res": "rain-gauge gridded, IMD Pune · ~28 km"},
}

# ---- regions: each has its own baked folder, so only the chosen one is loaded ---
REGIONS = {
    "South India": {"dir": "", "levels": ("State", "District", "Block")},
    "Western India": {"dir": "western_india", "levels": ("State", "District", "Block")},
    "Bangladesh": {"dir": "bangladesh", "levels": ("Division", "District", "Upazila")},
}


def region_dir(region):
    return os.path.join(OUT, REGIONS[region]["dir"])


def has_data(region):
    return os.path.exists(os.path.join(region_dir(region), "daily_gsmap.parquet"))


# ---- palette + figure builders (shared with the static HTML export) -------
from rainfall.figures import (  # noqa: E402
    INK, MUTED, LINE, DAYS_RAMP, RAIN_RAMP, PLOT_FONT,
    heatmap as styled_heatmap, year_bars, forecast_bars)

MAP_METRICS = {
    "Rainy days (May–Dec avg)": ("season_rainy", "days", DAYS_RAMP),
    "Rainfall (May–Dec avg)": ("season_mm", "mm", RAIN_RAMP),
}

# single continuous historical season: May 1 – Dec 31
SEASON_SM, SEASON_EM = 5, 12

CSS = """
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1150px;}
h1, h2, h3 {font-family: 'Source Sans Pro', 'Segoe UI', sans-serif; color: #0f172a;}
div[data-testid="stMetric"] {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px 18px;}
div[data-testid="stMetricLabel"] p {color: #64748b; font-size: .8rem;}
div[data-testid="stMetricValue"] {color: #0f172a; font-weight: 600; font-size: 1.7rem;}
button[data-baseweb="tab"] {font-size: 1rem; font-weight: 600;}
.stTabs [data-baseweb="tab-list"] {gap: 4px;}
.app-caption {color:#64748b; font-size:.9rem; margin:-6px 0 4px 0;}
</style>
"""


@st.cache_data(show_spinner=False)
def load_blocks(region):
    return gpd.read_file(os.path.join(region_dir(region), "blocks.geojson"))


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_forecast(lat, lon, rainy_mm):
    """Live WeatherNext 2 forecast for a point (cached 1h). None on failure."""
    try:
        return wnx.forecast_point(round(lat, 3), round(lon, 3), rainy_mm=rainy_mm)
    except Exception:  # noqa: BLE001 -- network/API hiccup; caller shows a message
        return None


@st.cache_data(show_spinner=False)
def load_wn3(region):
    """Baked WeatherNext 3 daily block forecast (scripts/wn3_forecast.py), or None."""
    path = os.path.join(region_dir(region), "forecast_wn3.parquet")
    return pd.read_parquet(path) if os.path.exists(path) else None


@st.cache_data(show_spinner=False)
def load_daily(region, key, suffix):
    """Daily block rainfall table for daily{suffix}_{key}.parquet, or None.

    suffix: '' = May–Dec historical, '_current' = current-year (May–present).
    """
    path = os.path.join(region_dir(region), f"daily{suffix}_{key}.parquet")
    return pd.read_parquet(path) if os.path.exists(path) else None


@st.cache_data(show_spinner=False)
def weekly_hist(region, key, suffix, start_month, rainy_mm):
    """Historical weekly metrics recomputed from daily data at the chosen threshold."""
    daily = load_daily(region, key, suffix)
    if daily is None:
        return None, None, None
    wby = metrics.weekly_by_year(daily, start_month=start_month, rainy_mm=rainy_mm,
                                 min_valid_days=5)
    clim = metrics.climatology(wby)
    agg = clim.groupby("block").agg(
        season_rainy=("mean_rainy_days", "sum"),
        season_mm=("mean_total_mm", "sum")).reset_index()
    return wby, clim, agg


@st.cache_data(show_spinner=False)
def weekly_current(region, key, rainy_mm):
    """Current-year (May–present) weekly metrics (single year), or None if not built."""
    daily = load_daily(region, key, "_current")
    if daily is None or daily.empty:
        return None
    return metrics.weekly_by_year(daily, start_month=5, rainy_mm=rainy_mm)


@st.cache_data(show_spinner=False)
def same_period_avg(region, key, rainy_mm, month, day):
    """Per-block 10-yr average rainy-days & rainfall over the *same window* each
    historical year: May 1 → (``month``, ``day``). Lets 'this year so far' be read
    against a like-for-like normal. Returns a block-indexed DataFrame or None."""
    daily = load_daily(region, key, "")
    if daily is None or daily.empty:
        return None
    d = daily[["block", "date", "rain_mm"]].copy()
    dt = pd.to_datetime(d["date"])
    d["yr"] = dt.dt.year
    # May 1 → (month, day) inclusive, within each year
    keep = (dt.dt.month < month) | ((dt.dt.month == month) & (dt.dt.day <= day))
    d = d[keep]
    d["rainy"] = d["rain_mm"] > rainy_mm
    per_yr = d.groupby(["block", "yr"]).agg(
        rainy_days=("rainy", "sum"), total_mm=("rain_mm", "sum")).reset_index()
    avg = per_yr.groupby("block").agg(
        avg_rainy=("rainy_days", "mean"),
        avg_mm=("total_mm", "mean"),
        n_years=("yr", "nunique")).reset_index()
    return avg.set_index("block")


# --------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)

available = [r for r in REGIONS if has_data(r)]
if not available:
    st.title("🌧️ Rainfall Window Explorer")
    st.warning("Dataset not built yet. Run `python build_dataset.py` first.")
    st.stop()

if "sel_region" not in st.session_state:
    qp_region = st.query_params.get("region")
    st.session_state["sel_region"] = qp_region if qp_region in available else available[0]

with st.sidebar:
    st.markdown("### 🌧️ Rainfall Window")
    st.caption("May–Dec · 10 yrs + this year")
    st.divider()
    region = st.selectbox("Region", available, key="sel_region")
level_state, level_district, level_block = REGIONS[region]["levels"]

blocks_geo = load_blocks(region)
block_names = sorted(blocks_geo["block"].dropna().unique())
info = blocks_geo.set_index("block")[["state", "district"]].to_dict("index")

# ---- selection state (dropdowns + map click share one selected block) -----
pending = st.session_state.pop("_pending_block", None)
if pending is None:
    qp_block = st.query_params.get("block")
    if qp_block in info and "sel_block" not in st.session_state:
        pending = qp_block
if pending in info:
    st.session_state["sel_state"] = info[pending]["state"]
    st.session_state["sel_district"] = info[pending]["district"]
    st.session_state["sel_block"] = pending

with st.sidebar:
    st.markdown(f"**Select a {level_block.lower()}**")
    states = sorted(blocks_geo["state"].dropna().unique())
    if st.session_state.get("sel_state") not in states:
        st.session_state["sel_state"] = states[0]
    state = st.selectbox(level_state, states, key="sel_state")

    dsub = blocks_geo[blocks_geo["state"] == state]
    districts = sorted(dsub["district"].dropna().unique())
    if st.session_state.get("sel_district") not in districts:
        st.session_state["sel_district"] = districts[0]
    district = st.selectbox(level_district, districts, key="sel_district")

    bsub = dsub[dsub["district"] == district]
    bopts = sorted(bsub["block"].dropna().unique())
    if st.session_state.get("sel_block") not in bopts:
        st.session_state["sel_block"] = bopts[0]
    block = st.selectbox(level_block, bopts, key="sel_block")

    st.divider()
    rainy_mm = st.number_input("Rainy-day threshold (mm)", min_value=0.0, max_value=50.0,
                               value=1.0, step=0.5,
                               help="A day counts as 'rainy' if its rainfall exceeds this. "
                                    "Rainy/dry days recompute live; cumulative rainfall is unaffected.")

st.query_params["region"] = region
st.query_params["block"] = block

# ---- header + data-source switch ------------------------------------------
st.title("Rainfall Window Explorer")
# IMD's grid stops at India's border, so only offer sources this region has
src_options = [k for k, v in SOURCES.items() if load_daily(region, v["key"], "") is not None]
src_label = st.segmented_control("Rainfall source", src_options, default=src_options[0],
                                 label_visibility="collapsed", key=f"src_{region}")
if not src_label:
    src_label = src_options[0]
src = SOURCES[src_label]
wby, clim, agg = weekly_hist(region, src["key"], "", SEASON_SM, rainy_mm)
blocks = blocks_geo.merge(agg, on="block", how="left")

# year coverage of the historical (May–Dec) record, derived from the data
years_present = sorted(int(y) for y in wby["year"].unique())
n_years = len(years_present)
yr_range = f"{years_present[0]}–{years_present[-1]}"

st.markdown(
    f"<div class='app-caption'><b>{block}</b> · {district}, {state} &nbsp;|&nbsp; "
    f"Source: <b>{src_label.split(' ', 1)[1]}</b> ({src['res']}) · "
    f"May–Dec {yr_range} ({n_years} yrs) · rainy day = &gt; {rainy_mm:g} mm</div>",
    unsafe_allow_html=True)
if wby.loc[wby["block"] == block, "total_mm"].isna().any():
    st.caption("Blank cells are weeks with fewer than 5 days of data at the source.")
st.write("")

clim_b = clim[clim["block"] == block].sort_values("week")
wby_b = wby[wby["block"] == block].sort_values(["week", "year"])
full = clim_b[clim_b["is_full_week"]]

# ---- KPI strip ------------------------------------------------------------
wettest = full.loc[full["mean_rainy_days"].idxmax()] if len(full) else None
k1, k2, k3, k4 = st.columns(4)
k1.metric("Rainy days", f"{full['mean_rainy_days'].sum():.0f}",
          help=f"Total days >{rainy_mm:g}mm across May–Dec, {n_years}-yr average")
k2.metric("Rainfall", f"{full['mean_total_mm'].sum():.0f} mm",
          help=f"Total rainfall across May–Dec, {n_years}-yr average")
k3.metric("Wettest week", metrics.week_label(int(wettest["week"]), SEASON_SM, SEASON_EM) if wettest is not None else "–",
          help="Week with the most rainy days on average")
k4.metric("Longest dry run", f"{full['mean_longest_dry_run'].max():.0f} days",
          help=f"Longest consecutive dry-day run in any week, {n_years}-yr average")
st.write("")

# ---- tabs (one view at a time) --------------------------------------------
tab_days, tab_rain, tab_now, tab_fc, tab_map, tab_data = st.tabs(
    ["🔵  Rainy days", "🟢  Cumulative rainfall", "☀️  This year (so far)",
     "🔮  Forecast", "🗺️  Map", "📋  Data"])

with tab_days:
    st.markdown(f"##### Rainy days per week &nbsp;·&nbsp; days with rainfall &gt; {rainy_mm:g} mm")
    st.caption(f"May–Dec, {n_years} years. Rows: weeks May 1 → Dec 31 · Columns: each year and "
               f"the {n_years}-year average (right of the dotted line). Darker = more rainy days.")
    st.plotly_chart(styled_heatmap(wby_b, "rainy_days", DAYS_RAMP, "days",
                                   lambda v: f"{v:.0f}", zmax=7, sm=SEASON_SM, em=SEASON_EM),
                    use_container_width=True, config={"displayModeBar": False})

with tab_now:
    cur = weekly_current(region, src["key"], rainy_mm)
    if cur is None:
        st.info("Current-year (May–present) data isn't built for this source yet. "
                "Run `python build_dataset.py` to add it.")
    else:
        cb = cur[cur["block"] == block].sort_values("week")
        dcur = load_daily(region, src["key"], "_current")
        dcb = dcur[dcur["block"] == block]
        cy = int(pd.to_datetime(dcb["date"]).dt.year.max())
        last = pd.to_datetime(dcb["date"]).max()
        st.markdown(f"##### This year: {cy} so far — actual rainfall (May onward)")
        st.caption(f"This season so far, {src_label} · May 1 through {last:%d %b %Y}. "
                   "Single year (not an average) — the rain that has actually fallen, "
                   "shown against the 10-yr average for the same May 1 → date window.")
        cur_rainy = cb["rainy_days"].sum()
        cur_mm = cb["total_mm"].sum()
        avg_tbl = same_period_avg(region, src["key"], rainy_mm, last.month, last.day)
        a = avg_tbl.loc[block] if (avg_tbl is not None and block in avg_tbl.index) else None
        cc1, cc2, cc3 = st.columns(3)
        if a is not None:
            cc1.metric("Rainy days so far", f"{cur_rainy:.0f}",
                       delta=f"10-yr avg {a['avg_rainy']:.0f}  ({cur_rainy - a['avg_rainy']:+.0f})",
                       delta_color="off",
                       help=f"Days >{rainy_mm:g}mm, May 1 → {last:%d %b}. Delta = 10-yr "
                            f"(2016–2025) average for the same window, and this year minus that.")
            cc2.metric("Rainfall so far", f"{cur_mm:.0f} mm",
                       delta=f"10-yr avg {a['avg_mm']:.0f}  ({cur_mm - a['avg_mm']:+.0f})",
                       delta_color="off",
                       help=f"Total rainfall May 1 → {last:%d %b}. Delta = 10-yr (2016–2025) "
                            f"average for the same window, and this year minus that.")
        else:
            cc1.metric("Rainy days so far", f"{cur_rainy:.0f}",
                       help=f"Days >{rainy_mm:g}mm, May 1 → latest available")
            cc2.metric("Rainfall so far", f"{cur_mm:.0f} mm")
        cc3.metric("Wettest week",
                   metrics.week_label(int(cb.loc[cb['rainy_days'].idxmax(), 'week']),
                                      start_month=5, end_month=12) if len(cb) else "–")
        st.plotly_chart(
            year_bars(cb, "rainy_days", "#2b6cb0", "days", lambda v: f"{v:.0f}",
                      f"Rainy days per week (&gt; {rainy_mm:g} mm)"),
            use_container_width=True, config={"displayModeBar": False})
        st.plotly_chart(
            year_bars(cb, "total_mm", "#128577", "mm", lambda v: f"{v:.0f}",
                      "Cumulative rainfall per week"),
            use_container_width=True, config={"displayModeBar": False})

with tab_fc:
    wn3 = load_wn3(region)
    w3 = None if wn3 is None else wn3[(wn3["block"] == block) & (wn3["hours"] >= 20)].sort_values("date")
    fc_src = "WeatherNext 2 (live)"
    if w3 is not None and not w3.empty:
        fc_src = st.segmented_control("Forecast model", ["WeatherNext 3", "WeatherNext 2 (live)"],
                                      default="WeatherNext 3", key="fc_src") or "WeatherNext 3"

    if fc_src == "WeatherNext 3":
        w3 = w3.reset_index(drop=True)
        st.markdown("##### Rainfall forecast &nbsp;·&nbsp; WeatherNext 3 (Google DeepMind)")
        st.caption(f"WeatherNext 3 ensemble mean · 0.1° (~11 km), averaged over the grid cells in the block · "
                   f"run {w3['run_utc'].iloc[0]} UTC · next {len(w3)} days from {w3['date'].min():%d %b} "
                   "(IST days). Baked into the app — refreshed when the data is rebuilt.")
        g1, g2, g3 = st.columns(3)
        g1.metric("Forecast rainfall", f"{w3['rain_mm'].sum():.0f} mm",
                  help=f"Ensemble-mean total over the next {len(w3)} days")
        g2.metric("Rainy days ahead", f"{int((w3['rain_mm'] > rainy_mm).sum())}",
                  help=f"Days with mean rainfall >{rainy_mm:g}mm")
        g3.metric("Wettest day", f"{pd.to_datetime(w3.loc[w3['rain_mm'].idxmax(), 'date']):%d %b}")
        st.plotly_chart(forecast_bars(w3[["date", "rain_mm"]]), use_container_width=True,
                        config={"displayModeBar": False})
        st.caption("Bar = 64-member ensemble-mean daily rainfall (sum of hourly ensemble means). "
                   "Model output — guidance, not certainty.")
    else:
        st.markdown("##### Rainfall forecast &nbsp;·&nbsp; WeatherNext 2 (Google DeepMind)")
        cen = blocks_geo[blocks_geo["block"] == block].geometry.centroid
        lat, lon = float(cen.y.iloc[0]), float(cen.x.iloc[0])
        fb = fetch_forecast(lat, lon, rainy_mm)
        if fb is not None:
            fb = fb[fb["rain_mm"].notna()].reset_index(drop=True)
        if fb is None or fb.empty:
            st.warning("Couldn't reach the WeatherNext forecast service just now. "
                       "It's a free live API (Open-Meteo) — try again in a moment.")
        else:
            horizon = len(fb)
            st.caption(f"WeatherNext 2 ensemble ({int(fb['n_members'].iloc[0])} members) via Open-Meteo · "
                       f"next {horizon} days from {fb['date'].min():%d %b} · block centroid "
                       f"{lat:.2f}, {lon:.2f}. Live forecast — updates through the day.")
            rainy_ahead = int((fb["rain_mm"] > rainy_mm).sum())
            g1, g2, g3 = st.columns(3)
            g1.metric("Forecast rainfall", f"{fb['rain_mm'].sum():.0f} mm",
                      help=f"Ensemble-mean total over the next {horizon} days")
            g2.metric("Rainy days ahead", f"{rainy_ahead}",
                      help=f"Days with mean rainfall >{rainy_mm:g}mm")
            g3.metric("Wettest day", f"{pd.to_datetime(fb.loc[fb['rain_mm'].idxmax(), 'date']):%d %b}")

            st.plotly_chart(forecast_bars(fb), use_container_width=True,
                            config={"displayModeBar": False})
            st.caption("Bar = 64-member ensemble mean; whiskers = p10–p90 spread (forecast "
                       "confidence); hover for each day's chance of rain. Model output — guidance, not certainty.")

with tab_rain:
    st.markdown("##### Cumulative rainfall per week &nbsp;·&nbsp; total mm")
    st.caption(f"Rows: weeks May 1 → Dec 31 · Columns: each year and the {n_years}-year average "
               "(right of the dotted line). Darker = more rainfall.")
    st.plotly_chart(styled_heatmap(wby_b, "total_mm", RAIN_RAMP, "mm", lambda v: f"{v:.0f}", sm=SEASON_SM, em=SEASON_EM),
                    use_container_width=True, config={"displayModeBar": False})

with tab_map:
    st.markdown(f"##### {level_block} map · {state}")
    mlabel = st.radio("Colour by", list(MAP_METRICS), horizontal=True, label_visibility="collapsed")
    mcol, munit, mramp = MAP_METRICS[mlabel]
    st.caption(f"Colour = {mlabel.lower()} · {src_label}. Click a {level_block.lower()} to select it.")

    blocks = blocks[blocks["state"] == state]  # one state/division keeps the map quick
    vmin, vmax = float(blocks[mcol].min()), float(blocks[mcol].max())
    if vmax - vmin < 1e-9:
        vmax = vmin + 1.0
    colormap = cm.LinearColormap(mramp, vmin=vmin, vmax=vmax, caption=mlabel)
    sel = blocks[blocks["block"] == block]
    center = [sel.geometry.centroid.y.iloc[0], sel.geometry.centroid.x.iloc[0]]
    fmap = folium.Map(location=center, zoom_start=7, tiles="CartoDB positron")
    folium.GeoJson(
        blocks.__geo_interface__,
        style_function=lambda f: {
            "fillColor": colormap(f["properties"][mcol]) if f["properties"].get(mcol) is not None else "#e2e8f0",
            "color": "#94a3b8", "weight": 0.6, "fillOpacity": 0.8},
        highlight_function=lambda f: {"weight": 2.5, "color": "#0f172a", "fillOpacity": 0.95},
        tooltip=folium.GeoJsonTooltip(fields=["block", "district", "state", mcol],
                                      aliases=[level_block, level_district, level_state, mlabel], localize=True),
    ).add_to(fmap)
    folium.GeoJson(sel.__geo_interface__,
                   style_function=lambda f: {"color": "#dc2626", "weight": 3, "fillOpacity": 0.0}).add_to(fmap)
    colormap.add_to(fmap)
    out = st_folium(fmap, height=560, use_container_width=True,
                    returned_objects=["last_active_drawing"])
    clicked = (out or {}).get("last_active_drawing")
    if clicked and clicked.get("properties", {}).get("block") in block_names:
        cb = clicked["properties"]["block"]
        if cb != block:
            st.session_state["_pending_block"] = cb
            st.rerun()

with tab_data:
    st.markdown("##### Weekly detail")
    avg_label = f"{n_years}-year average"
    view = st.radio("View", [avg_label, "Year by year"], horizontal=True,
                    label_visibility="collapsed")
    if view == avg_label:
        t = clim_b.copy()
        t["Week"] = t["week"].apply(lambda w: metrics.week_label(int(w), SEASON_SM, SEASON_EM))
        show = t[["Week", "mean_rainy_days", "mean_total_mm", "mean_extreme_days",
                  "mean_dry_days", "mean_longest_dry_run", "n_years"]].round(1).rename(columns={
            "mean_rainy_days": "Rainy days", "mean_total_mm": "Rain (mm)",
            "mean_extreme_days": "Extreme days", "mean_dry_days": "Dry days",
            "mean_longest_dry_run": "Longest dry run", "n_years": "Years"})
    else:
        t = wby_b.copy()
        t["Week"] = t["week"].apply(lambda w: metrics.week_label(int(w), SEASON_SM, SEASON_EM))
        show = t[["year", "Week", "rainy_days", "total_mm", "extreme_days",
                  "dry_days", "longest_dry_run", "n_days"]].round(1).rename(columns={
            "year": "Year", "rainy_days": "Rainy days", "total_mm": "Rain (mm)",
            "extreme_days": "Extreme days", "dry_days": "Dry days",
            "longest_dry_run": "Longest dry run", "n_days": "Days"})
    st.dataframe(show, use_container_width=True, hide_index=True)

    dl = wby_b[["year", "week", "rainy_days", "total_mm", "extreme_days",
                "dry_days", "longest_dry_run", "n_days"]].copy()
    dl.insert(2, "week_range", dl["week"].apply(lambda w: metrics.week_label(int(w), SEASON_SM, SEASON_EM)))
    st.download_button(f"⬇️  Download {block} · {src['key'].upper()} weekly table (CSV)",
                       dl.to_csv(index=False).encode(),
                       file_name=f"rainfall_{src['key']}_{block.replace(' ', '_')}.csv",
                       mime="text/csv")
