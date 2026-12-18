# Live Global Earthquake Dashboard
# --------------------------------
# Pulls the latest earthquakes from the USGS live feed and shows them
# on a map, plus a few charts to explore where, when and how strong they are.
#
# Sections added for the business analysis (Task 1, Part 2):
#   - Business questions and key findings (quantitative + what they mean)
#   - USA vs international comparison
#   - Sensitivity analysis (change one assumption, see if the conclusion holds)
#   - Executive Challenge tool (test a management claim about a region)
#   - Analytical decision log
#
# Run with:   streamlit run dashboard.py
# Needs:      pip install streamlit pandas plotly requests
# Optional:   pip install streamlit-autorefresh   (for the auto-refresh option)
# Optional:   put earthquakes_snapshot_25Nov_2Dec_2026.csv in the same folder
#             to analyse the saved week used in the notebook, Tableau and report

import os

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="Live Earthquake Dashboard", layout="wide")

# USGS publishes a separate feed for each time window
FEEDS = {
    "Past hour": "all_hour",
    "Past day": "all_day",
    "Past 7 days": "all_week",
    "Past 30 days": "all_month",
}
FEED_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/{}.geojson"

# Saved week used in the notebook, Tableau story and report
SNAPSHOT_FILE = "earthquakes_snapshot_25Nov_2Dec_2026.csv"

# The feed writes the same place in different ways (e.g. "CA" and "California"),
# so I merge these before counting regions
REGION_FIXES = {
    "CA": "California",
    "MX": "Mexico",
    "B.C., MX": "Mexico",
    "Japan region": "Japan",
}

# US states and territories (the Tableau Location Type list, plus other states that can appear in live data)
USA_REGIONS = ["California", "Alaska", "Texas", "Hawaii", "Utah", "Nevada", "Montana",
               "New Mexico", "Washington", "Oregon", "Oklahoma", "Puerto Rico", "Idaho",
               "Wyoming", "Colorado", "Missouri", "Tennessee", "Arizona", "New Hampshire",
               "U.S. Virgin Islands", "Arkansas", "Kansas", "Kentucky", "Illinois",
               "Indiana", "Ohio", "Maine", "Virginia", "North Carolina", "South Carolina",
               "Georgia", "New York", "New Jersey", "Pennsylvania", "Nebraska",
               "South Dakota", "North Dakota", "Louisiana", "Mississippi", "Alabama"]


def severity(mag):
    """Put each quake into a simple strength group (same bands as my Tableau work)."""
    if mag >= 6:
        return "Strong (6+)"
    if mag >= 4:
        return "Moderate (4-5.9)"
    if mag >= 2:
        return "Light (2-3.9)"
    return "Minor (<2)"


SEVERITY_ORDER = ["Minor (<2)", "Light (2-3.9)", "Moderate (4-5.9)", "Strong (6+)"]
SEVERITY_COLOURS = {
    "Minor (<2)": "#59a14f",
    "Light (2-3.9)": "#edc948",
    "Moderate (4-5.9)": "#f28e2b",
    "Strong (6+)": "#e15759",
}
LOCATION_COLOURS = {"USA": "#4e79a7", "International": "#f28e2b"}


# ---------- Load and clean the data ----------
# Cached for 60 seconds because the USGS feed only updates about once a minute
@st.cache_data(ttl=60)
def load_data(feed):
    response = requests.get(FEED_URL.format(feed), timeout=30)
    response.raise_for_status()
    quakes = pd.json_normalize(response.json()["features"])

    if quakes.empty:
        return pd.DataFrame(columns=["time", "place", "magnitude", "depth_km",
                                     "lat", "lon", "region", "region_raw", "severity"])

    # time comes in milliseconds; coordinates come as [lon, lat, depth]
    quakes["time"] = pd.to_datetime(quakes["properties.time"], unit="ms")
    quakes["lon"] = quakes["geometry.coordinates"].str[0]
    quakes["lat"] = quakes["geometry.coordinates"].str[1]
    quakes["depth_km"] = quakes["geometry.coordinates"].str[2]
    quakes = quakes.rename(columns={"properties.mag": "magnitude",
                                    "properties.place": "place"})

    quakes = quakes[["time", "place", "magnitude", "depth_km", "lat", "lon"]]
    quakes = quakes.dropna()
    quakes = quakes[quakes["magnitude"] >= 0]   # a few tiny events have negative magnitudes

    # Region = the part after the last comma, e.g. "10 km N of Cobb, CA" -> "CA" -> "California"
    # region_raw keeps the unmerged spelling for the sensitivity analysis
    quakes["region_raw"] = quakes["place"].str.split(", ").str[-1]
    quakes["region"] = quakes["region_raw"].replace(REGION_FIXES)
    quakes["severity"] = quakes["magnitude"].apply(severity)
    return quakes


@st.cache_data
def load_snapshot(path):
    """Load the saved week (already cleaned by the preprocessing notebook)."""
    quakes = pd.read_csv(path, parse_dates=["time"])
    quakes["region_raw"] = quakes["region"]
    quakes["region"] = quakes["region_raw"].replace(REGION_FIXES)
    quakes["severity"] = quakes["magnitude"].apply(severity)
    return quakes[["time", "place", "magnitude", "depth_km", "lat", "lon",
                   "region", "region_raw", "severity"]]


def range_slider(label, low, high):
    """Slider that still works when every quake has the same value (e.g. only one quake)."""
    if low == high:
        high = low + 0.1
    return st.sidebar.slider(label, low, high, (low, high))


def pct(part, whole):
    return 0.0 if whole == 0 else part / whole * 100


def distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (haversine), used to find aftershocks near a mainshock."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# ---------- Sidebar ----------
st.sidebar.header("Filters")

snapshot_available = os.path.exists(SNAPSHOT_FILE)
source_options = ["Live USGS feed"]
if snapshot_available:
    source_options.append("Saved week (25 Nov - 2 Dec 2026)")
source = st.sidebar.radio("Data source", source_options,
                          help="The saved week matches the notebook, Tableau story and report.")

if source == "Live USGS feed":
    period = st.sidebar.selectbox("Time period", list(FEEDS.keys()), index=2)

    if st.sidebar.button("Refresh data now"):
        st.cache_data.clear()

    if st.sidebar.checkbox("Auto-refresh every 60 seconds"):
        try:
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=60_000, key="auto")
        except ImportError:
            st.sidebar.warning("Run: pip install streamlit-autorefresh")

    try:
        df = load_data(FEEDS[period])
    except Exception as err:
        st.error(f"Could not load data from USGS: {err}")
        st.stop()
else:
    period = "Saved week"
    df = load_snapshot(SNAPSHOT_FILE)

if df.empty:
    st.warning("USGS has no earthquakes for this time period yet. Try a longer period.")
    st.stop()

# USA or international (used in the comparison and sensitivity sections)
df["location_type"] = np.where(df["region"].isin(USA_REGIONS), "USA", "International")

mag_range = range_slider("Magnitude range",
                         float(df["magnitude"].min()), float(df["magnitude"].max()))
# Depth can be slightly negative (above sea level), so the slider starts at the real minimum
depth_range = range_slider("Depth (km)",
                           float(df["depth_km"].min()), float(df["depth_km"].max()))

filtered = df[df["magnitude"].between(*mag_range)
              & df["depth_km"].between(*depth_range)]


# ---------- Header and key numbers ----------
st.title("Live Global Earthquake Dashboard")
if source == "Live USGS feed":
    st.caption("Source: USGS Earthquake Hazards Program. All times in UTC. "
               f"Last loaded: {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S} UTC")
else:
    st.caption("Source: USGS Earthquake Hazards Program, saved week 25 Nov - 2 Dec 2026. "
               "All times in UTC.")

with st.expander("Business questions this dashboard answers", expanded=False):
    st.markdown(
        "An insurer or emergency-planning team needs to decide where to focus monitoring, "
        "reserves and response capacity. The dashboard investigates four questions:\n\n"
        "1. **Where** is seismic activity concentrated, and does high volume mean high risk?\n"
        "2. **When** does activity happen: steadily, or in clusters?\n"
        "3. **How strong and how deep** are most earthquakes, and what share could cause damage?\n"
        "4. **USA vs international:** are international earthquakes really stronger?")

if filtered.empty:
    st.warning("No earthquakes match the current filters.")
    st.stop()

strongest = filtered.loc[filtered["magnitude"].idxmax()]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total earthquakes", f"{len(filtered):,}")
c2.metric("Significant (M4+)", f"{(filtered['magnitude'] >= 4).sum():,}")
c3.metric("Strongest", f"M{strongest['magnitude']:.1f}")
c4.metric("Average depth (km)", f"{filtered['depth_km'].mean():.1f}")
st.write(f"Strongest event: **M{strongest['magnitude']:.1f}, {strongest['place']}** "
         f"({strongest['time']:%d %b %Y, %H:%M} UTC)")


# ---------- Map ----------
st.subheader("Where are earthquakes happening?")
fig_map = px.scatter_geo(
    filtered, lat="lat", lon="lon",
    size=filtered["magnitude"].clip(lower=0.1),   # size can't be 0
    color="severity",
    category_orders={"severity": SEVERITY_ORDER},
    color_discrete_map=SEVERITY_COLOURS,
    hover_name="place",
    hover_data={"magnitude": True, "depth_km": True, "time": True,
                "lat": False, "lon": False, "severity": False},
    projection="natural earth",
)
fig_map.update_layout(height=500, margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig_map, use_container_width=True)


# ---------- Charts ----------
left, right = st.columns(2)

with left:
    st.subheader("How strong are most earthquakes?")
    fig_hist = px.histogram(filtered, x="magnitude", nbins=40, color="severity",
                            category_orders={"severity": SEVERITY_ORDER},
                            color_discrete_map=SEVERITY_COLOURS)
    fig_hist.update_layout(xaxis_title="Magnitude", yaxis_title="Number of earthquakes",
                           bargap=0.05)
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Top 10 most active regions")
    top = filtered["region"].value_counts().head(10).reset_index()
    top.columns = ["region", "count"]
    fig_bar = px.bar(top, x="count", y="region", orientation="h", text="count")
    fig_bar.update_layout(yaxis={"categoryorder": "total ascending"},
                          xaxis_title="Number of earthquakes", yaxis_title="")
    st.plotly_chart(fig_bar, use_container_width=True)

with right:
    st.subheader("Earthquakes over time")
    # Pick a sensible time bucket for each period
    bucket = {"Past hour": "5min", "Past day": "h",
              "Past 7 days": "h", "Past 30 days": "D", "Saved week": "h"}[period]
    over_time = (filtered.set_index("time").resample(bucket)
                 .size().reset_index(name="count"))
    fig_line = px.line(over_time, x="time", y="count")
    fig_line.update_layout(xaxis_title="Time (UTC)", yaxis_title="Number of earthquakes")
    st.plotly_chart(fig_line, use_container_width=True)

    st.subheader("Are deeper earthquakes stronger?")
    fig_sc = px.scatter(filtered, x="depth_km", y="magnitude", color="severity",
                        category_orders={"severity": SEVERITY_ORDER},
                        color_discrete_map=SEVERITY_COLOURS,
                        opacity=0.5, hover_name="place")
    fig_sc.update_layout(xaxis_title="Depth (km)", yaxis_title="Magnitude")
    st.plotly_chart(fig_sc, use_container_width=True)


# ---------- USA vs international ----------
st.subheader("USA vs international: are international earthquakes stronger?")
by_location = (filtered.groupby("location_type")
               .agg(earthquakes=("magnitude", "size"),
                    avg_magnitude=("magnitude", "mean"),
                    significant_m4=("magnitude", lambda m: int((m >= 4).sum())),
                    median_depth_km=("depth_km", "median"))
               .reindex(["USA", "International"]).dropna(how="all"))
u1, u2 = st.columns([2, 3])
with u1:
    st.dataframe(by_location.round(2), use_container_width=True)
with u2:
    fig_loc = px.box(filtered, x="location_type", y="magnitude", color="location_type",
                     color_discrete_map=LOCATION_COLOURS,
                     category_orders={"location_type": ["USA", "International"]})
    fig_loc.update_layout(showlegend=False, xaxis_title="", yaxis_title="Magnitude",
                          height=300, margin=dict(t=10))
    st.plotly_chart(fig_loc, use_container_width=True)


# ---------- Key findings (quantitative + what they mean) ----------
st.header("Key findings")
st.caption("Calculated from the data currently shown, so they update with the filters.")

n = len(filtered)
counts = filtered["region"].value_counts()
top2 = counts.head(2)
top2_share = pct(top2.sum(), n)
m4_count = int((filtered["magnitude"] >= 4).sum())
below2 = pct((filtered["magnitude"] < 2).sum(), n)
shallow = pct((filtered["depth_km"] < 70).sum(), n)
hourly = filtered["time"].dt.hour.value_counts()
loc_avg = filtered.groupby("location_type")["magnitude"].mean()

findings = [
    ("1. Activity is concentrated, but volume is not risk",
     f"{' and '.join(top2.index)} account for {top2_share:.1f}% of all earthquakes, "
     f"but only {m4_count:,} events ({pct(m4_count, n):.1f}%) reached M4+ "
     f"and {below2:.1f}% were below M2.",
     "Counting events overstates risk where monitoring is dense. Pricing and reserves "
     "should follow the frequency of M4+ events, not total counts."),
    ("2. Activity is clustered in time, not by time of day",
     f"Totals by hour of day range only from {hourly.min()} to {hourly.max()}, "
     "while the time chart shows spikes after large events.",
     "Claims and response demand arrive in bursts after big events, so surge capacity "
     "matters more than shift patterns."),
    ("3. Most earthquakes are shallow",
     f"{shallow:.1f}% of events were shallower than 70 km "
     f"(median depth {filtered['depth_km'].median():.1f} km).",
     "Shallow events cause the strongest shaking at the surface, so depth should sit "
     "alongside magnitude in exposure scoring."),
    ("4. International earthquakes look stronger (tested below)",
     f"Average magnitude: USA M{loc_avg.get('USA', np.nan):.1f} vs international "
     f"M{loc_avg.get('International', np.nan):.1f}.",
     "At first sight international portfolios carry more risk per event. "
     "Sensitivity test B checks whether this is real."),
]
for title, evidence, meaning in findings:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.markdown(f"*Evidence:* {evidence}")
        st.markdown(f"*What it means for the business:* {meaning}")


# ---------- Sensitivity analysis ----------
st.header("Sensitivity analysis")
st.caption("Each test changes one assumption or data-processing decision and checks whether "
           "the conclusion still holds. Tests use all data for the selected source and "
           "period (the sidebar sliders are ignored here).")

tab_a, tab_b, tab_c, tab_d, tab_e = st.tabs([
    "A. Significance threshold", "B. Detection bias", "C. Region merging",
    "D. Remove busiest days", "E. Depth vs magnitude"])

with tab_a:
    threshold = st.select_slider("What counts as 'significant'?",
                                 options=[3.0, 3.5, 4.0, 4.5, 5.0], value=4.0,
                                 format_func=lambda v: f"M{v}+")
    rows = []
    for t in [3.0, 4.0, 5.0, threshold]:
        s = df[df["magnitude"] >= t]
        rows.append({"Threshold": f"M{t}+", "Earthquakes": len(s),
                     "Share of all (%)": round(pct(len(s), len(df)), 1),
                     "International share (%)": round(pct((s["location_type"] == "International").sum(), len(s)), 1),
                     "Top region": s["region"].value_counts().index[0] if len(s) else "-"})
    st.dataframe(pd.DataFrame(rows).drop_duplicates("Threshold"), use_container_width=True,
                 hide_index=True)
    st.info("**Conclusion:** the share of significant events changes with the threshold, "
            "but the main message (most earthquakes are minor) holds at every level.")

with tab_b:
    st.markdown("US sensor networks record very small earthquakes, while USGS mostly records "
                "only larger events abroad. Removing small events makes the comparison fair; "
                "USGS lists include most worldwide events of M4.5 and above.")
    min_mag = st.select_slider("Keep only events at or above",
                               options=[0.0, 2.5, 3.5, 4.5, 5.0], value=4.5,
                               format_func=lambda v: "All events" if v == 0 else f"M{v}+")
    rows = []
    for m in [0.0, 2.5, 4.5]:
        s = df[df["magnitude"] >= m]
        avg = s.groupby("location_type")["magnitude"].mean()
        rows.append({"Events included": "All events" if m == 0 else f"M{m}+",
                     "Earthquakes": len(s),
                     "USA share (%)": round(pct((s["location_type"] == "USA").sum(), len(s)), 1),
                     "Avg magnitude USA": round(avg.get("USA", np.nan), 2),
                     "Avg magnitude international": round(avg.get("International", np.nan), 2)})
    bias = pd.DataFrame(rows)
    b1, b2 = st.columns([3, 2])
    with b1:
        st.dataframe(bias, use_container_width=True, hide_index=True)
    with b2:
        fig_bias = px.bar(bias, x="Events included", y="USA share (%)", text="USA share (%)")
        fig_bias.update_traces(marker_color=LOCATION_COLOURS["USA"])
        fig_bias.update_layout(height=260, margin=dict(t=10), yaxis_range=[0, 105])
        st.plotly_chart(fig_bias, use_container_width=True)

    s = df[df["magnitude"] >= min_mag]
    avg = s.groupby("location_type")["magnitude"].mean()
    gap_all = df.groupby("location_type")["magnitude"].mean()
    if {"USA", "International"} <= set(avg.index):
        gap = avg["International"] - avg["USA"]
        full_gap = gap_all.get("International", np.nan) - gap_all.get("USA", np.nan)
        verdict = ("the gap largely disappears, so it was mainly detection bias"
                   if abs(gap) < 0.5 else "a real gap remains")
        st.info(f"**Conclusion at your setting:** the international-minus-USA gap is "
                f"{gap:+.2f} magnitude units (vs {full_gap:+.2f} with all events): {verdict}.")
    else:
        st.info("Not enough USA and international events at this setting to compare.")

with tab_c:
    raw = df["region_raw"].value_counts().head(5).reset_index()
    raw.columns = ["Region (raw spelling)", "Count"]
    merged = df["region"].value_counts().head(5).reset_index()
    merged.columns = ["Region (merged)", "Count "]
    st.dataframe(pd.concat([raw, merged], axis=1), use_container_width=True, hide_index=True)
    same_top = raw.iloc[0, 0].replace("CA", "California") == merged.iloc[0, 0]
    st.info("**Conclusion:** merging spellings such as 'CA' and 'California' "
            + ("does not change which region ranks first." if same_top
               else "changes which region ranks first, so merging matters."))

with tab_d:
    daily = df.set_index("time").resample("D").size()
    busiest = daily.nlargest(2).index.date
    st.markdown(f"Busiest days in this data: **{', '.join(d.strftime('%d %b') for d in busiest)}**.")
    quiet = df[~df["time"].dt.date.isin(busiest)]
    if len(quiet):
        q_counts = quiet["region"].value_counts()
        top2_all = df["region"].value_counts().head(2)
        comp = pd.DataFrame({
            "Measure": [f"Share in {' + '.join(top2_all.index)} (%)", "M4+ share (%)",
                        "Below M2 share (%)"],
            "All days": [round(pct(top2_all.sum(), len(df)), 1),
                         round(pct((df["magnitude"] >= 4).sum(), len(df)), 1),
                         round(pct((df["magnitude"] < 2).sum(), len(df)), 1)],
            "Without busiest days": [round(pct(q_counts.reindex(top2_all.index).fillna(0).sum(), len(quiet)), 1),
                                     round(pct((quiet["magnitude"] >= 4).sum(), len(quiet)), 1),
                                     round(pct((quiet["magnitude"] < 2).sum(), len(quiet)), 1)],
        })
        st.dataframe(comp, use_container_width=True, hide_index=True)
        st.info("**Conclusion:** if the same regions still lead and most events are still "
                "minor, the findings are not driven by one or two unusual days.")

with tab_e:
    overall = df["depth_km"].corr(df["magnitude"])
    within = df.groupby("location_type").apply(
        lambda g: g["depth_km"].corr(g["magnitude"]) if len(g) > 2 else np.nan)
    st.dataframe(pd.DataFrame({"Group": ["All events"] + list(within.index),
                               "Correlation (r)": [round(overall, 2)] + list(within.round(2))}),
                 use_container_width=True, hide_index=True)
    st.info("**Conclusion:** if r is much weaker within each group than overall, the "
            "depth-magnitude link is mostly explained by location (deep events are mostly "
            "international, and only large ones are detected).")


# ---------- Executive Challenge ----------
st.header("Executive Challenge: test a management claim")
st.markdown("*Claim: \"The region with the most significant (M4+) earthquakes is our "
            "highest-risk region.\"* Pick a region, then remove its largest event and the "
            "aftershocks that followed it, to see whether the claim survives.")

m4_regions = df[df["magnitude"] >= 4]["region"].value_counts()
if m4_regions.empty:
    st.info("No M4+ events in this data.")
else:
    e1, e2, e3 = st.columns(3)
    region = e1.selectbox("Region", m4_regions.index.tolist())
    hours = e2.slider("Aftershock window (hours)", 6, 72, 24, step=6)
    radius = e3.slider("Aftershock radius (km)", 100, 500, 300, step=50)

    reg = df[df["region"] == region]
    main = reg.loc[reg["magnitude"].idxmax()]
    near = distance_km(main["lat"], main["lon"], reg["lat"], reg["lon"]) <= radius
    window = (reg["time"] >= main["time"]) & (reg["time"] <= main["time"] + pd.Timedelta(hours=hours))
    sequence = reg[near & window]
    rest = reg.drop(sequence.index)

    others = df[df["region"] != region]
    other_m4 = others[others["magnitude"] >= 4]["region"].value_counts()
    rest_m4 = int((rest["magnitude"] >= 4).sum())

    x1, x2, x3 = st.columns(3)
    x1.metric(f"{region}: M4+ events", int((reg["magnitude"] >= 4).sum()))
    x2.metric("From the largest event's sequence", int((sequence["magnitude"] >= 4).sum()),
              help=f"M{main['magnitude']:.1f}, {main['place']}, {main['time']:%d %b %H:%M} UTC")
    x3.metric("From the rest of the period", rest_m4)

    if len(other_m4):
        rival, rival_n = other_m4.index[0], int(other_m4.iloc[0])
        if rest_m4 >= rival_n:
            st.success(f"Without the sequence, {region} still has the most M4+ events "
                       f"({rest_m4} vs {rival_n} in {rival}). The claim holds.")
        else:
            st.warning(f"Without the sequence, {region} has {rest_m4} M4+ events, fewer "
                       f"than {rival} ({rival_n}). The claim does not hold: the count was "
                       "driven by one event and its aftershocks.")


# ---------- Analytical decision log ----------
st.header("Analytical decision log")
st.caption("Key decisions from the analysis (figures from the saved week, 25 Nov - 2 Dec 2026).")
decision_log = pd.DataFrame([
    ["The feed is nested GeoJSON, with time in milliseconds and coordinates in one list",
     "Flattened the JSON, converted time, split coordinates",
     "A flat table is needed for pandas, Streamlit and Tableau"],
    ["Some events have negative magnitudes",
     "Removed them and any rows with missing values (2,335 to 2,244 records)",
     "Negative values are tiny events outside the scope of a risk analysis"],
    ["Small negative depths (down to -3.4 km)", "Kept them",
     "They are valid: the event was located above sea level"],
    ["The same place appears as 'CA' and 'California'",
     "Merged region spellings (test C)",
     "Otherwise California is split in two and under-ranked"],
    ["64 events sit exactly on M2.0, M4.0 or M6.0",
     "Made each band include its lower edge, as in Tableau",
     "Keeps both tools consistent; the Minor share moves from 66.2% to 64.0%"],
    ["USA events average M1.8 vs M4.3 abroad",
     "Added a minimum-magnitude test (test B)",
     "At M4.5+ the gap disappears, so it was detection bias"],
    ["Alaska has the most M4+ events (93)",
     "Added the Executive Challenge tool to remove the largest event's aftershocks",
     "78 came from one M7.4 sequence; the rest of Alaska had 15, fewer than Indonesia (19)"],
    ["The live feed changes every minute",
     "Added a saved-week data source",
     "Makes the findings reproducible and consistent with Tableau and the report"],
], columns=["What I found", "What I changed", "Why"])
st.dataframe(decision_log, use_container_width=True, hide_index=True)


# ---------- Data table and download ----------
st.subheader("Data table")
st.dataframe(filtered.sort_values("time", ascending=False),
             use_container_width=True, height=300)

st.download_button("Download filtered data (CSV)",
                   filtered.to_csv(index=False).encode("utf-8"),
                   file_name="earthquakes_filtered.csv",
                   mime="text/csv")
