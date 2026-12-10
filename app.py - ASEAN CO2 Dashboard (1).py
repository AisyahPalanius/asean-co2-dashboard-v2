"""
Drivers of CO2 Emissions per Capita in ASEAN: A Panel Data Dashboard and Scenario Analyzer, 1990 to 2020
SM44503 Special Topics in Mathematics with Economic Applications

Research question : What drives CO2 emissions per capita in ASEAN?
Model             : Country fixed-effects panel regression (estimated in R, script 01_panel_analysis.R)
                        ln(CO2_it) = a_i + b1*g_it + b2*Renew_it + b3*Industry_it + b4*Urban_it + b5*FDI_it + e_it
                        g = ln(GDPpc) - centre
Design rule       : Every model number shown in this app is READ from the CSV files in /model
                    (exported by the R script). Nothing is hard-coded.
Run               : python -m streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
# Folder layout: data/ and model/ next to app.py. If the files were uploaded flat (all in one folder),
# the app falls back to looking next to app.py.
DATA = BASE / "data" / "asean_panel_analysis_ready.csv"
if not DATA.exists():
    DATA = BASE / "asean_panel_analysis_ready.csv"
MODEL = BASE / "model" if (BASE / "model").is_dir() else BASE

st.set_page_config(page_title="Drivers of CO2 per capita in ASEAN", layout="wide")

# ----------------------------------------------------------------------------
# Constants and labels
# ----------------------------------------------------------------------------
LABELS = {
    "co2_pc": "CO2",
    "gdp_pc": "GDP",
    "renew_pct": "Renewables",
    "industry_pct": "Industry",
    "urban_pct": "Urban",
    "fdi_pct": "FDI",
    "pop_density": "Density",
    "trade_pct": "Trade",
    "energy_pc": "Energy",
    "fossil_pct": "Fossil",
    "ln_co2_pc": "ln CO2",
    "ln_gdp_pc": "ln GDP",
}
# Variable guide: short name -> full World Bank indicator name, unit and code.
# Names and units checked against the World Bank indicator records (api.worldbank.org/v2/indicator/<code>).
VAR_GUIDE = [
    ("CO2", "CO2 emissions (metric tons per capita)", "metric tons per person", "EN.ATM.CO2E.PC", "Outcome (modelled in logs)"),
    ("GDP", "GDP per capita (constant 2015 US$)", "constant 2015 US$ per person", "NY.GDP.PCAP.KD", "Driver (modelled as centred ln GDP)"),
    ("Renewables", "Renewable energy consumption (% of total final energy consumption)", "% of final energy", "EG.FEC.RNEW.ZS", "Driver"),
    ("Industry", "Industry (including construction), value added (% of GDP)", "% of GDP", "NV.IND.TOTL.ZS", "Driver"),
    ("Urban", "Urban population (% of total population)", "% of population", "SP.URB.TOTL.IN.ZS", "Driver"),
    ("FDI", "Foreign direct investment, net inflows (% of GDP)", "% of GDP", "BX.KLT.DINV.WD.GD.ZS", "Driver"),
    ("Trade", "Trade (% of GDP)", "% of GDP", "NE.TRD.GNFS.ZS", "Robustness check only"),
    ("Density", "Population density (people per sq. km of land area)", "people per sq. km", "EN.POP.DNST", "Exploration only"),
    ("Energy", "Energy use (kg of oil equivalent per capita)", "kg oil equivalent per person", "EG.USE.PCAP.KG.OE", "Exploration only"),
    ("Fossil", "Fossil fuel energy consumption (% of total)", "% of total energy", "EG.USE.COMM.FO.ZS", "Exploration only"),
]
UNIT = {"co2_pc": "t per person", "gdp_pc": "constant 2015 US$ per person", "renew_pct": "% of final energy",
        "industry_pct": "% of GDP", "urban_pct": "% of population", "fdi_pct": "% of GDP"}
EXPLORE_VARS = ["co2_pc", "gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct",
                "pop_density", "trade_pct", "energy_pc", "fossil_pct"]
MODEL_X = ["ln_gdp_c", "renew_pct", "industry_pct", "urban_pct", "fdi_pct"]
CONTROLS = ["renew_pct", "industry_pct", "urban_pct", "fdi_pct"]
TERM_LABEL = {
    "ln_gdp_c": "GDP (ln, centred)",
    "trade_pct": "Trade (robustness only)",
    "renew_pct": "Renewables (pp)",
    "industry_pct": "Industry (pp)",
    "urban_pct": "Urban (pp)",
    "fdi_pct": "FDI (pp)",
}
COUNTRY_NAMES = {}


# ----------------------------------------------------------------------------
# Loaders (every file is checked; the app stops with a clear message if missing)
# ----------------------------------------------------------------------------
@st.cache_data
def load_all():
    needed = ["fe_coefficients", "fe_vcov_driscoll_kraay", "fe_country_effects", "model_constants",
              "test_cases_R", "diagnostics_summary", "vif", "robustness_table", "out_of_sample", "standardised_effects"]
    missing = [n for n in needed if not (MODEL / f"{n}.csv").exists()]
    if missing or not DATA.exists():
        return None, missing
    out = {"data": pd.read_csv(DATA)}
    for n in needed:
        out[n] = pd.read_csv(MODEL / f"{n}.csv", index_col=0) if n == "fe_vcov_driscoll_kraay" else pd.read_csv(MODEL / f"{n}.csv")
    return out, []


bundle, missing = load_all()
if bundle is None:
    st.error("Required files are missing: " + ", ".join(missing or [str(DATA)]) +
             ". Run 01_panel_analysis.R in R and copy its output folder to /model (see README).")
    st.stop()

df = bundle["data"]
COUNTRY_NAMES = df.drop_duplicates("iso").set_index("iso")["country"].to_dict()
coef = bundle["fe_coefficients"].set_index("term")
V = bundle["fe_vcov_driscoll_kraay"].loc[MODEL_X, MODEL_X].values.astype(float)
beta = coef.loc[MODEL_X, "estimate"].values.astype(float)
fe_eff = bundle["fe_country_effects"].set_index("iso")["fixed_effect"].to_dict()
const = bundle["model_constants"].iloc[0]
CENTRE = float(const["centre_ln_gdp"])
SIGMA = float(const["sigma_resid"])
SMEAR = float(const["smearing_factor"])
main = df[df["main_model_complete"] == 1].copy()


# ----------------------------------------------------------------------------
# Model functions (the analyzer calculations)
# ----------------------------------------------------------------------------
def design_row(gdp, renew, industry, urban, fdi):
    """Build the regressor vector [g, renew, industry, urban, fdi] with g = ln(gdp) - centre."""
    g = np.log(gdp) - CENTRE
    return np.array([g, renew, industry, urban, fdi], dtype=float)


def predict_ln(iso, gdp, renew, industry, urban, fdi):
    """Model-implied ln(CO2 per capita) = alpha_i + x'beta."""
    return fe_eff[iso] + float(design_row(gdp, renew, industry, urban, fdi) @ beta)


def pct_change_ci(x0, x1):
    """% change in CO2 between two input vectors, with 95% CI from the Driscoll-Kraay covariance (delta method)."""
    dx = x1 - x0
    dln = float(dx @ beta)
    se = float(np.sqrt(max(dx @ V @ dx, 0.0)))
    return (np.exp(dln) - 1) * 100, (np.exp(dln - 1.96 * se) - 1) * 100, (np.exp(dln + 1.96 * se) - 1) * 100, dln, se


def income_elasticity():
    """With ln GDP entering linearly, the income elasticity is the coefficient b1 (SE from the D-K covariance)."""
    return float(beta[0]), float(np.sqrt(V[0, 0]))


def within_fit(d):
    """Independent re-estimation of the FE model in numpy (within transformation). Classical SEs."""
    d = d.dropna(subset=["ln_co2_pc"] + MODEL_X)
    if d["iso"].nunique() < 2 or len(d) < 30:
        return None
    y = d["ln_co2_pc"] - d.groupby("iso")["ln_co2_pc"].transform("mean")
    X = d[MODEL_X] - d.groupby("iso")[MODEL_X].transform("mean")
    Xv, yv = X.values, y.values
    XtX = Xv.T @ Xv
    if np.linalg.matrix_rank(XtX) < len(MODEL_X):
        return None
    b = np.linalg.solve(XtX, Xv.T @ yv)
    e = yv - Xv @ b
    dof = len(d) - d["iso"].nunique() - len(MODEL_X)
    cov = (e @ e / dof) * np.linalg.inv(XtX)
    return pd.DataFrame({"term": MODEL_X, "estimate": b, "se_classical": np.sqrt(np.diag(cov))}), cov, len(d), d["iso"].nunique()


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def asean_map(d, var, title):
    """Filled (choropleth) map of ASEAN countries for one variable in one year. The base map needs internet."""
    fig = px.choropleth(d, locations="iso", color=var, hover_name="country", color_continuous_scale="YlOrRd",
                        labels={var: LABELS[var]})
    fig.update_geos(scope="asia", lataxis_range=[-12, 30], lonaxis_range=[90, 142], showcountries=True,
                    countrycolor="white", showland=True, landcolor="#e3e3e3", showocean=True, oceancolor="#eaf3fb",
                    showframe=False)
    fig.update_layout(title=title, margin=dict(l=0, r=0, t=40, b=0), height=430)
    return fig


def var_guide_df():
    return pd.DataFrame(VAR_GUIDE, columns=["Short name", "What it stands for", "Unit", "World Bank code", "Role"])


def overview_narrative(d, first_y, last_y):
    """Plain-language summary generated from the filtered data (smart narrative)."""
    a = d[d["year"] == first_y].dropna(subset=["co2_pc"])
    b = d[d["year"] == last_y].dropna(subset=["co2_pc"])
    if a.empty or b.empty:
        return "Not enough data in this selection for a summary."
    if first_y == last_y:
        return f"In {last_y}, average CO2 per capita across the {b['iso'].nunique()} countries in view was {b['co2_pc'].mean():.2f} t."
    m0, m1 = a["co2_pc"].mean(), b["co2_pc"].mean()
    n = b["iso"].nunique()
    txt = (f"Across the {n} countr{'y' if n == 1 else 'ies'} in view, average CO2 per capita was {m0:.2f} t in {first_y} and "
           f"{m1:.2f} t in {last_y} ({(m1 / m0 - 1) * 100:+.0f}%). ")
    if n > 1:
        hi = b.sort_values("co2_pc").iloc[-1]
        lo = b.sort_values("co2_pc").iloc[0]
        txt += f"In {last_y} the highest was {hi['country']} ({hi['co2_pc']:.1f} t) and the lowest {lo['country']} ({lo['co2_pc']:.2f} t)."
        both = a.merge(b, on="iso", suffixes=("_0", "_1"))
        if len(both) > 1:
            both["chg"] = both["co2_pc_1"] / both["co2_pc_0"]
            up = both.sort_values("chg").iloc[-1]
            txt += f" The largest relative rise between the two years was {up['country_1']} (x{up['chg']:.1f})."
    return txt


# ----------------------------------------------------------------------------
# Sidebar: global filters used by the exploration tabs
# ----------------------------------------------------------------------------
PAGES = ["Overview", "Data explorer", "Trends", "Relationships", "Model results",
         "Diagnostics", "Scenario analyzer", "Verification", "Findings and guide"]

# Sidebar navigation styling: dark panel with a highlighted active item
st.markdown("""
<style>
[data-testid="stSidebar"] { background-color: #12264a; }
[data-testid="stSidebar"] * { color: #e8eefc; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.25rem; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    padding: 0.55rem 0.8rem; border-radius: 0.5rem; width: 100%; cursor: pointer; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background-color: rgba(255,255,255,0.10); }
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background-color: #c8102e; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("Drivers of CO2 per capita in ASEAN")
page = st.sidebar.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
with st.sidebar.expander("Variable guide: what the short names mean"):
    for sh, full, unit, code, role in VAR_GUIDE[:6]:
        st.markdown(f"**{sh}**: {full}. Unit: {unit}.")
    st.caption("All series are from the World Bank (see Data explorer for the full list and codes).")
st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
st.sidebar.caption("Filters apply to the Overview, Data explorer, Trends and Relationships pages.")
all_iso = sorted(df["iso"].unique())
sel_iso = st.sidebar.multiselect("Countries", all_iso, default=all_iso,
                                 format_func=lambda i: COUNTRY_NAMES.get(i, i))
yr_min, yr_max = int(df["year"].min()), int(df["year"].max())
sel_years = st.sidebar.slider("Years", yr_min, yr_max, (yr_min, yr_max))
only_complete = st.sidebar.checkbox("Use model sample only (complete cases)", value=False,
                                    help="Keeps the 295 country-years used in the regression.")
st.sidebar.markdown("---")
st.sidebar.caption("Source: World Bank WDI and ESG data (downloaded 5 Dec 2026). "
                   "Results are associations, not causal effects.")

if not sel_iso:
    st.warning("Select at least one country in the sidebar.")
    st.stop()
src = main if only_complete else df
fdf = src[src["iso"].isin(sel_iso) & src["year"].between(*sel_years)].copy()
if fdf.empty:
    st.warning("No data for this filter combination.")
    st.stop()


# ============================================================================
# 1. OVERVIEW
# ============================================================================
if page == PAGES[0]:
    st.title("Drivers of CO2 Emissions per Capita in ASEAN")
    st.caption("A panel data dashboard and scenario analyzer, 1990 to 2020")
    st.write("Panel of ten ASEAN countries, 1990 to 2020. A country fixed-effects regression measures how "
             "renewable energy, industry, urbanisation, FDI and income are associated with CO2 per capita. "
             "Results are associations, not causal effects.")
    last_y = int(fdf["year"].max())
    first_y = int(fdf["year"].min())
    a, b, c, d_ = st.columns(4)
    a.metric("Countries in view", fdf["iso"].nunique())
    b.metric("Observations", f"{len(fdf):,}")
    cur = fdf[fdf["year"] == last_y]["co2_pc"].mean()
    old = fdf[fdf["year"] == first_y]["co2_pc"].mean()
    c.metric(f"Mean CO2 per capita, {last_y}", f"{cur:.2f} t",
             f"{(cur / old - 1) * 100:+.0f}% vs {first_y}" if old and not np.isnan(old) else None)
    top = fdf[fdf["year"] == last_y].sort_values("co2_pc", ascending=False)
    d_.metric(f"Highest in {last_y}", COUNTRY_NAMES.get(top.iloc[0]["iso"], top.iloc[0]["iso"]) if len(top) else "n/a",
              f"{top.iloc[0]['co2_pc']:.1f} t" if len(top) else None, delta_color="off")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(fdf, x="year", y="co2_pc", color="country", labels={"co2_pc": "t per capita", "year": ""},
                      title="CO2 emissions per capita")
        st.plotly_chart(fig, width="stretch")
    with c2:
        bar = top.sort_values("co2_pc")
        fig = px.bar(bar, x="co2_pc", y="country", orientation="h", title=f"Ranking in {last_y}",
                     labels={"co2_pc": "t per capita", "country": ""})
        st.plotly_chart(fig, width="stretch")

    st.subheader(f"Filled map: CO2 per capita, {last_y}")
    mp = fdf[fdf["year"] == last_y].dropna(subset=["co2_pc"])
    if mp.empty:
        st.info("No data for the map in this selection.")
    else:
        st.plotly_chart(asean_map(mp, "co2_pc", f"CO2 (t per person), {last_y}"), width="stretch")
        st.caption("Needs an internet connection for the base map. Countries outside the filter are shown in grey.")
    st.subheader("Smart narrative")
    st.info(overview_narrative(fdf, first_y, last_y))
    st.subheader(f"CO2 per capita: {first_y} versus {last_y}")
    cb = fdf[fdf["year"].isin([first_y, last_y])].dropna(subset=["co2_pc"]).copy()
    cb["year"] = cb["year"].astype(str)
    if first_y != last_y and not cb.empty:
        st.plotly_chart(px.bar(cb.sort_values("co2_pc"), x="country", y="co2_pc", color="year", barmode="group",
                               labels={"co2_pc": "CO2 (t per person)", "country": "", "year": "Year"}), width="stretch")
    else:
        st.info("Choose a year range with at least two years to compare.")

    st.subheader("Model headline (estimated in R, fixed effects, Driscoll-Kraay standard errors)")
    k1, k2, k3 = st.columns(3)
    for col, term, word in [(k1, "renew_pct", "renewable share"), (k2, "industry_pct", "industry share"),
                            (k3, "urban_pct", "urbanisation")]:
        bhat, p = coef.loc[term, "estimate"], coef.loc[term, "p_value"]
        col.metric(f"+10 pp {word}", f"{(np.exp(10 * bhat) - 1) * 100:+.1f}% CO2", f"p {fmt_p(p)}", delta_color="off")
    st.caption("Percent change in CO2 per capita associated with a 10 percentage-point increase, other variables "
               "held constant: 100 x (exp(10 x beta) - 1). Association, not causation.")

# ============================================================================
# 2. DATA EXPLORER
# ============================================================================
if page == PAGES[1]:
    st.header("Data explorer")
    with st.expander("Variable guide: what each short name stands for", expanded=False):
        st.dataframe(var_guide_df(), width="stretch", hide_index=True)
        st.caption("Names, units and codes checked against the World Bank indicator records. GDP is GDP per capita in "
                   "constant 2015 US dollars (NY.GDP.PCAP.KD). In the regression, GDP enters as ln(GDP) centred at the sample mean; "
                   "(pp) means percentage points.")
    var = st.selectbox("Variable", EXPLORE_VARS, format_func=lambda v: LABELS[v], key="dx_var")
    cA, cB = st.columns([1, 1])
    with cA:
        st.subheader("Descriptive statistics")
        g = fdf.groupby("country")[var].describe()[["count", "mean", "std", "min", "50%", "max"]].round(3)
        g.loc["All selected"] = fdf[var].describe()[["count", "mean", "std", "min", "50%", "max"]].round(3)
        st.dataframe(g, width="stretch")
    with cB:
        st.subheader("Distribution")
        fig = px.box(fdf, x="country", y=var, points="all", labels={var: LABELS[var], "country": ""})
        st.plotly_chart(fig, width="stretch")
    st.subheader("Missing values (counts by country)")
    miss = fdf.groupby("country")[EXPLORE_VARS].apply(lambda x: x.isna().sum())
    st.dataframe(miss.style.background_gradient(cmap="Reds", axis=None), width="stretch")
    st.caption("Trade is empty for Myanmar in every year, so it is used only in a robustness check. "
               "Energy use and fossil share are excluded from the main model (near-identities with CO2).")
    st.subheader("Data table")
    shown = fdf[["country", "year"] + EXPLORE_VARS].sort_values(["country", "year"])
    st.dataframe(shown, width="stretch", height=300)
    st.download_button("Download filtered data (CSV)", shown.to_csv(index=False).encode(), "asean_filtered.csv", "text/csv")

# ============================================================================
# 3. TRENDS
# ============================================================================
if page == PAGES[2]:
    st.header("Trends and comparisons")
    tv = st.selectbox("Variable", EXPLORE_VARS, format_func=lambda v: LABELS[v], key="tr_var")
    mode = st.radio("Display", ["Level", "Indexed (first year in view = 100)", "Average annual growth (CAGR)"], horizontal=True)
    if mode == "Level":
        fig = px.line(fdf, x="year", y=tv, color="country", labels={tv: LABELS[tv]})
        st.plotly_chart(fig, width="stretch")
    elif mode.startswith("Indexed"):
        t = fdf.dropna(subset=[tv]).sort_values(["iso", "year"]).copy()
        t = t[t.groupby("iso")[tv].transform("first") > 0]
        t["index"] = t[tv] / t.groupby("iso")[tv].transform("first") * 100
        fig = px.line(t, x="year", y="index", color="country", labels={"index": "Index (start = 100)"})
        st.plotly_chart(fig, width="stretch")
    else:
        rows = []
        for iso, g in fdf.dropna(subset=[tv]).sort_values("year").groupby("iso"):
            if len(g) > 1 and g[tv].iloc[0] > 0 and g[tv].iloc[-1] > 0:
                n = g["year"].iloc[-1] - g["year"].iloc[0]
                rows.append({"country": COUNTRY_NAMES[iso], "from": int(g["year"].iloc[0]), "to": int(g["year"].iloc[-1]),
                             "CAGR (%)": ((g[tv].iloc[-1] / g[tv].iloc[0]) ** (1 / n) - 1) * 100})
        if rows:
            cg = pd.DataFrame(rows).sort_values("CAGR (%)")
            st.plotly_chart(px.bar(cg, x="CAGR (%)", y="country", orientation="h"), width="stretch")
            st.dataframe(cg.round(2), width="stretch")
        else:
            st.info("Not enough positive observations to compute growth.")
    st.subheader("Cross-country comparison in one year")
    yr = st.slider("Year", int(fdf["year"].min()), int(fdf["year"].max()), int(fdf["year"].max()), key="cmp_y")
    sl = fdf[fdf["year"] == yr].dropna(subset=[tv]).sort_values(tv)
    if sl.empty:
        st.info("No data for this year and variable.")
    else:
        st.plotly_chart(px.bar(sl, x=tv, y="country", orientation="h", labels={tv: LABELS[tv], "country": ""}),
                        width="stretch")
        st.plotly_chart(asean_map(sl, tv, f"{LABELS[tv]}, {yr}"), width="stretch")

# ============================================================================
# 4. RELATIONSHIPS
# ============================================================================
if page == PAGES[3]:
    st.header("Relationships between variables")
    c1, c2, c3 = st.columns(3)
    xv = c1.selectbox("X axis", EXPLORE_VARS, index=1, format_func=lambda v: LABELS[v], key="rx")
    yv = c2.selectbox("Y axis", EXPLORE_VARS, index=0, format_func=lambda v: LABELS[v], key="ry")
    logs = c3.checkbox("Log both axes", value=True)
    sc = fdf.dropna(subset=[xv, yv]).copy()
    if logs:
        sc = sc[(sc[xv] > 0) & (sc[yv] > 0)]
    if len(sc) < 3:
        st.info("Too few observations for this selection.")
    else:
        fig = px.scatter(sc, x=xv, y=yv, color="country", hover_data=["year"], log_x=logs, log_y=logs,
                         labels={xv: LABELS[xv], yv: LABELS[yv]})
        xs = np.log(sc[xv]) if logs else sc[xv]
        ys = np.log(sc[yv]) if logs else sc[yv]
        slope, icpt = np.polyfit(xs, ys, 1)
        rr = np.corrcoef(xs, ys)[0, 1]
        xx = np.linspace(xs.min(), xs.max(), 50)
        fig.add_trace(go.Scatter(x=np.exp(xx) if logs else xx, y=np.exp(icpt + slope * xx) if logs else icpt + slope * xx,
                                 mode="lines", name="Pooled trend", line=dict(color="black", dash="dash")))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Pooled correlation {'(logs)' if logs else ''}: r = {rr:.3f}, slope = {slope:.3f}, n = {len(sc)}. "
                   "Pooled slopes ignore country effects and can differ from the fixed-effects estimates.")

    st.subheader("Correlation matrix")
    cv = st.multiselect("Variables", EXPLORE_VARS, default=["co2_pc", "gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct"],
                        format_func=lambda v: LABELS[v], key="corr_vars")
    if len(cv) >= 2:
        cm = fdf[cv].dropna().corr()
        st.plotly_chart(px.imshow(cm.round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                                  x=[LABELS[v][:22] for v in cv], y=[LABELS[v][:22] for v in cv]),
                        width="stretch")
    else:
        st.info("Select at least two variables.")

    st.caption("Strong correlations between drivers (for example renewable share and urbanisation) are why the "
               "Diagnostics page reports variance inflation factors and tests the stability of each coefficient.")

# ============================================================================
# 5. DRIVERS (model results)
# ============================================================================
if page == PAGES[4]:
    st.header("Model results: what is associated with CO2 per capita?")
    st.write("Dependent variable: ln(CO2 per capita). Estimator: country fixed effects (within). "
             "Headline standard errors: Driscoll-Kraay (robust to heteroskedasticity, serial and cross-sectional correlation).")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observations", int(const["n_obs"]))
    m2.metric("Countries", int(const["n_countries"]))
    m3.metric("Within R-squared", f"{const['r2_within']:.3f}")
    m4.metric("Residual SD", f"{SIGMA:.3f}")
    _sd = bundle["standardised_effects"].set_index("term")
    _sig = [t for t in CONTROLS if coef.loc[t, "p_value"] < 0.05]
    _top = _sd.loc[_sig, "effect_pct"].abs().sort_values(ascending=False).index.tolist() if _sig else []
    st.info("Smart narrative: " + (
        "; ".join(f"a +10 pp rise in {TERM_LABEL[t].split(' (')[0].lower()} is associated with "
                  f"{(np.exp(10 * coef.loc[t, 'estimate']) - 1) * 100:+.0f}% CO2 per capita (p {fmt_p(coef.loc[t, 'p_value'])})"
                  for t in _top) + ". " if _top else "no control variable is significant at 5%. ") +
        f"GDP is {'significant' if coef.loc['ln_gdp_c', 'p_value'] < 0.05 else 'not significant'} "
        f"(p {fmt_p(coef.loc['ln_gdp_c', 'p_value'])}) and FDI is "
        f"{'significant' if coef.loc['fdi_pct', 'p_value'] < 0.05 else 'not significant'} (p {fmt_p(coef.loc['fdi_pct', 'p_value'])}). "
        "These are associations within countries over time, not causal effects.")
    ct = coef.loc[MODEL_X].copy()
    ct["effect_on_CO2_pct"] = np.where(ct.index.isin(CONTROLS), (np.exp(ct["estimate"]) - 1) * 100, np.nan)
    ct["t"] = ct["estimate"] / ct["se_driscoll_kraay"]
    ct.index = [TERM_LABEL[t] for t in ct.index]
    ct = ct.rename(columns={"estimate": "Coefficient", "se_driscoll_kraay": "Std. error (D-K)", "p_value": "p-value",
                            "effect_on_CO2_pct": "% change in CO2 per +1 pp", "t": "t-stat"})
    ct["p-value"] = ct["p-value"].map(fmt_p)
    st.dataframe(ct[["Coefficient", "Std. error (D-K)", "t-stat", "p-value", "% change in CO2 per +1 pp"]].round(4),
                 width="stretch")
    st.caption("A coefficient b on a percentage-point variable means CO2 changes by 100 x (exp(b) - 1) percent per "
               "1 pp increase. For ln GDP the coefficient is an elasticity (percent change in CO2 per 1% change in income).")

    st.subheader("Key influencers: which driver matters most? Effect of a +1 standard deviation change")
    sd_tab = bundle["standardised_effects"].copy()
    sd_tab["Driver"] = sd_tab["term"].map(TERM_LABEL)
    sd_tab = sd_tab.reindex(sd_tab["effect_pct"].abs().sort_values().index)
    fig = go.Figure(go.Bar(x=sd_tab["effect_pct"], y=sd_tab["Driver"], orientation="h",
                           error_x=dict(type="data", symmetric=False, array=(sd_tab["hi_pct"] - sd_tab["effect_pct"]).values,
                                        arrayminus=(sd_tab["effect_pct"] - sd_tab["lo_pct"]).values),
                           marker_color=np.where(sd_tab["p_value"] < 0.05, "#c8102e", "#9aa5b1")))
    fig.update_layout(xaxis_title="% change in CO2 per capita for +1 SD of the driver (95% CI)", yaxis_title="", height=360)
    fig.add_vline(x=0, line_width=1)
    st.plotly_chart(fig, width="stretch")
    show = sd_tab[["Driver", "sd", "effect_pct", "lo_pct", "hi_pct", "p_value"]].iloc[::-1].copy()
    show["p_value"] = show["p_value"].map(fmt_p)
    st.dataframe(show.rename(columns={"sd": "1 SD (model units)", "effect_pct": "Effect (%)", "lo_pct": "CI low (%)",
                                      "hi_pct": "CI high (%)", "p_value": "p-value"}).round(2),
                 width="stretch", hide_index=True)
    st.caption("Red bars are significant at 5%, grey bars are not. SDs are computed over the whole model sample, so "
               "they include differences between countries, while the fixed-effects coefficients use within-country "
               "variation. Read the chart as a comparison of scale, not as a forecast. Association, not causation.")

    st.subheader("Are the drivers stable? Robustness across samples and specifications")
    rb = bundle["robustness_table"].copy()
    main_spec = rb["spec"].iloc[0]
    rows = []
    for t in MODEL_X:
        sub = rb[rb["term"] == t]
        msign = np.sign(coef.loc[t, "estimate"])
        same = int(((sub["p_value"] < 0.05) & (np.sign(sub["estimate"]) == msign)).sum())
        rows.append({"Driver": TERM_LABEL[t], "Specifications": len(sub), "Significant, same sign as main": same,
                     "Min estimate": sub["estimate"].min(), "Max estimate": sub["estimate"].max(),
                     "Sign changes": bool(sub["estimate"].lt(0).any() and sub["estimate"].gt(0).any())})
    st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)
    pick = st.selectbox("Driver to inspect", MODEL_X, index=1, format_func=lambda t: TERM_LABEL[t], key="rb_term")
    sub = rb[rb["term"] == pick].copy()
    fig = go.Figure(go.Scatter(x=sub["estimate"], y=sub["spec"], mode="markers",
                               error_x=dict(type="data", array=1.96 * sub["se"].values),
                               marker=dict(size=9, color=np.where(sub["p_value"] < 0.05, "#c8102e", "#9aa5b1"))))
    fig.add_vline(x=0, line_width=1, line_dash="dot")
    fig.update_layout(xaxis_title=f"Coefficient on {TERM_LABEL[pick]} (95% CI, Driscoll-Kraay)", yaxis_title="",
                      yaxis=dict(autorange="reversed"), height=360)
    st.plotly_chart(fig, width="stretch")
    full_tab = rb.copy()
    full_tab["term"] = full_tab["term"].map(lambda t: TERM_LABEL.get(t, t))
    full_tab["p_value"] = full_tab["p_value"].map(fmt_p)
    with st.expander("Full robustness table (estimated in R)"):
        st.dataframe(full_tab.round(4), width="stretch", hide_index=True)
    st.caption("Each row re-estimates the fixed-effects model on a different sample or specification: dropping "
               "Singapore and Brunei, dropping 2020, using 2000 to 2020 only, adding trade (Myanmar has no trade data), "
               "and dropping urbanisation, which overlaps with renewable share.")

    st.subheader("Live re-estimation on a chosen subsample")
    st.caption("This independent numpy implementation of the within estimator re-fits the model on the countries and "
               "years you pick. It reports point estimates with classical standard errors; use the R tables above for "
               "headline inference.")
    lc1, lc2 = st.columns(2)
    keep = lc1.multiselect("Countries to include", sorted(main["iso"].unique()), default=sorted(main["iso"].unique()),
                           format_func=lambda i: COUNTRY_NAMES[i], key="live_c")
    lyrs = lc2.slider("Years", yr_min, yr_max, (yr_min, yr_max), key="live_y")
    sub = main[main["iso"].isin(keep) & main["year"].between(*lyrs)]
    res = within_fit(sub)
    if res is None:
        st.warning("Not enough data or the regressors are collinear in this subsample. Add countries or years.")
    else:
        tab, cov, n, k = res
        tab["t"] = tab["estimate"] / tab["se_classical"]
        tab["term"] = tab["term"].map(TERM_LABEL)
        st.dataframe(tab.round(4), width="stretch", hide_index=True)
        st.write(f"n = {n}, countries = {k}.")
        if len(keep) == main["iso"].nunique() and lyrs == (yr_min, yr_max):
            diff = np.abs(tab["estimate"].values - beta).max()
            st.success(f"Full sample selected: maximum difference from the R coefficients = {diff:.2e}.")

# ============================================================================
# 6. RELIABILITY CHECKS (diagnostics, VIF, out-of-sample, residuals)
# ============================================================================
if page == PAGES[5]:
    st.header("Diagnostics: how reliable is the model?")
    EXPLAIN = {
        "Chow F test (pooled vs FE)": "Tests whether country intercepts differ. Rejection means pooled OLS is inappropriate.",
        "Breusch-Pagan LM (pooled vs RE)": "Tests for a random country effect. Rejection means country effects matter.",
        "Hausman (RE vs FE)": "Tests whether random effects is consistent. Rejection favours fixed effects, which is the chosen estimator.",
        "Breusch-Pagan": "Tests constant residual variance. Rejection means standard errors should be robust.",
        "Breusch-Godfrey (order 1)": "Tests first-order serial correlation. Rejection means errors are correlated over time, so robust standard errors are needed.",
        "Wooldridge first-difference": "Alternative serial correlation test. Compare with Breusch-Godfrey: if they disagree the evidence is mixed.",
        "Pesaran CD": "Tests whether countries' shocks are correlated. Rejection means cross-sectional dependence; Driscoll-Kraay errors allow for it.",
        "Jarque-Bera": "Tests normality of residuals. Rejection (heavy tails) means inference relies on robust errors and large-sample behaviour.",
        "RESET (LSDV)": "Tests functional-form misspecification. Rejection means the model omits some non-linearity or variables.",
    }
    dg = bundle["diagnostics_summary"].copy()
    dg["Interpretation"] = dg["test"].map(EXPLAIN).fillna("Im-Pesaran-Shin test; H0: all series have a unit root. Not rejecting means the series may be non-stationary.")
    dg = dg.rename(columns={"group": "Group", "test": "Test", "h0": "H0", "statistic": "Statistic", "p_value": "p-value",
                            "decision": "Decision at 5%"})
    dg["p-value"] = dg["p-value"].map(fmt_p)
    st.subheader("Statistical tests")
    st.dataframe(dg.round(4), width="stretch", hide_index=True)
    nr = dg[(dg["Group"].str.startswith("Panel unit root")) & (dg["Decision at 5%"] == "Do not reject H0")]["Test"].tolist()
    st.caption("Panel unit roots use the balanced subset of countries with full series. Series that do not reject a unit root "
               "in levels in this run: " + (", ".join(t.replace("IPS: ", "") for t in nr) if nr else "none") +
               ". Consider a cointegration check in EViews.")

    st.subheader("Multicollinearity (VIF, from R)")
    v = bundle["vif"].copy()
    v["Reading"] = np.where(v["VIF"] > 10, "High (above 10)", np.where(v["VIF"] > 5, "Moderate (5 to 10)", "Low"))
    v["variable"] = v["variable"].map(lambda x: TERM_LABEL.get(x, x))
    st.dataframe(v.rename(columns={"variable": "Regressor"}).round(2), width="stretch", hide_index=True)
    st.caption("VIF shows how much a coefficient's variance is inflated by overlap with other regressors. High values "
               "widen standard errors; they do not bias the estimates. The robustness table on the Drivers page checks "
               "that the key coefficients stay stable.")

    st.subheader("Alternative models: out-of-sample evaluation (train up to 2014, test 2015 to 2020)")
    oos = bundle["out_of_sample"].copy()
    st.dataframe(oos.rename(columns={"model": "Model", "RMSE_naive": "RMSE (naive benchmark)"}).round(4),
                 width="stretch", hide_index=True)
    best = oos.sort_values("RMSE").iloc[0]["model"]
    st.caption(f"RMSE is in log points. Lowest RMSE: {best}. PCR (regression on principal components of the controls) and ridge "
               "are the alternatives that handle correlated regressors; the fixed-effects model is retained because it "
               "is as accurate and its coefficients keep their direct interpretation, which the scenario analyzer needs. "
               "This is a check of fit on unseen years, not a forecasting claim.")

    st.subheader("Residuals (recomputed in the app from the R coefficients)")
    mm = main.copy()
    X = np.column_stack([np.log(mm["gdp_pc"]) - CENTRE, mm[CONTROLS].values])
    mm["fitted_ln"] = mm["iso"].map(fe_eff).values + X @ beta
    mm["resid"] = mm["ln_co2_pc"] - mm["fitted_ln"]
    r1, r2 = st.columns(2)
    r1.plotly_chart(px.scatter(mm, x="fitted_ln", y="resid", color="country", title="Residuals vs fitted",
                               labels={"fitted_ln": "Fitted ln CO2", "resid": "Residual"}), width="stretch")
    r2.plotly_chart(px.histogram(mm, x="resid", nbins=40, title="Residual distribution"), width="stretch")
    dof = len(mm) - mm["iso"].nunique() - len(MODEL_X)
    st.write(f"Residual SD recomputed here: {np.sqrt((mm['resid'] ** 2).sum() / dof):.4f} (R reports {SIGMA:.4f}).")

# ============================================================================
# 7. SCENARIO ANALYZER
# ============================================================================
if page == PAGES[6]:
    st.header("Scenario analyzer")
    st.warning("This is an explanatory model. Results show model-implied associations from historical ASEAN data, "
               "not forecasts or causal policy effects.")
    iso = st.selectbox("Country", sorted(main["iso"].unique()), format_func=lambda i: COUNTRY_NAMES[i], key="an_c")
    cdat = main[main["iso"] == iso].sort_values("year")
    year = st.selectbox("Baseline year", cdat["year"].tolist()[::-1], key=f"an_y_{iso}")
    base = cdat[cdat["year"] == year].iloc[0]
    rng = {c: (float(cdat[c].min()), float(cdat[c].max())) for c in ["gdp_pc"] + CONTROLS}
    glob = {c: (float(main[c].min()), float(main[c].max())) for c in ["gdp_pc"] + CONTROLS}
    st.write("Baseline values (observed) on the left; scenario inputs on the right. Hard limits are the ranges "
             "seen in the whole sample; a warning appears if you move outside this country's own history.")
    LIM = {"gdp_pc": (max(glob["gdp_pc"][0], 100.0), glob["gdp_pc"][1] * 1.0),
           "renew_pct": (0.0, 100.0), "industry_pct": (0.0, 100.0), "urban_pct": (0.0, 100.0),
           "fdi_pct": (glob["fdi_pct"][0], glob["fdi_pct"][1])}
    scen = {}
    cols = st.columns(5)
    for col, key in zip(cols, ["gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct"]):
        lo, hi = LIM[key]
        b0 = float(np.clip(base[key], lo, hi))
        col.caption(f"Baseline: {base[key]:,.2f}")
        scen[key] = col.number_input(f"{LABELS[key]} ({UNIT[key]})", min_value=float(lo), max_value=float(hi), value=b0,
                                     step=(100.0 if key == "gdp_pc" else 1.0), key=f"sc_{key}_{iso}_{year}")
    x0 = design_row(base["gdp_pc"], base["renew_pct"], base["industry_pct"], base["urban_pct"], base["fdi_pct"])
    try:
        x1 = design_row(scen["gdp_pc"], scen["renew_pct"], scen["industry_pct"], scen["urban_pct"], scen["fdi_pct"])
        ok = np.all(np.isfinite(x1))
    except Exception as e:  # noqa
        ok = False
        st.error(f"Could not compute the scenario: {e}")
    if ok:
        for key in rng:
            if scen[key] < rng[key][0] - 1e-9 or scen[key] > rng[key][1] + 1e-9:
                st.warning(f"{LABELS[key]} ({UNIT[key]}) = {scen[key]:,.2f} is outside {COUNTRY_NAMES[iso]}'s observed range "
                           f"({rng[key][0]:,.2f} to {rng[key][1]:,.2f}). This is an extrapolation; interpret with caution.")
        ln0, ln1 = predict_ln(iso, base["gdp_pc"], base["renew_pct"], base["industry_pct"], base["urban_pct"], base["fdi_pct"]), \
            predict_ln(iso, scen["gdp_pc"], scen["renew_pct"], scen["industry_pct"], scen["urban_pct"], scen["fdi_pct"])
        co0, co1 = np.exp(ln0) * SMEAR, np.exp(ln1) * SMEAR
        pct, lo_ci, hi_ci, dln, se_d = pct_change_ci(x0, x1)
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Observed CO2 per capita", f"{base['co2_pc']:.2f} t")
        o2.metric("Model baseline", f"{co0:.2f} t")
        o3.metric("Scenario (model)", f"{co1:.2f} t", f"{co1 - co0:+.2f} t")
        o4.metric("Change from baseline", f"{pct:+.1f}%", f"95% CI {lo_ci:+.1f}% to {hi_ci:+.1f}%", delta_color="off")
        st.caption(f"Model levels = exp(alpha_i + x'beta) x smearing factor {SMEAR:.4f} (Duan retransformation). "
                   f"A typical single country-year deviates from the model by about +/-{(np.exp(1.96 * SIGMA) - 1) * 100:.0f}% (residual SD), "
                   "so compare scenarios (the percent change) rather than trusting the absolute level. "
                   "The confidence interval for the change uses the Driscoll-Kraay covariance matrix.")
        e_hat, e_se = income_elasticity()
        st.write(f"Income elasticity of CO2 (coefficient on ln GDP): {e_hat:.3f} (SE {e_se:.3f}). "
                 "If this is small relative to its SE, the model finds no clear income effect once country effects "
                 "and the other drivers are included.")

        st.subheader("Contribution of each input to the change (log points)")
        terms = [("GDP", float((x1 - x0)[0] * beta[0])),
                 ("Renewables", float((x1 - x0)[1] * beta[1])), ("Industry", float((x1 - x0)[2] * beta[2])),
                 ("Urban", float((x1 - x0)[3] * beta[3])), ("FDI", float((x1 - x0)[4] * beta[4]))]
        contrib = pd.DataFrame(terms, columns=["Input", "Change in ln CO2"])
        contrib["Approx. % effect"] = (np.exp(contrib["Change in ln CO2"]) - 1) * 100
        cA, cB = st.columns([1, 1])
        cA.dataframe(contrib.round(4), width="stretch", hide_index=True)
        wf = go.Figure(go.Waterfall(
            x=["Baseline (model)"] + contrib["Input"].tolist() + ["Scenario (model)"],
            measure=["absolute"] + ["relative"] * len(contrib) + ["total"],
            y=[ln0] + contrib["Change in ln CO2"].tolist() + [0],
            connector={"line": {"color": "#888"}},
            increasing={"marker": {"color": "#c8102e"}}, decreasing={"marker": {"color": "#2a7f62"}},
            totals={"marker": {"color": "#12264a"}}))
        wf.update_layout(yaxis_title="Model ln CO2 per capita", showlegend=False, margin=dict(t=30))
        cB.plotly_chart(wf, width="stretch")
        st.caption("Waterfall: the baseline model value of ln CO2, the change attributed to each input (coefficient x change in "
                   "the input), and the scenario value. Red bars raise and green bars lower CO2. Steps add exactly in log points.")

        st.subheader("Sensitivity from the baseline (one input at a time)")
        step_gdp = st.slider("GDP change (%)", 1, 50, 10)
        step_pp = st.slider("Change for percentage-point variables (pp)", 1, 20, 5)
        rows = []
        for key, nm in [("gdp_pc", "GDP"), ("renew_pct", "Renewables"), ("industry_pct", "Industry"),
                        ("urban_pct", "Urban"), ("fdi_pct", "FDI")]:
            for sgn in (-1, 1):
                vals = {k: float(base[k]) for k in ["gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct"]}
                vals[key] = vals[key] * (1 + sgn * step_gdp / 100) if key == "gdp_pc" else vals[key] + sgn * step_pp
                if key != "gdp_pc":
                    vals[key] = float(np.clip(vals[key], *LIM[key]))
                xs = design_row(vals["gdp_pc"], vals["renew_pct"], vals["industry_pct"], vals["urban_pct"], vals["fdi_pct"])
                p_, l_, h_, _, _ = pct_change_ci(x0, xs)
                rows.append({"Input": nm, "Shock": f"{sgn * step_gdp:+d}%" if key == "gdp_pc" else f"{sgn * step_pp:+d} pp",
                             "% change in CO2": p_, "CI low": l_, "CI high": h_})
        sens = pd.DataFrame(rows)
        st.dataframe(sens.round(2), width="stretch", hide_index=True)
        st.plotly_chart(px.bar(sens, x="% change in CO2", y="Input", color="Shock", orientation="h", barmode="group"),
                        width="stretch")

        with st.expander("Formulas and algorithm"):
            st.markdown(
                "**Model.**  ln(CO2_it) = a_i + b1 g + b2 Renew + b3 Industry + b4 Urban + b5 FDI,  "
                f"where g = ln(GDP per capita) - {CENTRE:.4f}.\n\n"
                "**Steps.** (1) Validate inputs against hard limits. (2) Build x = [g, Renew, Industry, Urban, FDI]. "
                "(3) ln CO2 = a_i + x'b. (4) CO2 = exp(ln CO2) x smearing factor. "
                "(5) Percent change = 100 x (exp(dx'b) - 1), dx = x_scenario - x_baseline. "
                "(6) 95% CI: dx'b +/- 1.96 sqrt(dx' V dx), V = Driscoll-Kraay covariance matrix.\n\n"
                "**Parameters used (read from R output):**")
            pp = pd.DataFrame({"Term": [TERM_LABEL[t] for t in MODEL_X], "Coefficient": beta})
            pp.loc[len(pp)] = [f"Country effect a_i ({COUNTRY_NAMES[iso]})", fe_eff[iso]]
            st.dataframe(pp.round(5), width="stretch", hide_index=True)

# ============================================================================
# 8. VERIFICATION
# ============================================================================
if page == PAGES[7]:
    st.header("Verification of the calculations")
    st.write("Test 1 recomputes R's fitted values with the app's analyzer function. Test 2 re-estimates the full model "
             "with a separate numpy implementation. Test 3 is a worked hand calculation.")
    tc = bundle["test_cases_R"].copy()
    tc["App fitted ln CO2"] = [predict_ln(r.iso, r.gdp_pc, r.renew_pct, r.industry_pct, r.urban_pct, r.fdi_pct)
                               for r in tc.itertuples()]
    tc["Abs. difference"] = (tc["App fitted ln CO2"] - tc["R_fitted_ln_co2"]).abs()
    tc["Pass (<1e-6)"] = tc["Abs. difference"] < 1e-6
    st.subheader("Test 1: analyzer vs R fitted values (latest year per country)")
    st.dataframe(tc[["iso", "year", "gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct", "R_fitted_ln_co2",
                     "App fitted ln CO2", "Abs. difference", "Pass (<1e-6)"]].round(8), width="stretch", hide_index=True)
    (st.success if tc["Pass (<1e-6)"].all() else st.error)(
        f"{int(tc['Pass (<1e-6)'].sum())} of {len(tc)} test cases pass. Maximum difference {tc['Abs. difference'].max():.2e}.")
    st.subheader("Test 2: independent re-estimation (numpy) vs R")
    full = within_fit(main)
    if full:
        t2, _, n2, k2 = full
        cmp = pd.DataFrame({"Term": [TERM_LABEL[t] for t in MODEL_X], "R (plm)": beta, "App (numpy)": t2["estimate"].values})
        cmp["Abs. difference"] = (cmp["R (plm)"] - cmp["App (numpy)"]).abs()
        st.dataframe(cmp.round(8), width="stretch", hide_index=True)
        st.success(f"n = {n2}, countries = {k2}. Maximum coefficient difference {cmp['Abs. difference'].max():.2e}.")
    st.subheader("Test 3: worked hand calculation")
    r0 = tc.iloc[min(5, len(tc) - 1)]
    g0 = np.log(r0.gdp_pc) - CENTRE
    parts = [fe_eff[r0.iso], beta[0] * g0, beta[1] * r0.renew_pct, beta[2] * r0.industry_pct,
             beta[3] * r0.urban_pct, beta[4] * r0.fdi_pct]
    names = [f"a_i ({COUNTRY_NAMES[r0.iso]})", f"b1 x g (g = ln {r0.gdp_pc:,.1f} - {CENTRE:.4f} = {g0:.4f})",
             f"b2 x Renew ({r0.renew_pct:.1f})", f"b3 x Industry ({r0.industry_pct:.2f})",
             f"b4 x Urban ({r0.urban_pct:.2f})", f"b5 x FDI ({r0.fdi_pct:.2f})"]
    hc = pd.DataFrame({"Component": names, "Value": parts})
    st.dataframe(hc.round(6), width="stretch", hide_index=True)
    st.write(f"Sum = {sum(parts):.6f} = fitted ln CO2.  exp(sum) = {np.exp(sum(parts)):.4f} t;  "
             f"x smearing {SMEAR:.4f} = {np.exp(sum(parts)) * SMEAR:.4f} t. "
             f"R reports fitted ln CO2 = {r0.R_fitted_ln_co2:.6f}.")
    st.caption("Also replicate the fixed-effects estimates in EViews on the same 295 observations as a third check.")

# ============================================================================
# 9. FINDINGS AND GUIDE
# ============================================================================
if page == PAGES[8]:
    st.header("Key findings, implications and limitations")
    sdt = bundle["standardised_effects"].set_index("term")
    rbk = bundle["robustness_table"]

    def stable(t):
        sub = rbk[rbk["term"] == t]
        same = ((sub["p_value"] < 0.05) & (np.sign(sub["estimate"]) == np.sign(coef.loc[t, "estimate"]))).sum()
        return int(same), len(sub)

    rn, ind, urb = (coef.loc[t, "estimate"] for t in ["renew_pct", "industry_pct", "urban_pct"])
    sr, si, su = stable("renew_pct"), stable("industry_pct"), stable("urban_pct")
    sg, sf = stable("ln_gdp_c"), stable("fdi_pct")
    rank = sdt.loc[["renew_pct", "industry_pct", "urban_pct"], "effect_pct"].abs().sort_values(ascending=False).index.tolist()
    nm = {"renew_pct": "renewable share", "industry_pct": "industry share", "urban_pct": "urbanisation"}
    st.markdown(f"""
**Findings (association, not causation)**
1. Country effects matter: the Chow and Breusch-Pagan LM tests reject pooled OLS, so fixed effects is used.
2. Renewable energy share has the largest and most consistent link with lower CO2: +10 pp is associated with about {(np.exp(10 * rn) - 1) * 100:.0f}% CO2 per capita. It is significant with the same sign in {sr[0]} of {sr[1]} specifications.
3. Industry share (+10 pp: {(np.exp(10 * ind) - 1) * 100:+.0f}%, significant in {si[0]} of {si[1]} specifications) and urbanisation (+10 pp: {(np.exp(10 * urb) - 1) * 100:+.0f}%, significant in {su[0]} of {su[1]}) are positively associated with CO2.
4. Ranked by the effect of a +1 SD change, the order is: {", ".join(nm[t] for t in rank)}.
5. GDP per capita is significant in {sg[0]} of {sg[1]} specifications and FDI in {sf[0]} of {sf[1]}, so there is no reliable income or FDI association once country effects and the other drivers are included.

**Economic implications.** Policies that raise the renewable share are the lever most consistently linked to lower CO2 per capita. Industrial structure and urban growth work in the opposite direction. Income growth alone is not shown to lower emissions in this data. For SDG 9, the results link clean-energy innovation, industrial structure and urban infrastructure to emissions outcomes.

**Limitations**
- Ten countries and 21 to 31 years; unbalanced for Cambodia and Myanmar. Few clusters make clustered errors unreliable, so Driscoll-Kraay is used, which also works best with long T.
- Serial correlation, cross-sectional dependence, non-normal residuals and a RESET rejection indicate misspecification; interpret significance cautiously.
- Data end in 2020 (COVID year included; a robustness check excludes it). CO2 values are model-based estimates.
- Industry share and urbanisation may be non-stationary; a cointegration check is still to be done.
- Renewable share and urbanisation overlap strongly (high VIF), which widens standard errors; the robustness checks show how stable each estimate is.
- Energy use and fossil share are excluded because they are near-identities with CO2.
- Fixed effects absorb time-invariant country traits; reverse causality and omitted variables remain possible.
- An earlier version of the model included a squared income term (Environmental Kuznets Curve). It was not robust across samples and was dropped to keep the question focused on drivers.
""")
    st.header("User guide")
    st.markdown("""
1. Use the sidebar menu to move between pages, and the sidebar filters for countries and years on the Overview, Data explorer, Trends and Relationships pages.
2. Overview: key figures (cards), a filled ASEAN map, a smart narrative, trend lines, a clustered bar comparison of two years and the model headline.
3. Data explorer: descriptive statistics, distributions, missing values and a data download.
4. Trends: levels, indexed values or growth rates, a one-year cross-country comparison and a map.
5. Relationships: scatter plots and a correlation heatmap.
6. Model results: coefficient table, key-influencers chart (+1 SD effects), robustness across samples and a live re-estimation on any subsample.
7. Diagnostics: statistical tests, VIF, out-of-sample evaluation and residual plots.
8. Scenario analyzer: choose a country and baseline year, change the five inputs, and read the percent change in CO2 with its confidence interval and a waterfall of each input's contribution. Out-of-range inputs trigger warnings.
9. Verification: test cases against R and an independent re-estimation.

**Reproducing the model.** Run 01_panel_analysis.R in R (same folder as the data); copy the created output folder contents into /model. The app reads only those files.
""")
    st.header("AI usage statement")
    st.write("This dashboard was developed with an AI assistant, as the assignment permits. The model was estimated in R and "
             "must be independently replicated in EViews. All model numbers shown come from the exported R files, and "
             "the authors remain responsible for checking and interpreting the results.")
