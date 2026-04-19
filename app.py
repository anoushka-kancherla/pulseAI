import pandas as pd
import streamlit as st
from PIL import Image

from agent import (
    cluster, detect_mode, hypothesize, narrate,
    profile, profile_individual, narrate_individual, test,
)
from charts import biomarker_box, biomarker_gauge, cluster_scatter, equity_bars
from components import draw_pipeline_timeline

_favicon = Image.open("assets/pulseailogo.png") if __import__("os").path.exists("assets/pulseailogo.png") else "🩺"
st.set_page_config(page_title="pulseAI", page_icon=_favicon, layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700;800&family=Merriweather:wght@300;400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Merriweather', serif;
}

/* hero title */
h1 { font-family: 'Montserrat', sans-serif !important; font-weight: 800 !important; letter-spacing: -0.5px; color: #1C1C1E !important; }
h2 { font-family: 'Montserrat', sans-serif !important; font-weight: 700 !important; color: #1C1C1E !important; }
h3 { font-family: 'Montserrat', sans-serif !important; font-weight: 600 !important; color: #2B9348 !important; }

/* metric cards */
[data-testid="metric-container"] {
    background: #F2F7F4;
    border: 1px solid #D6EADd;
    border-radius: 12px;
    padding: 18px 22px;
    box-shadow: 0 1px 4px rgba(43,147,72,0.07);
}
[data-testid="metric-container"] label {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #5A7A62 !important;
}
[data-testid="metric-container"] [data-testid="metric-value"] {
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    color: #2B9348 !important;
}

/* buttons — Merriweather */
.stButton > button {
    font-family: 'Merriweather', serif !important;
}

/* file uploader text — Merriweather */
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    font-family: 'Merriweather', serif !important;
}

/* subtitle / caption — Merriweather */
[data-testid="stCaptionContainer"], [data-testid="caption"] {
    font-family: 'Merriweather', serif !important;
}

/* sidebar radio label and options — Merriweather */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] p {
    font-family: 'Merriweather', serif !important;
}

/* primary button */
.stButton > button[kind="primary"] {
    background-color: #2B9348 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Merriweather', serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    padding: 0.5rem 1.2rem !important;
    box-shadow: 0 2px 8px rgba(43,147,72,0.25) !important;
    transition: background 0.2s;
}
.stButton > button[kind="primary"]:hover {
    background-color: #237A3C !important;
}

/* secondary button */
.stButton > button:not([kind="primary"]) {
    border: 1.5px solid #2B9348 !important;
    color: #2B9348 !important;
    border-radius: 8px !important;
    font-family: 'Merriweather', serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    background: #fff !important;
}
.stButton > button:not([kind="primary"]):hover {
    background: #F2F7F4 !important;
}

/* status / info banners */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    font-size: 0.9rem !important;
    font-family: 'Merriweather', serif !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] div {
    font-family: 'Merriweather', serif !important;
}

/* pipeline status widget */
[data-testid="stStatusWidget"] p,
[data-testid="stStatusWidget"] div,
[data-testid="stStatusWidget"] span,
.stStatus p, .stStatus div, .stStatus span {
    font-family: 'Merriweather', serif !important;
}

/* patient brief / markdown body */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] blockquote {
    font-family: 'Merriweather', serif !important;
}

/* dataframe */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* divider */
hr { border-color: #D6EAdd !important; }

/* caption */
[data-testid="caption"] { color: #5A7A62 !important; font-size: 0.82rem !important; }

/* collapse zero-height component iframes (print trigger) */
iframe[height="0"] { display: none !important; }
div:has(> iframe[height="0"]) {
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}

/* file uploader — match height of two stacked buttons */
[data-testid="stFileUploader"] {
    border: 2px dashed #2B9348 !important;
    border-radius: 10px !important;
    background: #F2F7F4 !important;
}
[data-testid="stFileUploaderDropzone"] {
    min-height: 95px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}

@media print {
    [data-testid="stSidebar"],
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stAlert"],
    [data-testid="stFileUploader"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"],
    .stButton,
    iframe,
    .modebar-container { display: none !important; }

    /* Collapse the containers of hidden elements so no whitespace remains */
    [data-testid="stHorizontalBlock"]:has([data-testid="stFileUploader"]),
    [data-testid="stHorizontalBlock"]:has(.stButton),
    .element-container:has([data-testid="stAlert"]),
    .element-container:has([data-testid="stBaseButton-primary"]),
    .element-container:has([data-testid="stBaseButton-secondary"]),
    .element-container:has(iframe) {
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    html, body,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    [data-testid="block-container"] {
        background: white !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 100% !important;
        padding: 20px !important;
    }
}
</style>
""", unsafe_allow_html=True)

import os
col_logo, col_title = st.columns([1.5, 10], vertical_alignment="center")
with col_logo:
    if os.path.exists("assets/pulseailogo.png"):
        with open("assets/pulseailogo.png", "rb") as f:
            st.image(f.read(), use_container_width=True)
    else:
        st.markdown("<div style='width:80px;height:80px;border-radius:12px;background:#F2F7F4;border:2px dashed #2B9348;display:flex;align-items:center;justify-content:center;font-size:2rem;'>🩺</div>", unsafe_allow_html=True)
with col_title:
    st.title("pulseAI")
    st.caption("Personalized patient health insights, powered by AI analysis.")

# --- sidebar ---
st.sidebar.header("Settings")
mode_override = st.sidebar.radio(
    "Analysis mode",
    ["Auto-detect", "Individual", "Group"],
    index=0,
    help="Auto-detect uses an AI agent to classify the dataset as individual or group based on its structure and content.",
)

st.divider()

# --- input area ---
col_upload, col_demos = st.columns([3, 1], vertical_alignment="bottom")

with col_upload:
    uploaded = st.file_uploader("Upload a health CSV", type="csv", label_visibility="collapsed")

with col_demos:
    demo_individual_clicked  = st.button("Individual demo",  use_container_width=True, type="primary")
    demo_group_clicked       = st.button("Group demo",       use_container_width=True)

# determine source dataframe
df_to_run = None
if demo_individual_clicked:
    df_to_run = pd.read_csv("data/demo_individual.csv")
    st.session_state.pop("results", None)
elif demo_group_clicked:
    df_to_run = pd.read_csv("data/demo_hemoglobin.csv")
    st.session_state.pop("results", None)
elif uploaded is not None:
    df_to_run = pd.read_csv(uploaded)
    st.session_state.pop("results", None)

# --- run pipeline ---
if df_to_run is not None and "results" not in st.session_state:
    tl = st.empty()

    # mode detection
    if mode_override != "Auto-detect":
        mode = mode_override.lower()
    else:
        draw_pipeline_timeline(tl, ["Detecting mode", "…"], 0, ["🔍", "⋯"])
        mode = detect_mode(df_to_run)

    mode_label = "Individual mode detected" if mode == "individual" else "Group mode detected"

    if mode == "individual":
        steps = [mode_label, "Profile patient", "Write brief"]
        icons  = ["🔍", "📋", "✍️"]
        draw_pipeline_timeline(tl, steps, 1, icons)

        individual_report = profile_individual(df_to_run)
        draw_pipeline_timeline(tl, steps, 2, icons)

        brief = narrate_individual(individual_report)
        draw_pipeline_timeline(tl, steps, 3, icons)

    else:
        steps = [mode_label, "Profile data", "Hypothesize", "Run tests", "Cluster", "Write brief"]
        icons  = ["🔍", "📊", "💡", "🧪", "👥", "✍️"]
        draw_pipeline_timeline(tl, steps, 1, icons)

        report = profile(df_to_run)
        draw_pipeline_timeline(tl, steps, 2, icons)

        hyps = hypothesize(report)
        draw_pipeline_timeline(tl, steps, 3, icons)

        findings = test(df_to_run, hyps)
        draw_pipeline_timeline(tl, steps, 4, icons)

        clusters = cluster(df_to_run)
        draw_pipeline_timeline(tl, steps, 5, icons)

        brief = narrate(report, findings, clusters)
        draw_pipeline_timeline(tl, steps, 6, icons)

    if mode == "individual":
        st.session_state["results"] = {
            "mode": "individual",
            "individual_report": individual_report,
            "brief": brief,
            "df": df_to_run,
        }
    else:
        st.session_state["results"] = {
            "mode": "group",
            "report": report,
            "findings": findings,
            "clusters": clusters,
            "brief": brief,
            "df": df_to_run,
        }

# --- render results ---
if "results" in st.session_state:
    r    = st.session_state["results"]
    mode = r["mode"]
    df   = r["df"]
    brief = r["brief"]

    n = len(df)
    if mode == "individual":
        st.info(f"Individual patient mode — {n} patient{'s' if n != 1 else ''} detected")
    else:
        st.success(f"Group analysis mode — {n} patients")

    # ── INDIVIDUAL MODE ──────────────────────────────────────────────────────
    if mode == "individual":
        individual_report = r["individual_report"]

        for patient in individual_report:
            pid = patient["patient_id"]
            biomarkers = patient["biomarkers"]

            st.subheader(pid)

            # status table
            rows = []
            for col, d in biomarkers.items():
                ref_str = (
                    f"{d['low_ref']}–{d['high_ref']}" if d["low_ref"] is not None
                    else f"<{d['high_ref']}"
                )
                rows.append({
                    "Biomarker":      col.replace("_", " ").title(),
                    "Value":          f"{d['value']} {d['unit']}",
                    "Normal range":   ref_str,
                    "Status":         d["status"].upper(),
                })

            status_df = pd.DataFrame(rows)

            def _color_status(val):
                colors = {"NORMAL": "color: #2ecc71", "LOW": "color: #3498db", "HIGH": "color: #e74c3c"}
                return colors.get(val, "")

            st.dataframe(
                status_df.style.map(_color_status, subset=["Status"]),
                use_container_width=True,
                hide_index=True,
            )

            # gauge chart
            st.plotly_chart(biomarker_gauge(patient), use_container_width=True)

        st.divider()
        st.subheader("Patient brief")
        st.markdown(brief)

    # ── GROUP MODE ───────────────────────────────────────────────────────────
    else:
        report   = r["report"]
        findings = r["findings"]
        clusters = r["clusters"]

        # cluster metric cards
        st.subheader("Patient risk groups")
        sizes = clusters.get("cluster_sizes", {})
        c1, c2, c3 = st.columns(3)
        c1.metric("Low risk",      f"{sizes.get('low risk', 0)} patients")
        c2.metric("Moderate risk", f"{sizes.get('moderate risk', 0)} patients")
        c3.metric("High risk",     f"{sizes.get('high risk', 0)} patients")
        st.caption(
            f"K-Means clustering on {len(clusters.get('features_used', []))} biomarkers "
            f"· silhouette score {clusters.get('silhouette_score', '—')}"
        )

        st.plotly_chart(cluster_scatter(df, clusters), use_container_width=True)

        st.divider()

        # biomarker stats table + box plots
        st.subheader("Biomarker summary")
        stats = report.get("biomarker_stats", {})
        if stats:
            rows = [
                {
                    "Biomarker":  col,
                    "Mean":       v["mean"],
                    "Std Dev":    v["std"],
                    "% Abnormal": v["pct_abnormal"],
                    "Unit":       v["unit"],
                }
                for col, v in stats.items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        figs = biomarker_box(df, stats, report.get("detected_biomarkers", []))
        cols = st.columns(2)
        for i, fig in enumerate(figs):
            cols[i % 2].plotly_chart(fig, use_container_width=True)

        st.divider()

        # significant findings
        st.subheader("Significant findings")
        sig = {i: f for i, f in findings.items() if f.get("significant") and "error" not in f}
        if sig:
            for f in sig.values():
                st.markdown(
                    f"**{f['hypothesis']}** — p={f['p_value']:.4f}, {f['effect_label']} effect  \n"
                    f"> {f['clinical_rationale']}"
                )
        else:
            st.info("No statistically significant findings in this dataset.")

        # equity callout
        if report.get("equity_flag"):
            st.divider()
            st.subheader("Health equity callout")
            bullets = "\n".join(
                f"- **{e['biomarker']}** by *{e['demographic']}* — "
                f"{e['gap_pct']}% gap  \n"
                + "  " + ", ".join(f"{g}: {v}%" for g, v in e["group_rates"].items())
                for e in report.get("equity_details", [])
            )
            st.warning("Demographic disparities detected in this dataset:\n\n" + bullets)
            for fig in equity_bars(report.get("equity_details", [])):
                st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # narration brief
        st.subheader("Patient brief")
        st.markdown(brief)
