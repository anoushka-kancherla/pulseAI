import pandas as pd
import streamlit as st

from agent import (
    cluster, detect_mode, hypothesize, narrate,
    profile, profile_individual, narrate_individual, test,
)
from charts import biomarker_box, biomarker_gauge, cluster_scatter, equity_bars

st.set_page_config(page_title="pulseAI", page_icon="🩺", layout="wide")

st.title("🩺 pulseAI")
st.caption("Autonomous patient data insight agent — Patient-Centered Health Track")

# --- sidebar ---
st.sidebar.header("Settings")
mode_override = st.sidebar.radio(
    "Analysis mode",
    ["Auto-detect", "Individual", "Group"],
    help="Auto-detect picks Individual for <5 rows, Group otherwise.",
)

st.divider()

# --- input area ---
col_upload, col_demo_group, col_demo_individual = st.columns([3, 1, 1], vertical_alignment="bottom")

with col_upload:
    uploaded = st.file_uploader("Upload a health CSV", type="csv", label_visibility="collapsed")

with col_demo_group:
    demo_group_clicked = st.button("▶ Group demo", use_container_width=True, type="primary")

with col_demo_individual:
    demo_individual_clicked = st.button("▶ Individual demo", use_container_width=True)

# determine source dataframe
df_to_run = None
if demo_group_clicked:
    df_to_run = pd.read_csv("data/demo_hemoglobin.csv")
    st.session_state.pop("results", None)
elif demo_individual_clicked:
    df_to_run = pd.read_csv("data/demo_individual.csv")
    st.session_state.pop("results", None)
elif uploaded is not None:
    df_to_run = pd.read_csv(uploaded)
    st.session_state.pop("results", None)

# --- run pipeline ---
if df_to_run is not None and "results" not in st.session_state:
    with st.status("Running analysis...", expanded=True) as status:

        # mode detection
        if mode_override != "Auto-detect":
            mode = mode_override.lower()
            st.write(f"▶ Mode: **{mode}** (manual override)")
        else:
            st.write("▶ Detecting dataset type...")
            mode = detect_mode(df_to_run)
            st.write(f"▶ Agent classified dataset as: **{mode}**")

        if mode == "individual":
            st.write("▶ Profiling patient data...")
            individual_report = profile_individual(df_to_run)

            st.write("▶ Writing personalized brief...")
            brief = narrate_individual(individual_report)

            status.update(label="✓ Done", state="complete", expanded=False)

        else:
            st.write("▶ Profiling data...")
            report = profile(df_to_run)

            st.write("▶ Generating hypotheses...")
            hyps = hypothesize(report)

            st.write("▶ Running statistical tests...")
            findings = test(df_to_run, hyps)

            st.write("▶ Clustering patients...")
            clusters = cluster(df_to_run)

            st.write("▶ Writing brief...")
            brief = narrate(report, findings, clusters)

            status.update(label="✓ Done", state="complete", expanded=False)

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

    st.divider()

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
