import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from agent import REFERENCE_RANGES

CLUSTER_COLORS = {
    "low risk":      "#2ecc71",
    "moderate risk": "#f39c12",
    "high risk":     "#e74c3c",
}


def biomarker_box(
    df: pd.DataFrame,
    biomarker_stats: dict,
    detected_biomarkers: list[str],
) -> list[go.Figure]:
    figs = []
    sex_col = next((c for c in df.columns if c in {"sex", "gender"}), None)

    for col in detected_biomarkers:
        if col not in df.columns:
            continue

        ref = REFERENCE_RANGES[col]
        unit = list(ref.values())[0][2] if isinstance(ref, dict) else ref[2]
        pct = biomarker_stats.get(col, {}).get("pct_abnormal", "?")

        color_arg = {"color": sex_col} if sex_col else {}
        fig = px.box(
            df.dropna(subset=[col]),
            y=col,
            title=f"{col.replace('_', ' ').title()} ({unit}) — {pct}% abnormal",
            **color_arg,
        )
        fig.update_layout(showlegend=bool(sex_col), height=350, margin=dict(t=50, b=20))

        # reference range lines — average M/F bounds for sex-stratified biomarkers
        if isinstance(ref, dict):
            lows  = [v[0] for v in ref.values() if v[0] is not None]
            highs = [v[1] for v in ref.values() if v[1] is not None]
            low  = sum(lows)  / len(lows)  if lows  else None
            high = sum(highs) / len(highs) if highs else None
        else:
            low, high = ref[0], ref[1]

        if low is not None:
            fig.add_hline(y=low,  line_dash="dash", line_color="#2ecc71",
                          annotation_text="low ref", annotation_position="right")
        if high is not None:
            fig.add_hline(y=high, line_dash="dash", line_color="#e74c3c",
                          annotation_text="high ref", annotation_position="right")

        figs.append(fig)

    return figs


def cluster_scatter(df: pd.DataFrame, cluster_report: dict) -> go.Figure:
    feature_cols = cluster_report.get("features_used", [])
    labels       = cluster_report.get("labels", [])

    if not feature_cols or not labels:
        return go.Figure()

    clean = df[feature_cols].dropna().reset_index(drop=True)
    if len(clean) != len(labels):
        return go.Figure()

    X = StandardScaler().fit_transform(clean)
    pcs = PCA(n_components=2).fit_transform(X)

    plot_df = pd.DataFrame({
        "PC1":        pcs[:, 0],
        "PC2":        pcs[:, 1],
        "Risk Group": labels,
    })

    fig = px.scatter(
        plot_df,
        x="PC1", y="PC2",
        color="Risk Group",
        color_discrete_map=CLUSTER_COLORS,
        title="Patient clusters (PCA projection)",
        hover_data=clean.reset_index(drop=True).to_dict("list"),
    )
    fig.update_layout(height=450, margin=dict(t=50, b=20))
    fig.update_traces(marker=dict(size=7, opacity=0.8))
    return fig


def biomarker_gauge(patient_data: dict) -> go.Figure:
    pid = patient_data.get("patient_id", "Patient")
    biomarkers = patient_data.get("biomarkers", {})

    if not biomarkers:
        return go.Figure()

    names, values, low_refs, high_refs, statuses, units = [], [], [], [], [], []
    for col, d in biomarkers.items():
        names.append(col.replace("_", " ").title())
        values.append(d["value"])
        low_refs.append(d["low_ref"])
        high_refs.append(d["high_ref"])
        statuses.append(d["status"])
        units.append(d["unit"])

    status_color = {"normal": "#2ecc71", "low": "#3498db", "high": "#e74c3c"}
    n_abnormal = sum(1 for s in statuses if s != "normal")

    fig = go.Figure()

    # reference range background bars — normalised to each biomarker's scale
    for i, (name, low, high) in enumerate(zip(names, low_refs, high_refs)):
        if low is not None and high is not None:
            fig.add_trace(go.Bar(
                x=[high - low], base=[low],
                y=[name], orientation="h",
                marker_color="rgba(46,204,113,0.15)",
                marker_line_width=0,
                showlegend=False,
                hoverinfo="skip",
            ))

    # patient value markers
    marker_colors = [status_color[s] for s in statuses]
    fig.add_trace(go.Scatter(
        x=values, y=names,
        mode="markers",
        marker=dict(size=14, color=marker_colors, symbol="diamond",
                    line=dict(width=1, color="white")),
        text=[f"{v} {u} ({s})" for v, u, s in zip(values, units, statuses)],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))

    fig.update_layout(
        title=f"{pid} — {n_abnormal} value{'s' if n_abnormal != 1 else ''} outside normal range",
        barmode="overlay",
        xaxis_title="Value",
        height=max(300, 50 * len(names)),
        margin=dict(t=50, b=20, l=160),
    )
    return fig


def equity_bars(equity_details: list[dict]) -> list[go.Figure]:
    top = sorted(equity_details, key=lambda e: e["gap_pct"], reverse=True)[:3]
    figs = []

    for e in top:
        rates = e["group_rates"]
        plot_df = pd.DataFrame({
            "Group":    list(rates.keys()),
            "Rate (%)": list(rates.values()),
        }).sort_values("Rate (%)", ascending=True)

        fig = px.bar(
            plot_df,
            x="Rate (%)", y="Group",
            orientation="h",
            color="Rate (%)",
            color_continuous_scale="RdYlGn_r",
            range_color=[0, 100],
            title=f"{e['biomarker'].replace('_', ' ').title()} abnormal rate by {e['demographic'].replace('_', ' ')} — {e['gap_pct']}% gap",
        )
        fig.update_layout(
            height=300,
            margin=dict(t=50, b=20),
            coloraxis_showscale=False,
            xaxis=dict(range=[0, 100], title="% with abnormal reading"),
        )
        figs.append(fig)

    return figs
