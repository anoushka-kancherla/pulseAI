import json
import re

import numpy as np
import pandas as pd
from scipy import stats

# (low, high, unit) — use None for no lower bound, np.inf for no upper bound
# Sex-stratified where clinically relevant: {"M": (...), "F": (...)}
REFERENCE_RANGES = {
    "hemoglobin": {
        "M": (13.5, 17.5, "g/dL"),
        "F": (12.0, 15.5, "g/dL"),
    },
    "glucose":      (70,   100,  "mg/dL"),
    "bmi":          (18.5, 24.9, "kg/m²"),
    "systolic_bp":  (90,   120,  "mmHg"),
    "diastolic_bp": (60,   80,   "mmHg"),
    "cholesterol":  (None, 200,  "mg/dL"),
    "hba1c":        (None, 5.7,  "%"),
    "creatinine": {
        "M": (0.7, 1.3, "mg/dL"),
        "F": (0.5, 1.1, "mg/dL"),
    },
    "wbc":       (4.5,  11.0, "×10³/μL"),
    "platelets": (150,  400,  "×10³/μL"),
    "sodium":    (136,  145,  "mEq/L"),
    "potassium": (3.5,  5.0,  "mEq/L"),
    "alt":       (7,    56,   "U/L"),
    "ast":       (10,   40,   "U/L"),
    "tsh":                  (0.4,  4.0,   "mIU/L"),
    # Apple Watch metrics
    "resting_heart_rate":   (60,   100,   "bpm"),
    "heart_rate_variability": (20, 200,   "ms"),
    "spo2":                 (95,   100,   "%"),
    "respiratory_rate":     (12,   20,    "breaths/min"),
    "vo2_max":              (18,   None,  "mL/kg/min"),
}

DEMOGRAPHIC_COLS = {"age", "sex", "race_ethnicity", "ethnicity", "race", "gender"}
EQUITY_GAP_THRESHOLD = 0.05  # 5 percentage points


def _is_abnormal(value: float, ref, sex: str | None) -> bool:
    if isinstance(ref, dict):
        ref = ref.get(sex) if sex else list(ref.values())[0]
    low, high, _ = ref
    if low is not None and value < low:
        return True
    if high is not None and value > high:
        return True
    return False


def profile(df: pd.DataFrame) -> dict:
    result = {}

    result["shape"] = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
    result["missing_pct"] = {
        col: round(df[col].isna().mean() * 100, 1) for col in df.columns
    }

    detected_biomarkers = [c for c in df.columns if c in REFERENCE_RANGES]
    detected_demographics = [c for c in df.columns if c in DEMOGRAPHIC_COLS]
    result["detected_biomarkers"] = detected_biomarkers
    result["detected_demographics"] = detected_demographics

    sex_col = next((c for c in df.columns if c in {"sex", "gender"}), None)

    biomarker_stats = {}
    for col in detected_biomarkers:
        ref = REFERENCE_RANGES[col]
        series = df[col].dropna()

        if sex_col and isinstance(ref, dict):
            flags = df.apply(
                lambda row: _is_abnormal(row[col], ref, str(row[sex_col]))
                if pd.notna(row[col]) else False,
                axis=1,
            )
        else:
            flags = series.apply(lambda v: _is_abnormal(v, ref, None))

        unit = list(ref.values())[0][2] if isinstance(ref, dict) else ref[2]
        biomarker_stats[col] = {
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2),
            "pct_abnormal": round(float(flags.mean()) * 100, 1),
            "unit": unit,
        }

    result["biomarker_stats"] = biomarker_stats

    equity_flags = []
    for col in detected_biomarkers:
        ref = REFERENCE_RANGES[col]
        for demo_col in detected_demographics:
            if demo_col in {"age"}:
                continue
            groups = df[demo_col].dropna().unique()
            if len(groups) < 2:
                continue

            if sex_col and isinstance(ref, dict):
                df["_flag"] = df.apply(
                    lambda row: _is_abnormal(row[col], ref, str(row[sex_col]))
                    if pd.notna(row[col]) else np.nan,
                    axis=1,
                )
            else:
                df["_flag"] = df[col].apply(
                    lambda v: _is_abnormal(v, ref, None) if pd.notna(v) else np.nan
                )

            group_rates = df.groupby(demo_col)["_flag"].mean().dropna()
            if group_rates.empty:
                continue
            gap = float(group_rates.max() - group_rates.min())
            if gap > EQUITY_GAP_THRESHOLD:
                equity_flags.append({
                    "biomarker": col,
                    "demographic": demo_col,
                    "gap_pct": round(gap * 100, 1),
                    "group_rates": {
                        k: round(float(v) * 100, 1)
                        for k, v in group_rates.items()
                    },
                })

    df.drop(columns=["_flag"], errors="ignore", inplace=True)

    result["equity_flag"] = len(equity_flags) > 0
    result["equity_details"] = equity_flags

    return result


def hypothesize(profile_report: dict) -> list[dict]:
    from llm import call_llm

    biomarkers = profile_report.get("detected_biomarkers", [])
    demographics = profile_report.get("detected_demographics", [])
    stats_summary = profile_report.get("biomarker_stats", {})

    prompt = f"""
You are a clinical data scientist. Given this dataset profile, generate 3-5 specific, testable hypotheses.

Detected biomarker columns: {biomarkers}
Detected demographic columns: {demographics}
Biomarker summary (mean, std, pct_abnormal): {json.dumps(stats_summary, indent=2)}

Return a JSON array ONLY — no explanation, no markdown, no code fences. Each item must follow this exact schema:
{{
  "hypothesis": "plain-English statement of the hypothesis",
  "test_type": "ttest" | "anova" | "correlation" | "chi2",
  "col_a": "<exact column name from the lists above>",
  "col_b": "<exact column name from the lists above>",
  "clinical_rationale": "one sentence explaining clinical relevance"
}}

Rules:
- ttest: col_a is numeric biomarker, col_b is a 2-group categorical (e.g. sex)
- anova: col_a is numeric biomarker, col_b is a 3+-group categorical (e.g. race_ethnicity)
- correlation: col_a and col_b are both numeric
- chi2: both columns are categorical, or one is a binary flag
- Only use column names from the lists above — no invented names
- No duplicate (col_a, col_b) pairs
"""

    raw = call_llm(prompt)
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return []
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return []


# --- effect size helpers ---

def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    pooled_std = np.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2)
    return float(abs(a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0


def _eta_squared(groups: list[np.ndarray]) -> float:
    grand_mean = np.concatenate(groups).mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = sum(((v - grand_mean) ** 2) for g in groups for v in g)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def _cramers_v(contingency: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(contingency)[0]
    n = contingency.sum()
    min_dim = min(contingency.shape) - 1
    return float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else 0.0


def _effect_label(value: float, kind: str) -> str:
    thresholds = {
        "d":  [(0.2, "small"), (0.5, "medium"), (float("inf"), "large")],
        "eta2": [(0.01, "small"), (0.06, "medium"), (float("inf"), "large")],
        "r":  [(0.1, "small"), (0.3, "medium"), (float("inf"), "large")],
        "v":  [(0.1, "small"), (0.3, "medium"), (float("inf"), "large")],
    }
    for threshold, label in thresholds.get(kind, []):
        if value < threshold:
            return label
    return "large"


def test(df: pd.DataFrame, hypotheses: list[dict]) -> dict:
    findings = {}

    for i, h in enumerate(hypotheses):
        col_a = h.get("col_a", "")
        col_b = h.get("col_b", "")
        test_type = h.get("test_type", "")
        base = {
            "hypothesis": h.get("hypothesis", ""),
            "test_type": test_type,
            "clinical_rationale": h.get("clinical_rationale", ""),
        }

        try:
            if col_a not in df.columns or col_b not in df.columns:
                findings[i] = {**base, "error": f"column not found: {col_a!r} or {col_b!r}"}
                continue

            if test_type == "ttest":
                groups = df.groupby(col_b)[col_a].apply(lambda s: s.dropna().values)
                if len(groups) != 2:
                    findings[i] = {**base, "error": f"{col_b} has {len(groups)} groups, expected 2"}
                    continue
                a, b = groups.iloc[0], groups.iloc[1]
                stat, p = stats.ttest_ind(a, b, equal_var=False)
                es = _cohens_d(a, b)
                findings[i] = {**base, "statistic": round(float(stat), 4), "p_value": round(float(p), 6),
                                "significant": bool(p < 0.05), "effect_size": round(es, 4),
                                "effect_label": _effect_label(es, "d")}

            elif test_type == "anova":
                groups = [g.dropna().values for _, g in df.groupby(col_b)[col_a] if len(g.dropna()) >= 2]
                if len(groups) < 2:
                    findings[i] = {**base, "error": "not enough groups for ANOVA"}
                    continue
                stat, p = stats.f_oneway(*groups)
                es = _eta_squared(groups)
                findings[i] = {**base, "statistic": round(float(stat), 4), "p_value": round(float(p), 6),
                                "significant": bool(p < 0.05), "effect_size": round(es, 4),
                                "effect_label": _effect_label(es, "eta2")}

            elif test_type == "correlation":
                paired = df[[col_a, col_b]].dropna()
                if len(paired) < 3:
                    findings[i] = {**base, "error": "too few rows for correlation"}
                    continue
                stat, p = stats.pearsonr(paired[col_a], paired[col_b])
                es = abs(float(stat))
                findings[i] = {**base, "statistic": round(float(stat), 4), "p_value": round(float(p), 6),
                                "significant": bool(p < 0.05), "effect_size": round(es, 4),
                                "effect_label": _effect_label(es, "r")}

            elif test_type == "chi2":
                contingency = pd.crosstab(df[col_a], df[col_b]).values
                if contingency.size == 0:
                    findings[i] = {**base, "error": "empty contingency table"}
                    continue
                stat, p, _, _ = stats.chi2_contingency(contingency)
                es = _cramers_v(contingency)
                findings[i] = {**base, "statistic": round(float(stat), 4), "p_value": round(float(p), 6),
                                "significant": bool(p < 0.05), "effect_size": round(es, 4),
                                "effect_label": _effect_label(es, "v")}

            else:
                findings[i] = {**base, "error": f"unknown test_type: {test_type!r}"}

        except Exception as exc:
            findings[i] = {**base, "error": str(exc)}

    return findings


def cluster(df: pd.DataFrame) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score

    feature_cols = [c for c in df.select_dtypes("number").columns if c in REFERENCE_RANGES]
    clean = df[feature_cols].dropna()

    if len(clean) < 3 or len(feature_cols) < 1:
        return {"error": "not enough data to cluster"}

    scaler = StandardScaler()
    X = scaler.fit_transform(clean)

    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    raw_labels = km.fit_predict(X)

    sil = float(silhouette_score(X, raw_labels)) if len(set(raw_labels)) > 1 else 0.0

    # rank clusters by mean pct_abnormal so labels are clinically meaningful
    cluster_pct_abnormal = {}
    for cid in range(3):
        mask = raw_labels == cid
        rows = clean.iloc[mask]
        rates = []
        for col in feature_cols:
            ref = REFERENCE_RANGES[col]
            low  = list(ref.values())[0][0] if isinstance(ref, dict) else ref[0]
            high = list(ref.values())[0][1] if isinstance(ref, dict) else ref[1]
            col_vals = rows[col]
            abnormal = ((low  is not None) & (col_vals < low)) | \
                       ((high is not None) & (col_vals > high))
            rates.append(abnormal.mean())
        cluster_pct_abnormal[cid] = float(np.mean(rates))

    rank_order = sorted(cluster_pct_abnormal, key=cluster_pct_abnormal.get)
    risk_labels = {rank_order[0]: "low risk", rank_order[1]: "moderate risk", rank_order[2]: "high risk"}

    named_labels = [risk_labels[l] for l in raw_labels]
    cluster_sizes = {label: named_labels.count(label) for label in ["low risk", "moderate risk", "high risk"]}

    cluster_profiles = {}
    for cid, risk in risk_labels.items():
        mask = raw_labels == cid
        cluster_profiles[risk] = {
            col: round(float(clean.iloc[mask][col].mean()), 2)
            for col in feature_cols
        }

    return {
        "n_clusters": 3,
        "silhouette_score": round(sil, 3),
        "features_used": feature_cols,
        "cluster_sizes": cluster_sizes,
        "cluster_profiles": cluster_profiles,
        "labels": named_labels,
    }


def detect_mode(df: pd.DataFrame) -> str:
    from llm import call_llm

    id_col = next((c for c in df.columns if c in {"patient_id", "id", "subject_id"}), None)
    sample = df.head(5).to_dict(orient="records")

    prompt = f"""
You are a clinical data analyst. Decide whether the following health dataset represents a single individual patient or a group of patients.

Dataset info:
- Rows: {len(df)}
- Columns: {list(df.columns)}
- Sample rows: {json.dumps(sample, default=str, indent=2)}
- Unique patient IDs: {df[id_col].nunique() if id_col else "unknown"}

Rules:
- Reply with exactly one word: "individual" or "group"
- "individual" means the dataset contains data for one person (possibly across multiple rows if longitudinal)
- "group" means the dataset contains data for multiple distinct patients
- A single row with one patient ID is always "individual"
- Multiple rows with different patient IDs is always "group"
- Multiple rows with the same patient ID (repeated measures / longitudinal) is "individual"
- When uncertain, prefer "group"

Reply with one word only.
"""

    raw = call_llm(prompt).strip().lower()
    return "individual" if "individual" in raw else "group"


def profile_individual(df: pd.DataFrame) -> list[dict]:
    detected_biomarkers = [c for c in df.columns if c in REFERENCE_RANGES]
    sex_col = next((c for c in df.columns if c in {"sex", "gender"}), None)
    id_col  = next((c for c in df.columns if c in {"patient_id", "id", "subject_id"}), None)

    patients = []
    for i, row in df.iterrows():
        pid = str(row[id_col]) if id_col and pd.notna(row.get(id_col)) else f"Patient {i + 1}"
        sex = str(row[sex_col]) if sex_col and pd.notna(row.get(sex_col)) else None

        biomarkers = {}
        for col in detected_biomarkers:
            val = row.get(col)
            if pd.isna(val):
                continue

            ref = REFERENCE_RANGES[col]
            if isinstance(ref, dict):
                bounds = ref.get(sex) if sex and sex in ref else list(ref.values())[0]
            else:
                bounds = ref
            low, high, unit = bounds

            if low is not None and val < low:
                status = "low"
            elif high is not None and val > high:
                status = "high"
            else:
                status = "normal"

            biomarkers[col] = {
                "value":   round(float(val), 2),
                "low_ref": low,
                "high_ref": high,
                "unit":    unit,
                "status":  status,
            }

        patients.append({"patient_id": pid, "biomarkers": biomarkers})

    return patients


def narrate_individual(individual_report: list[dict]) -> str:
    from llm import call_llm

    n = len(individual_report)
    framing = "this patient's" if n == 1 else "each patient's"

    # summarise abnormal values per patient for the prompt
    summaries = []
    for p in individual_report:
        abnormal = {
            col: d for col, d in p["biomarkers"].items() if d["status"] != "normal"
        }
        summaries.append({
            "patient_id": p["patient_id"],
            "abnormal_values": {
                col: f"{d['value']} {d['unit']} (normal: "
                     + (f"{d['low_ref']}–" if d['low_ref'] is not None else "<")
                     + f"{d['high_ref']}, status: {d['status']})"
                for col, d in abnormal.items()
            },
            "normal_count": sum(1 for d in p["biomarkers"].values() if d["status"] == "normal"),
            "abnormal_count": len(abnormal),
        })

    prompt = f"""
You are a clinical data interpreter, not a doctor. Based on {framing} lab results, write a personalized health summary in plain English.

Patient data:
{json.dumps(summaries, indent=2)}

Write these Markdown sections:
## Your results
## Values outside normal range
## What to discuss with your doctor

Rules:
- Address the patient directly ("your hemoglobin is low" not "the patient's hemoglobin")
- For each abnormal value, explain what the biomarker measures in one plain-English sentence
- Do NOT use p-values, statistics, or column names as variable names
- If multiple patients, add a "### Patient [ID]" subheading before each patient's sections
- Be concise — 2–4 bullets per section
- End with this exact line: *This summary is not medical advice.*
"""

    return call_llm(prompt)


def narrate(profile_report: dict, findings: dict, cluster_report: dict) -> str:
    from llm import call_llm

    significant = {
        i: f for i, f in findings.items()
        if f.get("significant") and "error" not in f
    }

    equity_section = ""
    if profile_report.get("equity_flag"):
        equity_section = f"\nEquity disparities detected:\n{json.dumps(profile_report['equity_details'], indent=2)}"

    prompt = f"""
You are a clinical data interpreter, not a doctor. Summarize the following automated health data analysis in plain English for a patient audience.

Biomarker statistics (mean, std, pct_abnormal):
{json.dumps(profile_report.get("biomarker_stats", {}), indent=2)}

Statistically significant findings:
{json.dumps(significant, indent=2) if significant else "None reached significance."}

Patient risk clusters:
- Sizes: {cluster_report.get("cluster_sizes")}
- Profiles (mean biomarker values per cluster): {json.dumps(cluster_report.get("cluster_profiles", {}), indent=2)}
{equity_section}

Write exactly three Markdown sections using these headings:
## Key findings
## Risk flags
## Equity callout

Rules:
- Omit the "## Equity callout" section entirely if no equity disparities were detected
- Write for a patient, not a researcher — no statistical jargon, no p-values, no variable names
- Be concise: 2–4 bullet points per section
- End the entire response with this exact line: *This summary is not medical advice.*
"""

    return call_llm(prompt)
