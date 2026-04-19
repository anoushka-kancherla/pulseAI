# pulseAI

Personalized patient health insights, powered by AI agents.

**Live app: [pulse-ai-health.streamlit.app](https://pulse-ai-health.streamlit.app/)**

---

## What it does

PulseAI takes a CSV of health data and runs it through an AI agent pipeline that produces a plain-English health brief. Upload your own data or try the built-in demos.

A routing agent automatically detects whether the data is for an individual patient or a group, then runs the appropriate pipeline:

**Individual mode**
- Checks each biomarker against sex-stratified clinical reference ranges (20 biomarkers including Apple Watch metrics)
- Flags abnormal values with status (low / normal / high)
- Generates a personalized brief addressed directly to the patient

**Group mode**
- A hypothesis agent profiles the population and proposes statistically testable hypotheses
- Runs t-tests, ANOVA, Pearson correlation, and chi-squared tests with effect sizes
- Clusters patients into low / moderate / high risk groups via K-Means
- Surfaces demographic health equity disparities
- Writes a population-level narrative summary

---

## Running locally

```bash
git clone https://github.com/anoushka-kancherla/pulseAI.git
cd pulseAI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Add a `.env` file:
```
GEMINI_API_KEY=your-key-here
```

Then run:
```bash
streamlit run app.py
```

---

## Stack

| Layer | Tools |
|---|---|
| AI agents | Google Gemini 2.5 Flash (`google-genai`) |
| Frontend | Streamlit |
| Statistics | SciPy — t-test, ANOVA, Pearson r, chi-squared |
| ML | scikit-learn — K-Means, PCA, silhouette scoring |
| Visualizations | Plotly |
| Data | pandas, NumPy |
