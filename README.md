# AI Productivity Intelligence

An interactive research and analytics application exploring how developers
report using AI coding tools and how they perceive their productivity,
software quality, trust, and review practices.

> **Academic demonstration:** results are descriptive and exploratory. The
> dataset is not a representative sample, and the saved classifier has not
> been validated for real-world prediction.

## Research objective

The project provides an accessible way to examine self-reported experiences
with AI coding tools and agents. It brings survey summaries and an experimental
classification example together in a single Streamlit application. The survey
captures perceptions; it does not directly measure development time or
objective programming output.

## Application features

- Interactive charts for survey distributions and aggregate comparisons.
- A hypothetical productivity classifier powered by a saved Logistic
  Regression pipeline.
- Saved model-comparison metrics and privacy-filtered class summaries.
- An aggregate data explorer with downloadable, anonymised summaries.
- Privacy-conscious public views: no individual response downloads, free-text
  answers, or identifying metadata; categories with fewer than five records are
  suppressed.

### Dashboard sections

1. **Research overview** — introduces the project and summarizes key themes.
2. **Survey analytics** — explores aggregate distributions of tool adoption,
   usage, and self-reported outcomes.
3. **Developer insights** — visualizes descriptive relationships between
   developer characteristics and reported experiences.
4. **Productivity predictor** — generates a hypothetical Q32 classification
   using the existing saved model and its 31 required inputs.
5. **Model evaluation** — presents saved comparison metrics and
   privacy-filtered evaluation details.
6. **Aggregate data explorer** — displays distributions and downloads
   anonymised summary tables rather than individual records.
7. **Methodology & limitations** — describes the research context, analytical
   approach, and interpretation limits.

## Screenshots

Screenshots will be added after capture and review:

- **Overview:** _Screenshot placeholder — `docs/screenshots/overview.png`_
- **Survey analytics:** _Screenshot placeholder —
  `docs/screenshots/survey-analytics.png`_
- **Predictor and model evaluation:** _Screenshot placeholder —
  `docs/screenshots/model-demo.png`_
- **Aggregate explorer:** _Screenshot placeholder —
  `docs/screenshots/aggregate-explorer.png`_

## Technology stack

- Python 3.10+
- Streamlit
- pandas and NumPy
- scikit-learn and joblib
- Plotly
- openpyxl

## Installation and setup

Clone the repository and change into its project directory. Create and activate
a virtual environment, then install the dependencies.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The application requires the approved survey data and saved model/evaluation
artifacts expected by the project. Provide these through an appropriately
protected deployment environment; do not publish personal or identifiable
survey responses.

## Run the application

From the project directory, start Streamlit:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## Deployment

The application can be hosted on Streamlit Community Cloud or another platform
that supports Python and Streamlit. Use `app.py` as the application entry
point and install dependencies from `requirements.txt`. Before deployment,
confirm that the required approved data and model artifacts are available to
the application, review repository contents for private data, and keep any
credentials out of source control.

See the [Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app)
for platform-specific instructions.

## Limitations

- Survey answers are self-reported perceptions, not objective productivity
  measurements.
- The available dataset is not representative of the broader developer
  population; displayed totals describe records in this research dataset.
- Model results are from an experimental demonstration and do not establish
  real-world predictive accuracy.
- Survey associations are descriptive and do not demonstrate causation.

