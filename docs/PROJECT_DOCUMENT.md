# AI Productivity Intelligence — Project Documentation

> **Project Type:** MSc IT Research & Interactive Analytics Application  
> **Primary Entry Points:** [app.py](../app.py) (Streamlit Dashboard), [main.py](../main.py) (Data Preparation), [src/experiment.py](../src/experiment.py) (Phase 2 Model Comparison)  
> **Academic Notice:** Results are descriptive and exploratory. The dataset is non-representative and combines 11 genuine survey responses with 189 synthetic records generated for pipeline testing and demonstration. Saved classifier metrics do not establish real-world predictive accuracy.

---

## 1. Executive Summary

**AI Productivity Intelligence** is an end-to-end data science and interactive analytics project investigating how software developers adopt AI coding tools and autonomous coding agents, and how they perceive their impact on productivity, code quality, learning, trust, and human review practices.

The project is structured into two decoupled layers:

1. **Offline Research & Modeling Pipeline (`main.py`, `src/`):** Validates and exports survey records from the source Excel workbook (`ai_agent_productivity_200_responses.xlsx`), separates genuine and synthetic records by provenance, generates exploratory summaries and charts, and runs a leakage-controlled, reproducible Phase 2 classification experiment comparing four `scikit-learn` pipelines on the Q32 productivity target.
2. **Privacy-Aware Interactive Web Application (`app.py`, `app/`):** A seven-page dark-themed Streamlit dashboard that presents aggregated survey analytics, descriptive developer insights, saved model comparison metrics, an experimental Q32 predictor powered by a pre-trained Logistic Regression pipeline, and an anonymised aggregate CSV exporter—all protected by small-cell suppression (`n >= 5`) and strict metadata/free-text exclusion.

---

## 2. Problem Statement, Objectives & Research Questions

### 2.1 Research Context

As AI coding assistants and autonomous multi-step coding agents become common in software engineering workflows, understanding developer perceptions around speed gains, code correctness, maintainability, skill dependence, and required human oversight is essential. Because the available questionnaire captures **self-reported perceptions** rather than timed or objective coding output, this project frames its findings strictly as descriptive survey exploration paired with a bounded ML classification demonstration.

### 2.2 Core Objectives

- **Data Provenance & Integrity:** Preserve exact source responses from the primary workbook sheet while strictly separating genuine responses from synthetic demonstration records during offline analysis and training.
- **Descriptive Analytics:** Summarize developer demographics, AI tool adoption, autonomous agent usage, perceived productivity, trust, and verification habits across the dataset.
- **Bounded ML Experimentation:** Evaluate baseline and conventional multi-class classifiers on the five-level Q32 self-reported productivity target while excluding target-adjacent leakage columns and preventing overfitting on tiny real samples.
- **Privacy-Conscious Dissemination:** Deliver an interactive research UI that exposes aggregate patterns and hypothetical model behavior without revealing respondent-level rows, free-text answers, timestamps, internal provenance tags, or small-count subgroups (`< 5`).

### 2.3 Analytical Questions

1. How do respondents report adopting and using AI coding tools and autonomous agents?
2. How do self-reported productivity responses differ across developer roles, experience, skill levels, and usage frequencies?
3. How do a most-frequent baseline and conventional classifiers (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`) perform on the Q32 productivity classification task in a controlled synthetic holdout?

---

## 3. System Architecture & Repository Structure

### 3.1 High-Level Data & Application Flow

```mermaid
flowchart TD
    XLSX["ai_agent_productivity_200_responses.xlsx<br/>(Main sheet: All 200 Responses)"] --> MAIN["main.py<br/>(prepare_project)"]
    MAIN --> RAW["data/raw/ai_agent_productivity_200_responses.xlsx"]
    MAIN --> CSV_ALL["data/processed/all_responses.csv (200 rows)"]
    MAIN --> CSV_GEN["data/processed/genuine_responses.csv (11 rows)"]
    MAIN --> CSV_SYN["data/processed/synthetic_responses.csv (189 rows)"]
    MAIN --> EXP_OUT["outputs/reports/dataset_summary.json<br/>outputs/charts/*.png"]

    CSV_SYN --> EXP["src/experiment.py<br/>(Phase 2 Stratified 80/20 Holdout)"]
    EXP --> MODELS["models/phase2/*.joblib<br/>(4 fitted sklearn Pipelines)"]
    EXP --> METRICS["outputs/metrics/phase2/<br/>experiment_config.json & model_comparison.*"]
    EXP --> REPORTS["outputs/reports/phase2/<br/>*_evaluation.json"]

    CSV_ALL --> APP_DATA["app/data.py<br/>(Public filter + SHA-256 check)"]
    CSV_SYN --> APP_DATA
    MODELS --> APP_DATA
    METRICS --> APP_DATA
    REPORTS --> APP_DATA
    APP_DATA --> UI["app.py<br/>(7-Page Streamlit Dashboard)"]
```

### 3.2 Directory & File Inventory

| Path | Role / Responsibility |
| :--- | :--- |
| [app.py](../app.py) | Streamlit entry point; configures page metadata, sidebar navigation, theme styling, artifact loading, and routing across 7 pages. |
| [main.py](../main.py) | Offline data preparation script (`prepare_project`); copies raw workbook, validates provenance counts, exports CSVs with round-trip cell verification, and generates provenance charts/summary. |
| [requirements.txt](../requirements.txt) | Pinned dependency ranges (`pandas`, `numpy`, `openpyxl`, `streamlit`, `plotly`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`). |
| [.streamlit/config.toml](../.streamlit/config.toml) | Streamlit dark theme palette (`#0b1020` background, `#a78bfa` primary accent) and headless server mode. |
| [src/data_loader.py](../src/data_loader.py) | Constants (`MAIN_SHEET`, `GENUINE_SOURCE`, `SYNTHETIC_SOURCE`, `SOURCE_COLUMN`, `TARGET_COLUMN`) and Excel/CSV I/O helpers. |
| [src/preprocessing.py](../src/preprocessing.py) | Validates required columns, checks provenance counts (`11` genuine, `189` synthetic), checks target completeness, and splits dataframes by provenance. |
| [src/exploratory_analysis.py](../src/exploratory_analysis.py) | Writes `outputs/reports/dataset_summary.json` and Matplotlib bar charts (`response_provenance.png`, `genuine_productivity_responses.png`). |
| [src/train.py](../src/train.py) | Standalone CLI trainer (`MIN_TRAINING_ROWS = 30`) enforcing explicit `--include-synthetic-demo` opt-in before training on synthetic data. |
| [src/evaluation.py](../src/evaluation.py) | Standalone CLI evaluator for models saved by `src/train.py`, outputting provenance-labeled JSON reports. |
| [src/experiment.py](../src/experiment.py) | Phase 2 reproducible benchmark comparing 4 models on a stratified synthetic-only split (`seed=42`, `test_size=0.2`). |
| [app/data.py](../app/data.py) | Cached Streamlit data/artifact loaders; strips non-public columns (`prepare_public_responses`), verifies dataset SHA-256, and validates saved model pipelines. |
| [app/styles.py](../app/styles.py) | Custom CSS for dark theme, typography (`Space Grotesk`, `DM Sans`), hero banner, metric cards, notices, and buttons. |
| [app/components.py](../app/components.py) | Shared UI helpers, `MIN_PUBLIC_CELL_SIZE = 5` suppression, characteristic multiselect filters, and Plotly chart rendering. |
| [app/overview.py](../app/overview.py) | Page 1: **Research overview** (KPIs, research focus, study snapshot, Q32 distribution). |
| [app/analytics.py](../app/analytics.py) | Page 2: **Survey analytics** (filterable bar charts for developer profile, AI adoption, usage, and safeguards). |
| [app/developer_insights.py](../app/developer_insights.py) | Page 3: **Developer insights** (heatmaps and grouped/stacked comparisons across experience, skill, frequency, role, and trust). |
| [app/predictor.py](../app/predictor.py) | Page 4: **Productivity predictor** (31-input hypothetical respondent form running the saved `logistic_regression.joblib` pipeline). |
| [app/model_evaluation.py](../app/model_evaluation.py) | Page 5: **Model evaluation** (saved Phase 2 comparison table/chart, suppression-filtered confusion matrix, per-class metrics). |
| [app/dataset_explorer.py](../app/dataset_explorer.py) | Page 6: **Aggregate data explorer** (single-question distribution viewer and small-cell-suppressed aggregate CSV download). |
| [app/about.py](../app/about.py) | Page 7: **Methodology & limitations** (research background, modeling design, limitations, and future scope). |
| [tests/test_research_app.py](../tests/test_research_app.py) | Automated `unittest` suite covering source privacy, public view filtering, export suppression, saved metrics, model inference, and full 7-page `AppTest` rendering. |

---

## 4. Dataset & Survey Instrument Design

### 4.1 Source Data & Provenance Split

The authoritative source file is `ai_agent_productivity_200_responses.xlsx` (worksheet `"All 200 Responses"`), containing **200 records** and **40 columns**. During `main.py` execution, `validate_responses` in [src/preprocessing.py](../src/preprocessing.py) asserts exact structural integrity and splits the records by `response_source` into `data/processed/all_responses.csv`, `data/processed/genuine_responses.csv`, and `data/processed/synthetic_responses.csv`, verifying that CSV text matches the source dataframe cell-for-cell without type coercion.

| Provenance (`response_source`) | Record Count | Role in Project |
| :--- | :---: | :--- |
| `Genuine - user-provided survey response` | 11 | Descriptive reporting only (`outputs/reports/dataset_summary.json`, `genuine_productivity_responses.png`); excluded from ML training due to insufficient sample size (`< 30`). |
| `Synthetic - generated for demonstration/testing` | 189 | Used for Phase 2 pipeline training/evaluation (`src/experiment.py`) and as the feature schema/option reference for the experimental predictor. |
| **Total** | **200** | Loaded into the aggregate public research views (with provenance labels stripped). |

#### Target Variable (`Q32`) Distribution by Provenance

Target column: **`32. Compared with coding without AI, how would you rate your productivity when using AI coding agents?`**

| Q32 Category (Ordered) | Genuine (`n = 11`) | Synthetic (`n = 189`) | Synthetic Train (`n = 151`) | Synthetic Test (`n = 38`) |
| :--- | :---: | :---: | :---: | :---: |
| `Much Lower` | 0 | 13 | 10 | 3 |
| `Slightly Lower` | 1 | 25 | 20 | 5 |
| `About the Same` | 3 | 47 | 38 | 9 |
| `Slightly Higher` | 5 | 73 | 58 | 15 |
| `Much Higher` | 2 | 31 | 25 | 6 |
| **Total** | **11** | **189** | **151** | **38** |

### 4.2 Complete Survey Instrument Schema (40 Columns)

| Group | Columns | Description / Role |
| :--- | :--- | :--- |
| **Metadata** | `Timestamp`, `response_source` | Submission timestamp and provenance tag. Excluded from ML features and stripped from all public UI views. |
| **Developer Profile & Adoption (Q1–Q11)** | `Q1` Current role; `Q2` Years of programming experience; `Q3` Programming areas (multi-select); `Q4` Self-rated programming skill (numeric); `Q5` Programming project frequency; `Q6` Used AI tools for programming; `Q7` AI coding tools used (multi-select); `Q8` AI programming frequency (numeric); `Q9` Autonomous AI agent usage frequency; `Q10` Main use of AI coding tools; `Q11` Share of programming work assisted by AI. | Core independent profile and adoption variables (`Q1`–`Q11` included in ML model). Note: `Q3` and `Q7` are split on `, ` in public multi-choice charts. |
| **Perceived Speed & Workload (Q12–Q15)** | `Q12` Reduces time to complete tasks; `Q13` Complete more tasks in same time; `Q14` Solve problems faster; `Q15` Reduces repetitive work. | **Excluded from Phase 2 ML features** as target-adjacent productivity statements (leakage control). |
| **Quality, Verification, Learning & Dependence (Q16–Q30)** | `Q16` Functional requirements; `Q17` Improves final code quality; `Q18` Maintainable/understandable code; `Q19` Contains errors/bugs; `Q20` Requires significant modification; `Q21` Verify before integration; `Q22` Understand unfamiliar concepts; `Q23` Learn new technologies faster; `Q24` Improved problem-solving ability; `Q25` Trust code technical correctness; `Q26` Can identify incorrect code; `Q27` Feel dependent on AI; `Q28` Excessive use may reduce skills; `Q29` Comfortable solving without AI; `Q30` Human review is necessary. | Core attitudinal, safeguard, and learning predictors (`Q16`–`Q30` included in ML model). |
| **Overall Outcomes & Trust (Q31–Q36)** | `Q31` Overall effectiveness; `Q32` **Productivity vs. coding without AI (Target)**; `Q33` Quality vs. manually written code; `Q34` Trust to implement small feature independently (numeric); `Q35` Trust to implement complete feature independently (numeric); `Q36` Believe AI agents improve overall software development. | `Q32` is the prediction target. `Q31` and `Q33` are **excluded from Phase 2 ML features** for leakage control. `Q34`–`Q36` are included as ML features. |
| **Open-Ended Free Text (Q37–Q38)** | `Q37` Biggest advantage of AI coding agents; `Q38` Biggest limitation or risk of AI coding agents. | Included in Phase 2 ML features as categorical text; **excluded from all public dashboard displays and exports** to protect anonymity. |

---

## 5. Machine Learning Pipeline & Phase 2 Methodology

### 5.1 Guardrails & Leakage Control

Two complementary mechanisms govern model training:

1. **Provenance Guardrail ([src/train.py](../src/train.py)):** Sets `MIN_TRAINING_ROWS = 30`. Because only 11 genuine records exist, default training refuses to fit on genuine records alone and requires an explicit `--include-synthetic-demo` flag for demonstration runs.
2. **Leakage Control ([src/experiment.py](../src/experiment.py)):** Explicitly drops **9 columns** from the 40-column dataset before model fitting:
   - Target & metadata (`3`): `Q32`, `Timestamp`, `response_source`
   - Target-adjacent productivity/effectiveness/quality evaluations (`6`): `Q12`, `Q13`, `Q14`, `Q15`, `Q31`, `Q33`

This leaves **31 input features**:
- **27 categorical features:** `Q1`, `Q2`, `Q3`, `Q5`, `Q6`, `Q7`, `Q9`, `Q10`, `Q11`, `Q16`–`Q30`, `Q36`, `Q37`, `Q38`
- **4 numeric features:** `Q4`, `Q8`, `Q34`, `Q35`

### 5.2 Experimental Setup (`src/experiment.py`)

- **Dataset:** `data/processed/synthetic_responses.csv` (189 rows; SHA-256 verified against `b6c7d7adc60377ec8b50ef817448970b02b7f3138ba53b30526e83d1fc1937f2` in `experiment_config.json`).
- **Train/Test Partition:** Stratified 80/20 split (`test_size=0.2`, `random_state=42`) yielding **151 training rows** and **38 held-out test rows**, retaining all 5 Q32 classes in both splits.
- **Preprocessing (`ColumnTransformer`, fit strictly on the training partition within each `Pipeline`):**
  - *Categorical pipeline:* `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(handle_unknown="ignore")`
  - *Numeric pipeline:* `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()`
- **Library Version:** `scikit-learn` `1.9.1`.
- **Compared Models:**
  - `dummy_most_frequent`: `DummyClassifier(strategy="most_frequent")` (majority-class baseline)
  - `logistic_regression`: `LogisticRegression(max_iter=3000, random_state=42)`
  - `decision_tree`: `DecisionTreeClassifier(random_state=42)`
  - `random_forest`: `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)`
- **Evaluation Metrics:** `accuracy`, `macro_precision`, `macro_recall`, `macro_f1` (`zero_division=0`), full 5×5 `confusion_matrix`, and per-class `classification_report`.

---

## 6. Phase 2 Experimental Results

### 6.1 Held-Out Model Comparison (`n = 38` Synthetic Test Rows)

Results loaded from [model_comparison.csv](../outputs/metrics/phase2/model_comparison.csv) and [model_comparison.json](../outputs/metrics/phase2/model_comparison.json):

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| `dummy_most_frequent` | 0.394737 | 0.078947 | 0.200000 | 0.113208 |
| **`logistic_regression`** | **0.447368** | 0.356667 | **0.337778** | **0.333218** |
| `decision_tree` | 0.368421 | 0.261438 | 0.260000 | 0.252183 |
| `random_forest` | **0.447368** | **0.364655** | 0.273333 | 0.245913 |

### 6.2 Per-Class Performance of Top Model (`logistic_regression`)

From [logistic_regression_evaluation.json](../outputs/reports/phase2/logistic_regression_evaluation.json):

| Q32 Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Much Lower` | 0.000 | 0.000 | 0.000 | 3 |
| `Slightly Lower` | 0.200 | 0.200 | 0.200 | 5 |
| `About the Same` | 0.417 | 0.556 | 0.476 | 9 |
| `Slightly Higher` | 0.500 | 0.600 | 0.545 | 15 |
| `Much Higher` | 0.667 | 0.333 | 0.444 | 6 |
| **Macro Avg** | **0.357** | **0.338** | **0.333** | **38** |
| **Weighted Avg** | **0.428** | **0.447** | **0.425** | **38** |

**Key Analytical Observations:**

- **Why Macro F1 Matters:** Because the dataset is imbalanced (`Slightly Higher` accounts for 15 of 38 test rows, or 39.5%), the `dummy_most_frequent` baseline achieves 0.395 accuracy while scoring 0.000 F1 on all four other classes (`macro_f1 = 0.113`). Similarly, `random_forest` ties `logistic_regression` on accuracy (`0.447`), but collapses on minority classes (`0.000` F1 on both `Much Lower` and `Slightly Lower`), yielding `macro_f1 = 0.246`.
- **Logistic Regression Selection:** `logistic_regression` achieves the highest `macro_f1` (`0.333`) and `macro_recall` (`0.338`), making it the selected artifact for the interactive **Productivity predictor** page.
- **Small-Holdout Instability:** All models score `0.000` F1 on `Much Lower` (only 3 test rows), illustrating how small test counts make class-level metrics noisy.

---

## 7. Interactive Streamlit Application & Privacy Architecture

### 7.1 Dashboard Pages (`app.py`, `app/*.py`)

1. **Research overview ([app/overview.py](../app/overview.py)):** Displays total dataset record count (`200`), models evaluated (`4`), best macro F1 (`0.333` — Logistic Regression), research focus questions, study snapshot, and a suppressed Q32 bar chart.
2. **Survey analytics ([app/analytics.py](../app/analytics.py)):** Interactive multiselect filters (`Role`, `Programming experience`, `Used AI coding tools`) feeding grouped bar charts across Developer Profile (`Q1`–`Q4`), AI Adoption & Usage (`Q6`–`Q11`), and Perceived Outcomes & Safeguards (`Q16`, `Q21`, `Q30`, `Q32`–`Q35`). Multi-select questions (`Q3`, `Q7`) are exploded into individual tool/area counts.
3. **Developer insights ([app/developer_insights.py](../app/developer_insights.py)):** Visualizes descriptive cross-relationships: AI adoption by experience, density heatmaps of `Q32` against skill (`Q4`), AI frequency (`Q8`), and assisted work share (`Q11`), mean feature-trust rating (`Q34`, `Q35`) by agent usage frequency (`Q9`), and stacked `Q32` breakdown by developer role (`Q1`).
4. **Productivity predictor ([app/predictor.py](../app/predictor.py)):** Renders a 31-input Streamlit form organized into three collapsible groups (`Q1–Q11`, `Q16–Q30`, `Q34–Q38`). Submits inputs directly to the cached `logistic_regression.joblib` pipeline (validating `feature_columns`, `model_name`, `target_column`, `named_steps`, and `predict_proba`) and charts predicted class probabilities without retraining.
5. **Model evaluation ([app/model_evaluation.py](../app/model_evaluation.py)):** Loads saved Phase 2 comparison metrics and JSON reports, displays grouped bar charts across all four models, and provides a model selector showing a suppression-filtered confusion matrix and per-class precision/recall/F1 table.
6. **Aggregate data explorer ([app/dataset_explorer.py](../app/dataset_explorer.py)):** Allows inspecting any public survey question (`Q1`–`Q36`), displays suppressed frequency/percentage tables and Plotly bar charts, and exports an anonymised CSV (`aggregated_ai_productivity_results.csv`).
7. **Methodology & limitations ([app/about.py](../app/about.py)):** Documents the background, analytical questions, questionnaire scope, Phase 2 modeling design, interpretation caveats, and future research directions.

### 7.2 Architectural Decisions: Privacy & Integrity Controls

- **Public Column Allowlisting:** `prepare_public_responses` in [app/data.py](../app/data.py) permits only numbered questions `Q1`–`Q36`. `Timestamp`, `response_source`, and free-text responses (`Q37`, `Q38`) are stripped before reaching public pages.
- **Small-Cell Suppression (`MIN_PUBLIC_CELL_SIZE = 5`):** Enforced uniformly across bar charts (`suppress_small_counts`), filter dropdowns (`apply_characteristic_filters`), heatmaps/grouped charts (`_suppressed_counts`), confusion matrices & per-class evaluation tables (`app/model_evaluation.py`), predictor selectbox options (`app/predictor.py`), and CSV downloads (`serialize_aggregate_export`). Filters yielding fewer than 5 rows are blocked from rendering.
- **Internal Provenance Isolation:** Unit tests verify that the strings `"genuine"`, `"synthetic"`, and `"response_source"` never appear in `app.py`, `app/*.py`, or rendered text across all 7 pages, preventing disclosure of internal classification labels in public views.
- **Artifact & Data Integrity Verification:** `app/data.py` validates the SHA-256 checksum of `synthetic_responses.csv` against `experiment_config.json` and verifies the exact 31-feature schema and pipeline structure (`preprocess`, `classifier`) before serving predictions.

---

## 8. Verification & Automated Testing

Automated checks reside in [tests/test_research_app.py](../tests/test_research_app.py) (`ResearchAppTests`, 6 test cases):

| Test Case | Verified Behavior |
| :--- | :--- |
| `test_dashboard_source_contains_no_private_classification_labels` | Confirms `app.py` and `app/*.py` contain none of `"genuine"`, `"synthetic"`, or `"response_source"`. |
| `test_public_view_excludes_metadata_and_free_text` | Confirms `load_responses()` returns 200 public rows with only `Q1`–`Q36`, excluding `Timestamp`, `response_source`, `Q37`, and `Q38`. |
| `test_download_contains_only_suppressed_aggregates` | Confirms `serialize_aggregate_export` outputs only `["Question", "Response category", "Count", "Percent"]` with every count $\ge 5$. |
| `test_model_evaluation_loads_the_saved_comparison_and_reports` | Confirms `load_phase2_outputs()` matches `model_comparison.csv`, includes all 4 models, and verifies `test_rows == 38`. |
| `test_saved_pipeline_predicts_from_its_exact_feature_schema` | Confirms `logistic_regression.joblib` accepts the 31-feature schema, outputs predictions and valid probability distributions summing to `1.0`. |
| `test_all_seven_pages_render_without_internal_classifications` | Uses `streamlit.testing.v1.AppTest` to render all 7 pages with zero exceptions, verifies absence of restricted terms in rendered widgets, verifies all 31 predictor inputs, and submits the prediction form end-to-end. |

### Common Commands (Windows PowerShell)

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Prepare CSVs and exploratory outputs from the Excel workbook
python main.py

# 3. Run Phase 2 synthetic-only model comparison
python -m src.experiment

# 4. Run automated privacy and Streamlit smoke tests
python -m unittest discover -s tests -v

# 5. Launch the interactive dashboard
streamlit run app.py
```

---

## 9. Limitations & Future Scope

### 9.1 Current Limitations

- **Non-Representative Sample & Synthetic Majority:** Only 11 of 200 records are genuine user-provided responses; the remaining 189 are synthetic records for testing and demonstration. Displayed dashboard totals describe dataset records rather than real-world developer population prevalence.
- **Self-Reported Perceptions Only:** The survey captures subjective opinions about speed, quality, and productivity rather than objective telemetry (e.g., task completion time, defect density, PR throughput).
- **Experimental ML Validity:** Phase 2 metrics come from a single 38-row stratified synthetic holdout (`random_state=42`). Synthetic answers may encode generation-consistent correlations even after excluding `Q12`–`Q15`, `Q31`, and `Q33`, and small classes (`Much Lower`, `n = 3` in test) yield unstable class-level scores.
- **Non-Causal Associations:** Relationships visualized in **Survey analytics** and **Developer insights** are purely descriptive and do not establish causal impact of AI usage on productivity or trust.

### 9.2 Future Research Directions

1. Collect a larger, ethically sourced, and verified sample of practicing software developers across roles and seniority levels.
2. Pair survey perceptions with objective engineering metrics (controlled task completion times, code review defect counts, test pass rates).
3. Replace the single synthetic holdout with cross-validation or nested validation on verified real-world observations, using predefined predictors collected prior to or independently of the target outcome.
4. Capture and publish dashboard screenshots under `docs/screenshots/` as referenced in [README.md](../README.md).

