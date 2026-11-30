# Visual Acuity Group (grouped_VA) Classification from OCT Biomarkers

**Machine Learning Lab project (CLO2), Bahria University Islamabad Campus. Instructor: Engr. Kamran Khan**

This project is a supervised machine-learning system that predicts the **visual acuity group** (`grouped_VA`, four ETDRS letter bands) of an eye with neovascular age-related macular degeneration. It uses deep-learning-segmented OCT biomarker volumes plus demographic and visit information. It includes:

- the patient-grouped train/test split
- EDA
- a comparison of 8 classifiers
- hyper-parameter tuning
- the saved best model
- separate training and testing workflows
- a Tkinter GUI
- an automated test suite
- Jupyter notebooks
- an IEEE Access double-column report

> The GUI output is a machine-learning prediction made for coursework. **It is not a clinical diagnosis.**

## Where each required item is

| Required item | Location |
|---|---|
| Train.csv / test.csv (split by patient ID) | `data/Train.csv`, `data/test.csv` |
| Code implementation | `src/`, `gui/`, `notebooks/` |
| Training code / testing code | `src/train.py` / `src/test.py` (+ `notebooks/02_*.ipynb`, `notebooks/03_*.ipynb`) |
| Best checkpoint (trained model) | `models/best_model.joblib` (+ `models/model_metadata.json`) |
| GUI | `gui/app.py` (desktop) and `web/app.py` (browser, Streamlit) |
| Confusion matrix and evaluation | `figures/models/test_confusion_matrix.png`, `results/test/` |
| IEEE Access double-column report | `report/VA_Classification_IEEE_Access_Report.pdf` |
| Testing record | `docs/TESTING_RECORD.md` |

## Objectives
1. Preprocess the data and explore it (EDA).
2. Apply and compare several classification techniques and find the most suitable one.
3. Evaluate the models with suitable metrics and visualisations, and justify the final model.
4. Provide a GUI that predicts `grouped_VA` from patient and retinal parameters.
5. Never let records of the same patient appear in both training and testing.

## Results at a glance

| | Value |
|---|---|
| Final model | Histogram Gradient Boosting (tuned), full preprocessing pipeline in `models/best_model.joblib` |
| 5-fold patient-grouped CV (Train.csv) | macro-F1 **0.487 ± 0.009**, balanced accuracy 0.498, QWK 0.615 |
| Held-out test set (644 unseen patients, 23,069 scans) | macro-F1 **0.490**, accuracy 0.535, balanced accuracy 0.502, weighted F1 0.548, QWK 0.611, macro ROC-AUC 0.775 |
| Majority-class baseline | accuracy 0.471, macro-F1 0.160 |
| Automated tests | 45 / 45 passed (`docs/TESTING_RECORD.md`) |

Per-class F1 on the test set: 0-35 = 0.600, 36-52 = 0.305, 53-69 = 0.365, ge70 = 0.692. The extreme bands are recognised well and the middle bands are hard. Most errors fall into a neighbouring band. Full numbers are in `results/` and in the report.

## Dataset
`data/raw/AMD_longitudinal_MEH_v4.csv` is the Moorfields Eye Hospital neovascular AMD longitudinal dataset from Moraes *et al.*, "Quantifying changes on OCT in eyes receiving treatment for neovascular age-related macular degeneration", *Ophthalmology Science* 4(6):100570, 2024 ([doi:10.1016/j.xops.2024.100570](https://doi.org/10.1016/j.xops.2024.100570)). The dataset's own README is in `data/raw/DATASET_README.md`. The raw file is never modified; its SHA-256 is in `data/raw/SHA256SUMS.txt` and is checked by a test.

| Fact (from the actual data) | Value |
|---|---|
| Raw rows x columns | 169,716 x 16 |
| Patient IDs | 3,359 (every ID has scans of both eyes; 2-216 rows per ID, median 45) |
| Missing target | 27,975 rows |
| Rows with no OCT data (all 8 features missing together) | 32,337 |
| Exact duplicates | 577 (all of them rows without OCT data) |
| Usable rows after cleaning | 115,332 rows / 3,212 patients |
| Class shares | ge70 47.1 %, 53-69 26.0 %, 0-35 15.3 %, 36-52 11.6 % |
| Patients whose VA group changes over time | 95.2 % |

**Features used (14 inputs, plus 1 engineered):**

- `DaysSinceBaseline`
- `Eye`, `FirstTreatedEye`, `Gender`, `grouped_ethnicity`
- `grouped_age` (ordinal)
- OCT voxel counts: `Neurosensory`, `RPE`, `IRF`, `SRF`, `SHRM`, `Drusenoid_PED`, `Serous_PED`, `Fibrovascular_PED`
- engineered: `IsFirstTreatedEye`

`ID` is used **only** to group the data and is never a model input.

### Train.csv / test.csv: split by patient ID
`python -m src.split_data` removes unusable rows, then holds out one fold of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `ID`:

| | Rows | Patients |
|---|---|---|
| `data/Train.csv` | 92,263 | 2,568 |
| `data/test.csv` | 23,069 | 644 |
| Patients in both files | **0** (checked by code and by tests) | |

Class proportions differ by less than 0.1 percentage points between the two files (`results/split_summary.json`).

## Method summary
- **Preprocessing**, all inside one scikit-learn `Pipeline` and fit on training folds only:
  - invalid values are set to missing
  - median or most-frequent imputation
  - `log1p` plus standardisation of the skewed, zero-inflated OCT volumes
  - one-hot encoding of nominal features and ordinal encoding of the age group
  - balanced class weights
  - outliers are kept, because they are real large lesions
- **Models compared** with 5-fold patient-grouped CV: majority baseline, Logistic Regression, Decision Tree, k-NN, RBF SVM (Nystroem approximation), Random Forest, Histogram Gradient Boosting, XGBoost.
- **Tuning:** `RandomizedSearchCV` with 3-fold `StratifiedGroupKFold` on a 40 % patient subsample, for the top 3 models plus Logistic Regression. Each tuned configuration is then re-scored with the same full 5-fold grouped CV.
- **Selection:** highest CV macro-F1. Models within 0.005 are treated as tied, and the simpler one wins. The chosen model is refit on all of Train.csv. Test data is used once, at the end.

| Model (5-fold grouped CV, default settings) | Macro-F1 | Accuracy | QWK |
|---|---|---|---|
| Hist. Gradient Boosting | 0.485 | 0.537 | 0.610 |
| Random Forest | 0.482 | 0.562 | 0.615 |
| XGBoost | 0.478 | 0.536 | 0.603 |
| SVM (RBF, Nystroem) | 0.472 | 0.553 | 0.599 |
| Logistic Regression | 0.456 | 0.511 | 0.560 |
| Decision Tree | 0.452 | 0.501 | 0.558 |
| k-NN | 0.428 | 0.539 | 0.517 |
| Majority baseline | 0.160 | 0.471 | 0.000 |

After tuning (full 5-fold CV): HGB 0.487, XGBoost 0.486, Random Forest 0.485, LogReg 0.456 → **HGB selected**.

## Technologies
- Python 3.12
- scikit-learn 1.9.1, XGBoost 3.4.1
- pandas, NumPy, SciPy
- Matplotlib, Seaborn
- joblib
- Tkinter
- Jupyter
- pytest
- LaTeX (official IEEE Access template)

## Installation
```bash
git clone https://github.com/NotDumbj/amd-visual-acuity-ml.git    # or unzip the submission
cd amd-visual-acuity-ml
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Linux only, if Tkinter is missing:  sudo apt install python3-tk
```
`scikit-learn` and `xgboost` are pinned because the saved checkpoint must be loaded with the versions that created it.

## How to run
All commands are run from the project root.

| Step | Command | Output |
|---|---|---|
| 1. Split data (already done; reproducible) | `python -m src.split_data` | `data/Train.csv`, `data/test.csv`, `results/split_summary.json` |
| 2. EDA | `python -m src.eda` | `figures/eda/*.png`, `results/eda_summary.json` |
| 3. Train, compare, tune, select (~25 min on 4 cores) | `python -m src.train` | `models/best_model.joblib`, `models/model_metadata.json`, `results/*.csv`, `figures/models/*.png` |
| 4. Test (no retraining) | `python -m src.test` | `results/test/` (classification report, confusion matrix, metrics, predictions), test figures |
| 5. GUI | `python gui/app.py` | Desktop window |
| 5b. Web app | `streamlit run web/app.py` | Opens http://localhost:8501 in the browser |
| 6. Automated tests | `python -m pytest -v` | 45 tests (GUI tests need a display) |
| Optional | `python -m src.benchmark_test` | Post-selection test scores of all models (not used for selection) |
| Optional, quick smoke test | `python -m src.train --quick` | Small run on 15 % of patients; writes only `models/quick_model.joblib` and `results/quick/` |

### Notebooks
`jupyter notebook notebooks/` then open:

- `01_EDA.ipynb`: inspection, data-quality checks, split verification and all EDA figures, with interpretation
- `02_Model_Training.ipynb`: the preprocessing pipeline, baseline and tuned model comparison, final model and feature importance. Set `RUN_TRAINING = True` to retrain.
- `03_Testing_and_GUI.ipynb`: held-out test evaluation, CV-vs-test comparison, post-selection benchmark, direct use of the model and GUI screenshots

All three notebooks are saved with their executed outputs.

## GUI
`python gui/app.py` opens a form with:

- days since baseline
- five drop-downs: eye, first treated eye, gender, ethnic group, age group
- eight OCT voxel-count fields, each showing its value in mm³ as you type

Inputs are validated before predicting. The form rejects empty, non-numeric, non-finite, negative and impossibly large values and unselected drop-downs. Each bad field is highlighted in red with a message under it.

- **Predict** (or Enter) shows the predicted `grouped_VA`, what it means, a probability bar for each class with the predicted one outlined, and where it sits on the four-band VA scale.
- **Load test-set example** (Ctrl+L) fills the form from `test.csv`. **Clear** (Esc) resets it.
- **Recent predictions** lists this session's predictions, including the true label for loaded examples.
- **About the model** shows the model and its cross-validated scores.
- A banner states that this is not a clinical diagnosis. If the checkpoint is missing, the app says so instead of crashing.

Screenshots are in `docs/`.

## Web app (Streamlit) and hosting it
`web/app.py` is a browser version of the GUI. It uses the same checkpoint (`VAPredictor`) and the same input checks (`gui/validation.py`) as the desktop app. It has the same form, inline error messages, live mm³ values, probability bars, VA-scale strip and session history, plus a sidebar with the model's cross-validated scores and the disclaimer.

Run it locally:
```bash
pip install -r requirements.txt
streamlit run web/app.py          # opens http://localhost:8501
```

### Free hosting on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub. Allow access to private repos when asked.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository `NotDumbj/amd-visual-acuity-ml`, branch `main`, main file path `web/app.py`.
4. Open **Advanced settings** and choose **Python 3.12**. `web/requirements.txt` is picked up automatically: it sits next to the entry file and holds only what the app needs.
5. Click **Deploy**. The first build takes a few minutes. You get a URL such as `https://<your-app-name>.streamlit.app`.

Notes:
- Apps from private repos are private by default. Share them from the app's **Share** button by adding viewers' emails, or make the app public there.
- The app needs `models/best_model.joblib`, `models/model_metadata.json` and `data/test.csv` (for the example button). All three are in the repo.
- Every push to `main` redeploys automatically.

Alternative: Hugging Face Spaces. Create a Space with the **Streamlit** SDK, upload the repository files (or push with git), and set the app file to `web/app.py`.

## Project structure
```
amd-visual-acuity-ml/
├── data/
│   ├── raw/                     original dataset (unchanged) + its README + checksum
│   ├── Train.csv                training partition (patient-grouped)
│   └── test.csv                 test partition (patient-grouped)
├── src/                         source code
│   ├── config.py                paths, feature lists, seeds
│   ├── data_utils.py            loading, validation, cleaning, preprocessing pipeline
│   ├── split_data.py            patient-grouped split + verification
│   ├── eda.py                   exploratory analysis and figures
│   ├── models.py                candidate models and search spaces
│   ├── train.py                 TRAINING workflow
│   ├── test.py                  TESTING workflow (no retraining)
│   ├── predict.py               inference wrapper used by test + GUI
│   ├── benchmark_test.py        post-selection benchmark
│   └── plot_style.py
├── gui/                         Tkinter app, input validation, screenshot script
├── web/                         Streamlit web app + minimal requirements for hosting
├── .streamlit/config.toml       web app theme
├── models/                      best_model.joblib (best checkpoint) + model_metadata.json
├── notebooks/                   01_EDA, 02_Model_Training, 03_Testing_and_GUI (.ipynb)
├── results/                     CV tables, tuning logs, training log, test reports
├── figures/eda, figures/models  all visualisations
├── tests/                       pytest suite
├── docs/                        TESTING_RECORD.md, GUI screenshots, pytest JUnit XML
├── report/                      IEEE Access LaTeX source + VA_Classification_IEEE_Access_Report.pdf
├── requirements.txt
└── README.md
```

## Model information
- **Checkpoint:** `models/best_model.joblib` (about 0.8 MB). It is a complete scikit-learn `Pipeline` (feature engineering → preprocessing → `HistGradientBoostingClassifier`). Its input is a DataFrame with the 14 raw input columns. Its output is a class index 0-3 that maps to `["0-35", "36-52", "53-69", "ge70"]` (use `src.predict.VAPredictor`, which does the mapping).
- **Hyper-parameters:** learning_rate 0.0203, max_iter 180, max_leaf_nodes 22, min_samples_leaf 182, max_features 0.908, l2_regularization 0.0062, class_weight balanced, random_state 42.
- **Most important features** (permutation importance): SHRM, RPE, IRF, FirstTreatedEye/Eye, age group.

## Report
`report/VA_Classification_IEEE_Access_Report.pdf` is 8 pages, double-column, built with the official IEEE Access LaTeX class (`ieeeaccess.cls`). Every number in it is generated from the files in `results/` by `report/make_report_assets.py`. To rebuild:
```bash
python report/make_report_assets.py
cd report && pdflatex main.tex && pdflatex main.tex
```

## Limitations
- The features carry limited information about vision. Macro-F1 is about 0.49 and the two middle VA bands are hard to separate. Important factors such as baseline VA, lesion location relative to the fovea, atrophy and fibrosis are not in the data.
- The dataset README says each eye has its own ID, but in the v4 file every ID contains both eyes. Grouping by ID is the conservative choice. If one person had two IDs, that could not be detected in the anonymised data.
- Metrics are per scan. Patients with many visits weigh more. Mean per-patient test accuracy is 0.530 (SD 0.230).
- To save compute, tuning used random search on a 40 % patient subsample.
- The data come from a single hospital, a single OCT device and a single segmentation model. External validity is unknown. **Not for clinical use.**

## Authors
| Name | Enrollment |
|---|---|
| Muhammad Jibran | 01-131232-062 |
| Muhammad Raza | 01-131232-064 |

Machine Learning Lab, Bahria University Islamabad Campus. Instructor: Engr. Kamran Khan.
