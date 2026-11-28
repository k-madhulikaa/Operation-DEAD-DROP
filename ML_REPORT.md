# Operation DEAD DROP — Machine Learning Report

## 1. Objective
Two supervised machine learning models run locally inside the autonomous agent (`ml_model.py`, `signal_model.py`) to convert noisy pre-mission intelligence and physical signal readings into calibrated priors before the agent moves:
1. **Intel Reliability Classifier** (`data/intel_history.csv`, 600 samples) — predicts `P(accurate = 1)` for each report in `intel_live.csv`.
2. **Signal Distance Regressor** (`data/ping_calibration.csv`, 200 samples) — predicts Euclidean distance from a listening post to the hidden classified file given `foliage` and `strength_dbm`.

---

## 2. Model 1: Intel Reliability Classifier

- **Features**: Categorical (`claim`, `source`) via `OneHotEncoder(handle_unknown="ignore")`, plus numerical (`age_hrs`, `corroborations`, `signal`) via `StandardScaler`.
- **Empirical Findings**: Historical accuracy varies strongly by `source` (`SATELLITE` 70.0%, `DRONE` 61.3%, `SIGINT` 39.9%, `INFORMANT` 17.9%), `corroborations` (0: 27.0% vs 4: 75.8%), `age_hrs` (accurate mean 20.9 hrs vs inaccurate 26.4 hrs), and `signal` (accurate mean 0.548 vs inaccurate 0.470).
- **Model Selection (5-Fold Stratified CV)**:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Soft-Voting Ensemble (`LogReg + SVC-RBF`)** | **0.7567 ± 0.0355** | **0.7366** | **0.7724** | **0.7527** | **0.8249** |
| Logistic Regression (`C=1.0`) | 0.7450 | 0.7316 | 0.7483 | 0.7384 | 0.8209 |
| SVC (`kernel="rbf", C=1.0`) | 0.7567 | — | — | — | 0.8200 |
| Random Forest (`n=200, depth=6`) | 0.7283 | — | — | 0.7165 | 0.8082 |
| Gradient Boosting (`n=100, depth=3`) | 0.6967 | — | — | 0.6827 | 0.7689 |

- **Selection & Integration**: The soft-voting `VotingClassifier` (`LogisticRegression + SVC(probability=True)`) was selected for achieving the highest accuracy (**75.67%**), F1 (**0.7527**), and ROC-AUC (**0.8249**) while fitting in ~35 ms. On unseen practice maps, it achieved **92.9% (13/14)** accuracy on `map_A/intel_live.csv` and **71.4% (10/14)** on `map_B/intel_live.csv`. Predictions update per-cell mine log-odds (`prior_mine`) and `FILE` priors without ever asserting uncertain claims as hard KB facts.

---

## 3. Model 2: Signal Distance Regressor & File Localization

- **Features**: `foliage` and `strength_dbm` (standardized with `StandardScaler`).
- **Model Selection (5-Fold CV)**:

| Model | RMSE (cells) | MAE (cells) | $R^2$ |
| :--- | :---: | :---: | :---: |
| **Ridge Regression (`alpha=1.0`)** | **0.4732** | **0.3850** | **0.9721** |
| Polynomial (deg=2) + Ridge | 0.4822 | — | 0.9712 |
| Random Forest Regressor | 0.5361 | — | 0.9646 |
| Gradient Boosting Regressor | 0.5528 | — | 0.9624 |

- **Localization Fusion (`signal_model.py`)**: Because `strength_dbm` decays linearly with Euclidean distance and foliage density, linear `Ridge` fits best ($R^2 = 0.9721$). Predicted listening-post distances $\hat{d}_i$ are combined via Gaussian trilateration across all grid cells and fused with Gaussian KDE clustering over `sigint_pings.csv` (`x ≈ col, y ≈ row`) and `FILE` intel priors.
- **Pre-Move Top-1 Localization**:
  - `map_A`: Top-1 cell **`(1, 8)` at 79.25%** probability (actual file: `(1, 8)`).
  - `map_B`: Top-1 cell **`(8, 1)` at 77.67%** probability (actual file: `(8, 1)`).

---

## 4. End-to-End Mission Results
- **`map_A`**: Extracted safely in **15 actions** (`actions_left = 85`, 0 risk).
- **`map_B`**: Detoured around mine at `(5, 2)` via safe resolution, extracted in **31 actions** (`actions_left = 69`, 0 risk).
- **Unseen Generalization (30 synthetic maps)**: **30/30 extracted**, **30/30 survived**, average **22.9 actions** used.
