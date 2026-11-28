"""
Machine Learning Models for Operation DEAD DROP.

1. Intel Reliability Classifier:
   Trained on intel_history.csv to predict P(accurate = 1) for each live report
   in intel_live.csv, using source, claim, age_hrs, corroborations, and signal.

2. Signal Distance Regressor:
   Trained on ping_calibration.csv to predict Euclidean distance from foliage
   and strength_dbm for listening_posts.csv trilateration.
"""

import math
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from sim import MP, SIZE

INTEL_FEATURES = ["claim", "source", "age_hrs", "corroborations", "signal"]
PING_FEATURES = ["foliage", "strength_dbm"]


def train_intel_classifier(history_csv_path):
    """Fit the intel reliability classifier on historical intel reports."""
    df = pd.read_csv(history_csv_path)
    X = df[INTEL_FEATURES]
    y = df["accurate"].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["claim", "source"]),
            ("num", StandardScaler(), ["age_hrs", "corroborations", "signal"]),
        ]
    )
    ensemble = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ("svc", SVC(C=1.0, probability=True, random_state=42)),
        ],
        voting="soft",
    )
    model = Pipeline(
        steps=[
            ("pre", preprocessor),
            ("clf", ensemble),
        ]
    )
    model.fit(X, y)
    return model


def train_distance_regressor(calibration_csv_path):
    """Fit the signal-to-distance regressor on ping_calibration.csv."""
    df = pd.read_csv(calibration_csv_path)
    X = df[PING_FEATURES]
    y = df["distance"].astype(float)

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1.0)),
        ]
    )
    model.fit(X, y)
    return model


def score_live_intel(intel_model, live_csv_path):
    """
    Predict accuracy probabilities for live intel reports and aggregate
    per-cell prior probabilities for MINE and FILE.
    """
    df = pd.read_csv(live_csv_path)
    if df.empty:
        all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
        return df, {c: 4.0 / 64.0 for c in all_cells}, {c: 1.0 / 63.0 for c in all_cells if c != MP}

    probs = intel_model.predict_proba(df[INTEL_FEATURES])[:, 1]
    df = df.copy()
    df["pred_accurate"] = probs

    # Log-odds aggregation for mine prior starting from base rate ~4/61
    base_p = 4.0 / 61.0
    log_odds_mine = {
        (r, c): math.log(base_p / (1.0 - base_p))
        for r in range(1, SIZE + 1)
        for c in range(1, SIZE + 1)
    }
    file_score = {
        (r, c): 1.0
        for r in range(1, SIZE + 1)
        for c in range(1, SIZE + 1)
        if (r, c) != MP
    }

    for _, row in df.iterrows():
        cell = (int(row["row"]), int(row["col"]))
        if not (1 <= cell[0] <= SIZE and 1 <= cell[1] <= SIZE):
            continue
        p_acc = float(row["pred_accurate"])
        claim = str(row["claim"]).strip().upper()
        # Convert reliability into damped evidence weight in [-0.8, +1.5]
        strength = max(-0.8, min(1.5, 2.0 * p_acc - 1.0))

        if claim == "MINE":
            if cell in log_odds_mine:
                log_odds_mine[cell] += 1.6 * strength
        elif claim == "CLEAR":
            if cell in log_odds_mine:
                # High-confidence CLEAR lowers mine probability; unreliable CLEAR raises mild suspicion
                log_odds_mine[cell] -= 1.2 * strength
        elif claim == "FILE" and cell != MP:
            # High-confidence FILE boosts file likelihood and implies cell is safe
            if p_acc >= 0.5:
                file_score[cell] *= 1.0 + 4.0 * (p_acc - 0.5)
                log_odds_mine[cell] -= 0.8 * (p_acc - 0.5)

    prior_mine = {}
    for cell, lo in log_odds_mine.items():
        lo_clamped = max(-5.0, min(4.0, lo))
        prior_mine[cell] = 1.0 / (1.0 + math.exp(-lo_clamped))

    total_f = sum(file_score.values()) or 1.0
    prior_file = {cell: val / total_f for cell, val in file_score.items()}
    return df, prior_mine, prior_file
