"""
Signal Localization Module for Operation DEAD DROP.

Combines:
  1. Listening-post trilateration (using the trained distance regressor on
     listening_posts.csv, where Euclidean distance is measured to the hidden file).
  2. SIGINT ping clustering (sigint_pings.csv, where x ~= col and y ~= row in [0.5, 8.5]).
  3. ML-weighted FILE claims from intel_live.csv.
"""

import math
import pandas as pd

from ml_model import PING_FEATURES
from sim import MP, SIZE


def estimate_file_distribution(distance_model, listening_posts_csv, sigint_pings_csv, prior_file_intel):
    """
    Return a normalized probability dict P(File = cell) over all grid cells,
    along with diagnostic info (predicted distances, ping density).
    """
    all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1) if (r, c) != MP]

    # 1. Listening post trilateration likelihood
    lp_df = pd.read_csv(listening_posts_csv)
    lp_scores = {cell: 1.0 for cell in all_cells}
    lp_preds = []
    if not lp_df.empty:
        d_hats = distance_model.predict(lp_df[PING_FEATURES])
        sigma_lp = 0.65
        for (_, post), d_hat in zip(lp_df.iterrows(), d_hats):
            pr, pc = float(post["row"]), float(post["col"])
            d_hat = max(0.0, float(d_hat))
            lp_preds.append((post["post_id"], (int(pr), int(pc)), d_hat))
        for cell in all_cells:
            r, c = cell
            sq_err = 0.0
            for _, (pr, pc), d_hat in lp_preds:
                dist = math.hypot(r - pr, c - pc)
                sq_err += (dist - d_hat) ** 2
            lp_scores[cell] = math.exp(-sq_err / (2.0 * sigma_lp * sigma_lp))

    lp_total = sum(lp_scores.values()) or 1.0
    lp_probs = {cell: v / lp_total for cell, v in lp_scores.items()}

    # 2. SIGINT ping density (x -> col, y -> row)
    pings_df = pd.read_csv(sigint_pings_csv)
    ping_scores = {cell: 1.0 for cell in all_cells}
    if not pings_df.empty:
        xs = pings_df["x"].astype(float).tolist()
        ys = pings_df["y"].astype(float).tolist()
        bw = 0.9
        for cell in all_cells:
            r, c = cell
            density = 0.0
            for px, py in zip(xs, ys):
                d2 = (c - px) ** 2 + (r - py) ** 2
                density += math.exp(-d2 / (2.0 * bw * bw))
            # Exponentiate softly to sharpen the main ping cluster over scattered noise
            ping_scores[cell] = math.exp(0.35 * density)

    ping_total = sum(ping_scores.values()) or 1.0
    ping_probs = {cell: v / ping_total for cell, v in ping_scores.items()}

    # 3. Fuse listening posts + sigint pings + live intel FILE prior
    combined = {}
    for cell in all_cells:
        p_lp = max(1e-9, lp_probs[cell])
        p_ping = max(1e-9, ping_probs[cell])
        p_intel = max(1e-9, prior_file_intel.get(cell, 1.0 / len(all_cells)))
        # Geometric-style fusion weighted toward physical sensor evidence
        combined[cell] = (p_lp ** 0.55) * (p_ping ** 0.35) * (p_intel ** 0.10)

    total = sum(combined.values()) or 1.0
    dist = {cell: val / total for cell, val in combined.items()}
    return dist, lp_preds
