"""
Operation DEAD DROP - Autonomous Battlefield AI Agent.

Keeps the required run(sim) entrypoint for the organisers' scorer.
Integrates:
  - Machine Learning (ml_model.py): intel reliability + signal distance regression
  - Signal Localization (signal_model.py): listening-post trilateration + SIGINT pings
  - Custom Knowledge Base & Inference (kb.py): TELL/ASK, unification, chaining, resolution
  - Safe Path Planning (planner.py): risk-aware exploration & MP extraction
"""

from kb import KnowledgeBase
from ml_model import score_live_intel, train_distance_regressor, train_intel_classifier
from planner import choose_action
from signal_model import estimate_file_distribution
from sim import SIZE


def run(sim):
    """Main mission loop called by run_practice.py and the organisers' scorer."""
    percept = sim.reset()

    # 1. Train lightweight ML models on historical calibration & intel datasets (< 20 ms)
    intel_model = train_intel_classifier(sim.data_path("intel_history.csv"))
    dist_model = train_distance_regressor(sim.data_path("ping_calibration.csv"))

    # 2. Score pre-mission live intel and localize the hidden file
    _, prior_mine_prob, prior_file_intel = score_live_intel(
        intel_model, sim.map_path("intel_live.csv")
    )
    file_dist, _ = estimate_file_distribution(
        dist_model,
        sim.map_path("listening_posts.csv"),
        sim.map_path("sigint_pings.csv"),
        prior_file_intel,
    )

    # 3. Initialize custom Knowledge Base & run initial inference
    kb = KnowledgeBase()
    visited = set()

    # Use high-confidence CLEAR claims only as soft priors (never hard facts,
    # since live intel can still be wrong); hard facts come strictly from percepts & rules.
    while not percept["mission_over"]:
        pos = percept["pos"]
        visited.add(pos)

        # Update KB with current percept and run forward chaining + resolution
        kb.update_from_percept(percept)

        # Pick next action via planner
        action = choose_action(percept, kb, visited, prior_mine_prob, file_dist)
        percept = sim.step(action)
