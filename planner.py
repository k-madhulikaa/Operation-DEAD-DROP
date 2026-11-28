"""
Decision-Making & Safe Path Planner for Operation DEAD DROP.

Priorities:
  1. If carrying the file: return to MP=(1,1) along a proven-safe path and EXTRACT.
  2. Never step on a confirmed mine (P(Mine) == 1.0).
  3. Prefer 100%-safe paths toward likely file locations; if blocked by uncertain
     cells, explore nearby safe unvisited cells first to resolve tremors safely.
  4. When risk is unavoidable, pick the path minimizing -log(P(survival)).
"""

import heapq
import math
from collections import deque

from sim import DIRS, MP, SIZE, manhattan, neighbours

DELTA_TO_DIR = {delta: name for name, delta in DIRS.items()}


def _step_action(src, dst):
    dr = dst[0] - src[0]
    dc = dst[1] - src[1]
    direction = DELTA_TO_DIR[(dr, dc)]
    return ("MOVE", direction)


def bfs_shortest_path(start, goal, allowed_cells):
    """Return shortest path [start, ..., goal] within allowed_cells, or None."""
    if start == goal:
        return [start]
    if goal not in allowed_cells:
        return None
    queue = deque([start])
    parent = {start: None}
    while queue:
        cur = queue.popleft()
        for nb in neighbours(cur):
            if nb in allowed_cells and nb not in parent:
                parent[nb] = cur
                if nb == goal:
                    path = [goal]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])
                    path.reverse()
                    return path
                queue.append(nb)
    return None


def dijkstra_min_risk_path(start, goal, mine_probs, visited):
    """
    Find a path from start to goal minimizing cumulative log-risk:
      cost(cell) = -log(1 - mine_probs[cell]) + step_penalty
    Never steps on confirmed mines (mine_probs >= 0.999).
    """
    if start == goal:
        return [start], 0.0, 1.0
    pq = [(0.0, 0, start)]
    best_cost = {start: 0.0}
    parent = {start: None}
    counter = 0

    while pq:
        cost, _, cur = heapq.heappop(pq)
        if cost > best_cost.get(cur, float("inf")):
            continue
        if cur == goal:
            path = [goal]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            path.reverse()
            surv = 1.0
            for c in path[1:]:
                surv *= max(0.0, 1.0 - mine_probs.get(c, 0.0))
            return path, cost, surv

        for nb in neighbours(cur):
            p_mine = mine_probs.get(nb, 0.06)
            if p_mine >= 0.999 and nb != goal:
                continue
            if p_mine >= 0.999:
                continue
            risk_cost = -math.log(max(1e-6, 1.0 - min(0.99, p_mine)))
            step_cost = 0.003 if nb in visited else 0.002
            new_cost = cost + risk_cost + step_cost
            if new_cost < best_cost.get(nb, float("inf")):
                best_cost[nb] = new_cost
                parent[nb] = cur
                counter += 1
                heapq.heappush(pq, (new_cost, counter, nb))

    return None, float("inf"), 0.0


def choose_action(percept, kb, visited, prior_mine_prob, file_dist):
    """Select the next simulator action based on KB state and probabilistic localization."""
    pos = percept["pos"]

    # 1. Mission Return Phase
    if percept["has_file"]:
        if pos == MP:
            return ("EXTRACT",)
        safe_cells = kb.known_safe_cells() | visited | {MP, pos}
        path = bfs_shortest_path(pos, MP, safe_cells)
        if path and len(path) >= 2:
            return _step_action(pos, path[1])
        # Fallback min-risk return (should rarely happen since we came via safe/survived cells)
        mine_probs = kb.estimate_mine_probabilities(prior_mine_prob)
        path, _, _ = dijkstra_min_risk_path(pos, MP, mine_probs, visited)
        if path and len(path) >= 2:
            return _step_action(pos, path[1])
        return ("MOVE", "S" if pos[0] > 1 else "W")

    # 2. Compute posterior mine probabilities and candidate file probabilities
    mine_probs = kb.estimate_mine_probabilities(prior_mine_prob)
    safe_cells = kb.known_safe_cells() | visited | {pos}
    candidates = set(kb.file_candidates) - kb.known_mine_cells()
    if not candidates:
        candidates = {c for c in kb.all_cells if c not in visited and c not in kb.known_mine_cells()}

    cand_weights = {c: file_dist.get(c, 1e-6) for c in candidates}
    total_w = sum(cand_weights.values()) or 1.0
    cand_probs = {c: w / total_w for c, w in cand_weights.items()}

    # Most likely file cell
    ranked_cands = sorted(candidates, key=lambda c: cand_probs[c], reverse=True)
    top_file = ranked_cands[0]

    # 3. Direct SAFE path to a high-probability file candidate
    safe_reachable_cands = []
    for c in ranked_cands:
        if c in safe_cells:
            path = bfs_shortest_path(pos, c, safe_cells)
            if path:
                safe_reachable_cands.append((cand_probs[c], len(path), c, path))

    # If a valid file candidate is already proven SAFE and reachable:
    # - Always go immediately if signal is STRONG/WEAK or it's a top candidate
    if safe_reachable_cands:
        if percept["signal"] in ("STRONG", "WEAK") or len(candidates) <= 3:
            safe_reachable_cands.sort(key=lambda x: (-x[0], x[1]))
            return _step_action(pos, safe_reachable_cands[0][3][1])
        best_safe_prob = max(x[0] for x in safe_reachable_cands)
        if best_safe_prob >= 0.5 * cand_probs[top_file]:
            safe_reachable_cands.sort(key=lambda x: (-x[0], x[1]))
            return _step_action(pos, safe_reachable_cands[0][3][1])

    # 4. Safe unvisited frontier exploration (gathers free tremor/signal info at 0% risk)
    safe_unvisited = [c for c in safe_cells if c not in visited and c != pos]
    if safe_unvisited:
        # Target cells that can reach or border file candidates, or lie close to top_file
        best_score = -float("inf")
        best_path = None
        for uc in safe_unvisited:
            path = bfs_shortest_path(pos, uc, safe_cells)
            if not path:
                continue
            steps = len(path) - 1
            # Prefer safe unvisited cells close to likely file cells & near unknown cells
            expected_dist_to_file = sum(cand_probs[fc] * manhattan(uc, fc) for fc in ranked_cands[:6])
            unknown_nbs = sum(1 for nb in neighbours(uc) if nb not in safe_cells and nb not in kb.known_mine_cells())
            # Also bonus if uc itself is a file candidate
            cand_bonus = 6.0 * cand_probs.get(uc, 0.0)
            score = cand_bonus - expected_dist_to_file - 0.65 * steps + 0.15 * unknown_nbs
            if score > best_score:
                best_score = score
                best_path = path
        if best_path and len(best_path) >= 2:
            # Only take safe detour if it doesn't strand us low on actions
            dist_home = manhattan(best_path[-1], MP)
            if percept["actions_left"] > len(best_path) + dist_home + 4:
                return _step_action(pos, best_path[1])

    # 5. If STRONG signal and candidate neighbour exists, pick safest/best neighbour
    if percept["signal"] == "STRONG":
        strong_nbs = [nb for nb in neighbours(pos) if nb in candidates and mine_probs.get(nb, 0.0) < 0.999]
        if strong_nbs:
            strong_nbs.sort(key=lambda nb: (mine_probs.get(nb, 0.0), -cand_probs.get(nb, 0.0)))
            return _step_action(pos, strong_nbs[0])

    # 6. Minimum-risk path toward best file candidate (when no safe path solves the frontier)
    best_utility = -float("inf")
    best_risk_path = None
    for fc in ranked_cands[:12]:
        path, cost, surv = dijkstra_min_risk_path(pos, fc, mine_probs, visited)
        if not path or len(path) < 2:
            continue
        # Trade off survival probability strongly against file likelihood and distance
        utility = (cand_probs[fc] + 1e-4) * (surv ** 3) / (1.0 + 0.05 * (len(path) - 1))
        if utility > best_utility:
            best_utility = utility
            best_risk_path = path

    if best_risk_path and len(best_risk_path) >= 2:
        return _step_action(pos, best_risk_path[1])

    # 7. Last-resort valid move avoiding known mines
    valid_nbs = [nb for nb in neighbours(pos) if mine_probs.get(nb, 0.0) < 0.999]
    if not valid_nbs:
        valid_nbs = neighbours(pos)
    valid_nbs.sort(key=lambda nb: (mine_probs.get(nb, 0.0), manhattan(nb, top_file)))
    return _step_action(pos, valid_nbs[0])
