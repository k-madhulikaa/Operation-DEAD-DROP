"""
Custom Knowledge Base and Logical Inference Engine for Operation DEAD DROP.

Implements from scratch (no external logic libraries):
  - First-order terms and Robinson unification (unify, substitute)
  - TELL and ASK interface over ground facts, definite rules, and CNF clauses
  - Forward chaining (data-driven rule firing)
  - Backward chaining (goal-directed recursive proof with unification)
  - Propositional / grounded resolution (unit propagation + refutation)
"""

from collections import deque
from itertools import product

from sim import MP, SIZE, manhattan, neighbours


def is_var(term):
    return isinstance(term, str) and term.startswith("?")


def substitute(theta, expr):
    """Apply variable substitution dictionary theta to a term, atom, or literal."""
    if is_var(expr):
        seen = set()
        val = expr
        while is_var(val) and val in theta and val not in seen:
            seen.add(val)
            val = theta[val]
        return val
    if isinstance(expr, tuple):
        return tuple(substitute(theta, item) for item in expr)
    if isinstance(expr, list):
        return [substitute(theta, item) for item in expr]
    return expr


def _occurs_in(var, term, theta):
    term = substitute(theta, term)
    if var == term:
        return True
    if isinstance(term, (tuple, list)):
        return any(_occurs_in(var, item, theta) for item in term)
    return False


def unify(x, y, theta=None):
    """Unify two expressions x and y, returning updated substitution or None."""
    if theta is None:
        theta = {}
    x = substitute(theta, x)
    y = substitute(theta, y)
    if x == y:
        return theta
    if is_var(x):
        if _occurs_in(x, y, theta):
            return None
        new_theta = dict(theta)
        new_theta[x] = y
        return new_theta
    if is_var(y):
        if _occurs_in(y, x, theta):
            return None
        new_theta = dict(theta)
        new_theta[y] = x
        return new_theta
    if isinstance(x, (tuple, list)) and isinstance(y, (tuple, list)) and len(x) == len(y):
        cur = theta
        for a, b in zip(x, y):
            cur = unify(a, b, cur)
            if cur is None:
                return None
        return cur
    return None


def lit(sign, pred, *args):
    """Construct a CNF literal: (sign: bool, pred: str, args: tuple)."""
    return (bool(sign), pred, tuple(args))


def negate_lit(literal):
    """Return the logical negation of a CNF literal."""
    sign, pred, args = literal
    return (not sign, pred, args)


def resolve_clauses(c1, c2):
    """
    Resolve two CNF clauses (frozensets of literals).
    Returns a list of non-tautological resolvent clauses.
    """
    resolvents = []
    for l1 in c1:
        comp = negate_lit(l1)
        if comp in c2:
            merged = (c1 - {l1}) | (c2 - {comp})
            # Discard tautologies containing both L and ~L
            if any(negate_lit(m) in merged for m in merged):
                continue
            resolvents.append(frozenset(merged))
    return resolvents


class Rule:
    """Definite Horn clause: antecedents -> consequent."""

    def __init__(self, antecedents, consequent):
        self.antecedents = list(antecedents)
        self.consequent = consequent


class KnowledgeBase:
    """
    Hybrid Knowledge Base supporting:
      - Definite facts & Horn rules (forward & backward chaining with unification)
      - CNF clauses for disjunctive tremor constraints (resolution)
      - Exact file-candidate pruning from Manhattan signal constraints
    """

    def __init__(self):
        self.facts = set()          # Ground atoms, e.g. ("Safe", 1, 2)
        self.facts_by_pred = {}     # Predicate -> set of ground atoms for fast chaining
        self.clauses = set()        # Ground CNF clauses: frozenset of literals
        self.rules = []             # List of Rule objects
        self.all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
        self.file_candidates = set(self.all_cells) - {MP}
        self._init_static_knowledge()

    def _add_fact(self, atom):
        if atom not in self.facts:
            self.facts.add(atom)
            self.facts_by_pred.setdefault(atom[0], set()).add(atom)
            return True
        return False

    def _init_static_knowledge(self):
        # Static adjacency relation for chaining rules
        for cell in self.all_cells:
            for nb in neighbours(cell):
                self._add_fact(("Adj", cell[0], cell[1], nb[0], nb[1]))

        # Domain Horn rules
        self.rules.extend([
            Rule([("NoTremor", "?r", "?c"), ("Adj", "?r", "?c", "?nr", "?nc")], ("Safe", "?nr", "?nc")),
            Rule([("Visited", "?r", "?c")], ("Safe", "?r", "?c")),
            Rule([("FileAt", "?r", "?c")], ("Safe", "?r", "?c")),
            Rule([("Safe", "?r", "?c")], ("NotMine", "?r", "?c")),
            Rule([("Mine", "?r", "?c")], ("NotFile", "?r", "?c")),
        ])

        # Guaranteed safe cells per mission rules: MP and its two neighbours
        self.tell(("Safe", MP[0], MP[1]))
        for nb in neighbours(MP):
            self.tell(("Safe", nb[0], nb[1]))

    # ------------------------------------------------------------------
    # TELL / ASK public interface
    # ------------------------------------------------------------------
    def tell(self, item):
        """
        Add a ground fact atom, CNF clause (frozenset), or Rule to the KB,
        then synchronize unit clauses and run forward chaining + resolution.
        """
        if isinstance(item, Rule):
            self.rules.append(item)
            self.forward_chain()
            return

        if isinstance(item, frozenset):
            if item not in self.clauses:
                self.clauses.add(item)
                self._sync_unit_clause(item)
            return

        # Ground atom tuple e.g. ("Safe", 1, 2)
        if self._add_fact(item):
            self._sync_atom_to_clause(item)

    def _sync_atom_to_clause(self, atom):
        pred = atom[0]
        args = atom[1:]
        if pred in ("Safe", "NotMine"):
            self.clauses.add(frozenset({lit(False, "Mine", *args)}))
            if pred == "Safe":
                self._add_fact(("NotMine", *args))
        elif pred == "Mine":
            self.clauses.add(frozenset({lit(True, "Mine", *args)}))
            self.file_candidates.discard(args)

    def _sync_unit_clause(self, clause):
        if len(clause) == 1:
            sign, pred, args = next(iter(clause))
            if pred == "Mine":
                if sign:
                    self._add_fact(("Mine", *args))
                    self._add_fact(("NotFile", *args))
                    self.file_candidates.discard(args)
                else:
                    self._add_fact(("NotMine", *args))
                    self._add_fact(("Safe", *args))

    def ask(self, query, use_resolution=True):
        """
        Query the KB.
        - If query has variables (e.g. ("Safe", "?r", "?c")), returns list of substitution dicts.
        - If query is ground (e.g. ("Safe", 2, 1)), returns True if entailed, else False.
        """
        has_vars = any(is_var(a) for a in query[1:])
        if has_vars:
            return self.backward_chain(query)

        if query in self.facts:
            return True
        if self.backward_chain(query):
            return True
        if use_resolution:
            pred, args = query[0], query[1:]
            if pred == "Safe":
                return self.resolution_entails(lit(False, "Mine", *args))
            if pred == "Mine":
                return self.resolution_entails(lit(True, "Mine", *args))
            if pred == "NotMine":
                return self.resolution_entails(lit(False, "Mine", *args))
        return False

    # ------------------------------------------------------------------
    # Forward & Backward Chaining
    # ------------------------------------------------------------------
    def forward_chain(self):
        """Derive all new ground facts from current facts and Horn rules."""
        changed = True
        while changed:
            changed = False
            new_facts = []
            for rule in self.rules:
                for theta in self._match_antecedents(rule.antecedents, {}):
                    inferred = substitute(theta, rule.consequent)
                    if not any(is_var(a) for a in inferred) and inferred not in self.facts:
                        new_facts.append(inferred)
            for fact in new_facts:
                if self._add_fact(fact):
                    self._sync_atom_to_clause(fact)
                    changed = True

    def _match_antecedents(self, antecedents, theta):
        if not antecedents:
            yield theta
            return
        first, rest = antecedents[0], antecedents[1:]
        pattern = substitute(theta, first)
        for fact in list(self.facts_by_pred.get(pattern[0], ())):
            if len(fact) == len(pattern):
                new_theta = unify(pattern, fact, theta)
                if new_theta is not None:
                    yield from self._match_antecedents(rest, new_theta)

    def backward_chain(self, goal, visited_goals=None):
        """Prove goal via backward chaining; returns list of matching substitutions."""
        if visited_goals is None:
            visited_goals = set()
        if goal in visited_goals:
            return []
        visited_goals = visited_goals | {goal}

        results = []
        # Direct fact lookup via unification
        for fact in self.facts_by_pred.get(goal[0], ()):
            if len(fact) == len(goal):
                theta = unify(goal, fact, {})
                if theta is not None:
                    results.append(theta)
                    if not any(is_var(a) for a in goal[1:]):
                        return results

        # Rule-based backward search
        for rule in self.rules:
            if rule.consequent[0] != goal[0] or len(rule.consequent) != len(goal):
                continue
            # Rename rule variables per depth to prevent variable capture
            tag = f"_{len(visited_goals)}"
            renamed_cons = self._rename_vars(rule.consequent, tag)
            theta = unify(goal, renamed_cons, {})
            if theta is None:
                continue
            renamed_ants = [self._rename_vars(a, tag) for a in rule.antecedents]
            for final_theta in self._prove_all(renamed_ants, theta, visited_goals):
                # Restrict substitution to variables present in the original goal
                projected = {k: substitute(final_theta, v) for k, v in final_theta.items() if k in goal}
                results.append(projected)
                if not any(is_var(a) for a in goal[1:]):
                    return results
        return results

    def _prove_all(self, goals, theta, visited_goals):
        if not goals:
            yield theta
            return
        first = substitute(theta, goals[0])
        for sub_theta in self.backward_chain(first, visited_goals):
            merged = dict(theta)
            merged.update(sub_theta)
            yield from self._prove_all(goals[1:], merged, visited_goals)

    @staticmethod
    def _rename_vars(expr, suffix):
        if is_var(expr):
            return expr + suffix
        if isinstance(expr, tuple):
            return tuple(KnowledgeBase._rename_vars(x, suffix) for x in expr)
        return expr

    # ------------------------------------------------------------------
    # Resolution Engine
    # ------------------------------------------------------------------
    def run_resolution(self):
        """
        Apply unit propagation and clause subsumption over all stored CNF clauses
        until no new unit literals or simplified clauses are produced.
        """
        changed = True
        while changed:
            changed = False
            unit_clauses = [c for c in self.clauses if len(c) == 1]
            new_clauses = set()
            for uc in unit_clauses:
                unit_lit = next(iter(uc))
                comp = negate_lit(unit_lit)
                for cl in list(self.clauses):
                    if len(cl) > 1 and comp in cl:
                        res = resolve_clauses(uc, cl)
                        for r in res:
                            if r and r not in self.clauses:
                                new_clauses.add(r)
            if new_clauses:
                for nc in new_clauses:
                    self.clauses.add(nc)
                    self._sync_unit_clause(nc)
                changed = True

    def resolution_entails(self, target_lit):
        """
        Proof by refutation: add ~target_lit to relevant clauses and check
        whether resolution derives the empty clause.
        """
        neg_target = frozenset({negate_lit(target_lit)})
        # Keep only clauses connected to target_lit's coordinate neighbourhood
        target_coords = {target_lit[2]}
        relevant = set()
        for cl in self.clauses:
            coords = {l[2] for l in cl}
            if coords & target_coords or len(cl) == 1:
                relevant.add(cl)
        # Expand one hop of multi-literal clauses sharing variables with relevant clauses
        frontier_coords = set(target_coords)
        for _ in range(2):
            added = False
            for cl in self.clauses:
                coords = {l[2] for l in cl}
                if coords & frontier_coords:
                    if cl not in relevant:
                        relevant.add(cl)
                        frontier_coords |= coords
                        added = True
            if not added:
                break

        work = set(relevant) | {neg_target}
        # Unit propagation + bounded pairwise resolution for refutation
        queue = deque([neg_target] + [c for c in relevant if len(c) == 1])
        while queue:
            cur = queue.popleft()
            for other in list(work):
                if cur == other:
                    continue
                if len(cur) == 1 or len(other) == 1:
                    for res in resolve_clauses(cur, other):
                        if len(res) == 0:
                            return True
                        if res not in work:
                            work.add(res)
                            if len(res) <= 2:
                                queue.append(res)
        return False

    # ------------------------------------------------------------------
    # Percept Update & Frontier Risk Estimation
    # ------------------------------------------------------------------
    def update_from_percept(self, percept):
        """Ingest a simulator percept, run chaining & resolution, and prune file candidates."""
        pos = percept["pos"]
        r, c = pos
        self.tell(("Visited", r, c))
        self.tell(("Safe", r, c))

        if percept["tremor"]:
            self.tell(("Tremor", r, c))
            nbs = neighbours(pos)
            disjunction = frozenset(lit(True, "Mine", nb[0], nb[1]) for nb in nbs)
            self.tell(disjunction)
        else:
            self.tell(("NoTremor", r, c))

        # Update exact file candidates from signal
        if percept["has_file"]:
            self.file_candidates = {pos}
            self.tell(("FileAt", r, c))
        else:
            self.file_candidates.discard(pos)
            sig = percept["signal"]
            if sig == "STRONG":
                self.file_candidates = {
                    cell for cell in self.file_candidates if manhattan(pos, cell) == 1
                }
            elif sig == "WEAK":
                self.file_candidates = {
                    cell for cell in self.file_candidates if manhattan(pos, cell) == 2
                }
            elif sig == "NONE":
                self.file_candidates = {
                    cell for cell in self.file_candidates if manhattan(pos, cell) >= 3
                }

        # Run inference fixed point
        self.forward_chain()
        self.run_resolution()
        self.forward_chain()

        if not percept["has_file"] and len(self.file_candidates) == 1:
            fr, fc = next(iter(self.file_candidates))
            self.tell(("FileAt", fr, fc))
            self.forward_chain()
            self.run_resolution()

    def known_safe_cells(self):
        return {(f[1], f[2]) for f in self.facts if f[0] == "Safe"}

    def known_mine_cells(self):
        return {(f[1], f[2]) for f in self.facts if f[0] == "Mine"}

    def active_tremor_clauses(self):
        """Return multi-literal Mine clauses that are not yet satisfied by a known mine."""
        safe = self.known_safe_cells()
        mines = self.known_mine_cells()
        active = []
        for cl in self.clauses:
            if len(cl) <= 1:
                continue
            coords = {l[2] for l in cl if l[0] and l[1] == "Mine"}
            if not coords or (coords & mines):
                continue
            remaining = frozenset(coords - safe)
            if len(remaining) >= 2:
                active.append(remaining)
        # Deduplicate
        return list(set(active))

    def estimate_mine_probabilities(self, prior_mine_prob):
        """
        Compute posterior mine probability P(Mine | KB, prior) for every grid cell.
        Uses exact constraint-weighted model counting on small coupled tremor components
        and noisy-OR fallback for larger/unconstrained cells.
        """
        safe = self.known_safe_cells()
        mines = self.known_mine_cells()
        probs = {}
        for cell in self.all_cells:
            if cell in safe:
                probs[cell] = 0.0
            elif cell in mines:
                probs[cell] = 1.0
            else:
                probs[cell] = float(prior_mine_prob.get(cell, 0.06))

        active = self.active_tremor_clauses()
        if not active:
            return probs

        # Build connected components of cells linked by active tremor clauses
        adj = {}
        for cl in active:
            for c1 in cl:
                adj.setdefault(c1, set()).update(cl - {c1})

        visited = set()
        for start in adj:
            if start in visited:
                continue
            comp = []
            q = deque([start])
            visited.add(start)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in adj.get(cur, ()):
                    if nb not in visited:
                        visited.add(nb)
                        q.append(nb)

            comp_set = set(comp)
            comp_clauses = [cl for cl in active if cl & comp_set]

            # Exact weighted model counting when component size <= 12
            if len(comp) <= 12:
                total_w = 0.0
                cell_w = {c: 0.0 for c in comp}
                p_list = [max(0.02, min(0.95, probs[c])) for c in comp]
                for bits in product((0, 1), repeat=len(comp)):
                    # Check all tremor clauses in this component are satisfied
                    mine_set = {comp[i] for i, b in enumerate(bits) if b}
                    if not all(cl & mine_set for cl in comp_clauses):
                        continue
                    w = 1.0
                    for i, b in enumerate(bits):
                        w *= p_list[i] if b else (1.0 - p_list[i])
                    total_w += w
                    for i, b in enumerate(bits):
                        if b:
                            cell_w[comp[i]] += w
                if total_w > 0:
                    for c in comp:
                        probs[c] = cell_w[c] / total_w
            else:
                # Fallback boost for cells participating in active tremor clauses
                for cl in comp_clauses:
                    boost = 1.0 / len(cl)
                    for c in cl:
                        probs[c] = max(probs[c], boost)

        return probs
