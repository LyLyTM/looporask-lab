"""Exact finite model of where extra compute helps a decision model.

Self-defined formalisation inspired by the abstract of arXiv:2612.40766
("Loop or Ask?").  A decision = read facts + combine them.  Three ways to
spend compute:

* loop  -- extra passes: per-fact read error halves each loop, but the
  number of facts that can be combined saturates (capacity cap).
* ask   -- decomposition: the model only looks up one fact at a time
  (focused lookup error), code combines exactly, cost = #lookups.
* token -- reasoning in generated tokens: small per-step slip, no combine
  cap, but a token budget truncates long procedures and latency is high.

All probabilities are exact ``Fraction`` values obtained by census over
fact assignments / read-error patterns, or by exact linear algebra for
the slippery FrozenLake planning family.  Standard library only.
"""
from fractions import Fraction as F
from itertools import product

# ---------------------------------------------------------------- parameters
LOOKUP_ERROR = F(1, 16)      # focused single-fact lookup error (ask)
TOKEN_SLIP = F(1, 32)       # per-step slip when reasoning in tokens
COMBINE_CAP = 4             # loop combine capacity saturates here
CHAIN_BRANCH = 4            # wrong link lands among this many nodes


def read_error(loops):
    """Per-fact read error after ``loops`` extra passes: halves each time."""
    return F(1, 4) * F(1, 2) ** loops


def combine_capacity(loops, cap=COMBINE_CAP):
    """Facts a looped model can combine: grows, then saturates at cap."""
    return min(1 + loops, cap)


# ------------------------------------------------------------------- rules
def _first_true(bits, limit=None):
    """Answer of a priority rule list: first true index+1, else 0."""
    n = len(bits) if limit is None else min(limit, len(bits))
    for i in range(n):
        if bits[i]:
            return i + 1
    return 0


def rules_accuracy(n, error, capacity=None, p=F(1, 3)):
    """Exact accuracy on n priority rules, DP over facts (3 states).

    Each fact is true independently with prob ``p``; each read flips it
    independently with prob ``error``; the combiner only looks at the
    first ``capacity`` perceived facts (None = all).  States: neither
    side has fired yet (alive), both fired at the same rule (correct,
    locked), or exactly one side fired first (doomed: final answers
    must differ).  Equivalent to census over all fact/read patterns.
    """
    cap = n if capacity is None else min(capacity, n)
    alive, correct = F(1), F(0)
    for i in range(n):
        if i < cap:
            stay = (1 - p) * (1 - error)
            hit = p * (1 - error)
        else:
            stay = 1 - p
            hit = F(0)
        correct += alive * hit
        alive = alive * stay
    return correct + alive  # alive at end = both answer 0


def rules_loop(n, loops, p=F(1, 3)):
    return rules_accuracy(n, read_error(loops), combine_capacity(loops), p)


def rules_ask(n, error=LOOKUP_ERROR, p=F(1, 3)):
    return rules_accuracy(n, error, None, p)


def rules_token(n, budget=None, slip=TOKEN_SLIP, p=F(1, 3)):
    cap = None if budget is None else min(budget, n)
    return rules_accuracy(n, slip, cap, p)


def rules_ask_expected_lookups(n, error=LOOKUP_ERROR, p=F(1, 3)):
    """Ask checks rules in priority order and stops at first perceived true.

    Perceived-true prob per fact q = p(1-e)+(1-p)e, independent across
    facts, so E[lookups] = sum_{i<n} (1-q)^i exactly.
    """
    q = p * (1 - error) + (1 - p) * error
    return sum((1 - q) ** i for i in range(n))


def ask_chunk_accuracy(n, chunk, p=F(1, 3)):
    """Ask whose sub-questions themselves combine ``chunk`` facts.

    A sub-question over c facts is answered by the base model in one pass
    (single-pass read error and combine capacity inside the chunk); code
    only combines chunk answers.  Exact DP over chunks with the same
    alive/correct/doomed states; chunk-local probabilities by census.
    chunk=1 is the pure lookup decomposition.
    """
    if chunk == 1:
        return rules_ask(n, p=p)
    e = read_error(0)
    cap = combine_capacity(0)
    alive, correct = F(1), F(0)
    for start in range(0, n, chunk):
        c = min(chunk, n - start)
        stay = hit = F(0)
        for x in product((0, 1), repeat=c):
            wx = F(1)
            for b in x:
                wx *= p if b else 1 - p
            truth = _first_true(x)
            for y in product((0, 1), repeat=c):
                wy = F(1)
                for b, cc in zip(x, y):
                    wy *= (1 - e) if b == cc else e
                perceived = _first_true(y, cap)
                if truth == 0 and perceived == 0:
                    stay += wx * wy
                elif truth == perceived:
                    hit += wx * wy
        correct += alive * hit
        alive = alive * stay
    return correct + alive


# ------------------------------------------------------------------- chain
def chain_accuracy(n, error, capacity=None, branch=CHAIN_BRANCH):
    """Follow a chain of n links (exact closed form of the error census).

    Links beyond the combine capacity are not followed at all: the model
    guesses the final node uniformly among ``branch`` nodes.  A misread
    link within capacity likewise leaves only the uniform guess.  Hence
    accuracy = (1-e)^f * [f == n] + (1 - (1-e)^f * [f == n]) / branch
    with f = followed links; in particular f < n gives exactly
    1/branch no matter how well the followed links are read.
    """
    followed = n if capacity is None else min(capacity, n)
    clean = (1 - error) ** followed if followed == n else F(0)
    return clean + (1 - clean) / branch


def chain_loop(n, loops):
    return chain_accuracy(n, read_error(loops), combine_capacity(loops))


def chain_ask(n, error=LOOKUP_ERROR):
    return chain_accuracy(n, error, None)


def chain_token(n, budget=None, slip=TOKEN_SLIP):
    cap = None if budget is None else min(budget, n)
    return chain_accuracy(n, slip, cap)


# ------------------------------------------------------------------- costs
def cost_loop(loops):
    return F(1 + loops)                 # forward passes


def cost_ask(n):
    return F(n)                         # one lookup pass per fact


def cost_token(n, tokens_per_step=16):
    return F(n * tokens_per_step)       # generated tokens, latency units


def accuracy_per_cost(acc, cost):
    return acc / cost


# ------------------------------------------------- correlated / repeated ask
def majority_lookup_error(error, votes, rho=F(0)):
    """Error of majority vote over repeated lookups of one fact.

    With prob ``rho`` all lookups share one common read (perfectly
    correlated); otherwise independent.  Exact census over vote patterns.
    """
    if votes % 2 == 0:
        raise ValueError("votes must be odd")
    indep = F(0)
    for errs in product((0, 1), repeat=votes):
        w = F(1)
        for e_ in errs:
            w *= error if e_ else 1 - error
        if sum(errs) * 2 > votes:
            indep += w
    return rho * error + (1 - rho) * indep


# ------------------------------------------------------------- FrozenLake
ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up right down left


class Lake:
    def __init__(self, rows, cols, holes, goal, start=(0, 0)):
        self.rows, self.cols = rows, cols
        self.holes = frozenset(holes)
        self.goal = goal
        self.start = start

    def cells(self):
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    def terminal(self, s):
        return s == self.goal or s in self.holes

    def step(self, s, a):
        """Slippery transitions: intended 1/2, each perpendicular 1/4."""
        outs = {}
        for da, prob in ((0, F(1, 2)), (1, F(1, 4)), (-1, F(1, 4))):
            dr, dc = ACTIONS[(a + da) % 4]
            ns = (min(max(s[0] + dr, 0), self.rows - 1),
                  min(max(s[1] + dc, 0), self.cols - 1))
            outs[ns] = outs.get(ns, F(0)) + prob
        return outs

    def step_det(self, s, a):
        dr, dc = ACTIONS[a]
        return (min(max(s[0] + dr, 0), self.rows - 1),
                min(max(s[1] + dc, 0), self.cols - 1))


def evaluate_stationary(lake, policy, horizon=12):
    """Exact success prob within ``horizon`` steps under a stationary
    policy (backward DP over Fractions; undiscounted infinite-horizon
    success is degenerate here -- hugging a wall reaches the goal a.s.)."""
    vals = {s: F(1) if s == lake.goal else F(0) for s in lake.cells()}
    for _ in range(horizon):
        vals = {s: (vals[s] if lake.terminal(s) else
                    sum(prob * vals[ns]
                        for ns, prob in lake.step(s, policy[s]).items()))
                for s in lake.cells()}
    return vals[lake.start]


def finite_horizon_optimal(lake, horizon=12):
    """Optimal finite-horizon DP.  Returns (value, policies) where
    policies[h] is the optimal action dict with h steps remaining."""
    vals = {s: F(1) if s == lake.goal else F(0) for s in lake.cells()}
    policies = {}
    for h in range(1, horizon + 1):
        policy = {}
        new = {}
        for s in lake.cells():
            if lake.terminal(s):
                new[s] = vals[s]
                continue
            best_a, best_v = None, None
            for a in range(4):
                v = sum(prob * vals[ns]
                        for ns, prob in lake.step(s, a).items())
                if best_v is None or v > best_v:
                    best_a, best_v = a, v
            policy[s] = best_a
            new[s] = best_v
        policies[h] = policy
        vals = new
    return vals[lake.start], policies


def evaluate_schedule(lake, policies, horizon=12):
    """Execute a steps-remaining policy schedule on the true lake."""
    vals = {s: F(1) if s == lake.goal else F(0) for s in lake.cells()}
    for h in range(1, horizon + 1):
        policy = policies[h]
        vals = {s: (vals[s] if lake.terminal(s) else
                    sum(prob * vals[ns]
                        for ns, prob in lake.step(s, policy[s]).items()))
                for s in lake.cells()}
    return vals[lake.start]


def deterministic_lookahead_policy(lake, depth):
    """Loop-style planner: depth-step lookahead assuming NO slip.

    Leaf value: 1 at goal, -1 at hole, else -Manhattan/(rows+cols).
    Deeper lookahead = more confident in a wrong (deterministic) model.
    """
    def leaf(s):
        if s == lake.goal:
            return F(1)
        if s in lake.holes:
            return F(-1)
        d = abs(s[0] - lake.goal[0]) + abs(s[1] - lake.goal[1])
        return -F(d, lake.rows + lake.cols)

    def look(s, d):
        if lake.terminal(s) or d == 0:
            return leaf(s)
        return max(look(lake.step_det(s, a), d - 1) for a in range(4))

    policy = {}
    for s in lake.cells():
        if lake.terminal(s):
            continue
        policy[s] = max(range(4),
                        key=lambda a: (look(lake.step_det(s, a), depth - 1),
                                       leaf(lake.step_det(s, a))))
    return policy


def greedy_policy(lake):
    """Token-budget-exhausted fallback: step toward goal, avoid known holes
    only if a non-hole step also reduces distance."""
    policy = {}
    for s in lake.cells():
        if lake.terminal(s):
            continue
        def score(a):
            ns = lake.step_det(s, a)
            d = abs(ns[0] - lake.goal[0]) + abs(ns[1] - lake.goal[1])
            return (ns in lake.holes, d)
        policy[s] = min(range(4), key=score)
    return policy


def ask_lake_expected(lake, error=LOOKUP_ERROR, horizon=12):
    """Ask: read every cell (hole or not) with lookup error, plan exactly
    (finite-horizon optimal DP) on the perceived map, execute the
    schedule on the true lake.  Exact census over perceived hole subsets."""
    free = [s for s in lake.cells() if s != lake.start and s != lake.goal]
    total = F(0)
    for mask in product((0, 1), repeat=len(free)):
        perceived = frozenset(s for s, m in zip(free, mask) if m)
        w = F(1)
        for s in free:
            w *= (1 - error) if (s in perceived) == (s in lake.holes) else error
        perceived_lake = Lake(lake.rows, lake.cols, perceived,
                              lake.goal, lake.start)
        _, policies = finite_horizon_optimal(perceived_lake, horizon)
        # fill states that are holes only in the perceived map
        for h in policies:
            for s in lake.cells():
                if not lake.terminal(s) and s not in policies[h]:
                    policies[h][s] = 1
        total += w * evaluate_schedule(lake, policies, horizon)
    return total


def loop_lake_value(lake, depth, horizon=12):
    policy = deterministic_lookahead_policy(lake, depth)
    return evaluate_stationary(lake, policy, horizon)


# ------------------------------------------------------------- census misc
def crossover_n(max_n=12):
    """First n where ask beats the best loop (rules family), else None."""
    for n in range(1, max_n + 1):
        best_loop = max(rules_loop(n, l) for l in range(9))
        if rules_ask(n) > best_loop:
            return n
    return None


def best_strategy_rules(n, token_budget=None):
    cands = {}
    for l in range(9):
        cands[f"loop{l}"] = (rules_loop(n, l), cost_loop(l))
    cands["ask"] = (rules_ask(n), rules_ask_expected_lookups(n))
    cands["token"] = (rules_token(n, token_budget), cost_token(n))
    return cands
