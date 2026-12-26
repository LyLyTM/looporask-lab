"""Print the 10 benchmark tables for looporask-lab (exact Fractions)."""
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from looporask.core import (  # noqa: E402
    Lake, ask_chunk_accuracy, ask_lake_expected, best_strategy_rules,
    chain_ask, chain_loop, chain_token, combine_capacity, crossover_n,
    evaluate_stationary, finite_horizon_optimal, greedy_policy,
    loop_lake_value, majority_lookup_error, read_error, rules_accuracy,
    rules_ask, rules_ask_expected_lookups, rules_loop, rules_token,
)


def d(x):
    return f"{float(x):.4f}"


print("== 1. Reading vs combining capacity as loops grow ==")
for loops in range(7):
    print(f"loops={loops}: read_error={read_error(loops)} "
          f"single-fact acc={d(rules_loop(1, loops))} "
          f"combine_capacity={combine_capacity(loops)}")

print("\n== 2. Priority rules: loop / ask / token by n (p=1/3) ==")
for n in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24):
    loops = " ".join(d(rules_loop(n, l)) for l in range(7))
    print(f"n={n:2d} loop[{loops}] ask={d(rules_ask(n))} "
          f"token={d(rules_token(n))} "
          f"E[lookups]={d(rules_ask_expected_lookups(n))}")
print(f"crossover n (ask > best of loop0..8): {crossover_n(24)}")

print("\n== 3. Marginal gain per extra loop: n=2 vs n=12 rules ==")
for n in (2, 12):
    gains = [d(rules_loop(n, l + 1) - rules_loop(n, l)) for l in range(6)]
    print(f"n={n}: gains {gains}")

print("\n== 4. Chain of links: capacity cliff ==")
for n in (1, 2, 4, 6, 8, 12, 16, 24):
    print(f"n={n:2d} loop3={d(chain_loop(n, 3))} loop6={d(chain_loop(n, 6))} "
          f"ask={d(chain_ask(n))} token={d(chain_token(n))} "
          f"token_budget8={d(chain_token(n, 8))}")

print("\n== 5. Ask sub-questions that themselves combine (chunk size) ==")
for chunk in (1, 2, 3, 4, 6, 8):
    print(f"chunk={chunk}: rules n=6 acc={d(ask_chunk_accuracy(6, chunk))} "
          f"n=12 acc={d(ask_chunk_accuracy(12, chunk))}")

print("\n== 6. Describing the procedure (capacity bonus) vs ask, n=12 ==")
for extra in range(6):
    acc = rules_accuracy(12, read_error(2), combine_capacity(2) + extra)
    print(f"loop2 capacity+{extra}: {d(acc)}")
print(f"ask (code combines): {d(rules_ask(12))}")

print("\n== 7. Rule density p changes the winner (n=12) ==")
for p in (F(1, 10), F(1, 3), F(1, 2), F(4, 5)):
    print(f"p={p}: loop6={d(rules_loop(12, 6, p))} "
          f"ask={d(rules_ask(12, p=p))} token={d(rules_token(12, p=p))} "
          f"E[lookups]={d(rules_ask_expected_lookups(12, p=p))}")

print("\n== 8. Slippery FrozenLake: optimal / ask / loop-lookahead / greedy ==")
lake3 = Lake(3, 3, {(1, 1)}, (2, 2))
lake4 = Lake(4, 4, {(1, 1), (2, 3), (3, 1)}, (3, 3))
for lake, name in ((lake3, "3x3"), (lake4, "4x4")):
    for horizon in (12, 20):
        opt, _ = finite_horizon_optimal(lake, horizon)
        det = " ".join(d(loop_lake_value(lake, dep, horizon))
                       for dep in range(1, 9))
        ask = (f" ask={d(ask_lake_expected(lake, horizon=horizon))}"
               if name == "3x3" else "")
        print(f"{name} H={horizon}: optimal={d(opt)}{ask} "
              f"greedy={d(evaluate_stationary(lake, greedy_policy(lake), horizon))} "
              f"det-lookahead depth1..8 [{det}]")

print("\n== 9. Repeated lookups: majority vote under correlated error ==")
for votes in (1, 3, 5, 7):
    row = " ".join(d(majority_lookup_error(F(1, 16), votes, rho))
                   for rho in (F(0), F(1, 4), F(1, 2), F(1)))
    print(f"votes={votes}: error at rho=0,1/4,1/2,1 -> {row}")
for votes in (1, 3, 5):
    e = majority_lookup_error(F(1, 16), votes, F(1, 4))
    print(f"ask with {votes} voted lookups (rho=1/4): e={d(e)} "
          f"rules n=12 acc={d(rules_ask(12, error=e))}")

print("\n== 10. Accuracy vs cost, rules n=12 ==")
for name, (acc, cost) in best_strategy_rules(12).items():
    print(f"{name:6s} acc={d(acc)} cost={d(cost)} acc/cost={d(acc / cost)}")
