"""
The baseline ladder: every rung scored on exactly the same (scenario, goal)
pairs, with the same rollout and the same metrics.

    0  always_stop      STOP at step 1
       wild_type_path   replay the wild-type route, never STOP
       random_action    uniform over all actions
       best trivial     max(always_stop, wild_type_path) -- the bar to beat.
                        Which of the two is stronger flips with the task, so
                        reporting only one understates it.
    1  reachability     one-shot: is the goal still reachable? Scored as
       (probe)          classification, and as a policy that decides STOP and
                        otherwise walks an oracle path -- so any gap to the
                        oracle is the classifier's error alone.
    2  stepwise         rl/stepwise.py: a label at every step (hint
                        supervision); the same encoder as the agent.
    3  rl               rl/dqn.py: one delayed signal per episode.
       oracle           the optimum (ORACLE): the ceiling.

Rungs 0 and the oracle are free. Rung 2 trains here. Rung 3 takes a
checkpoint (``--dqn``), because training it is a long run of its own.

    PYTHONPATH=. python -m rl.ladder --task heldout --n-goals 8 --epochs 25
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .baselines import Oracle, ReachabilityProbe, reachable_labels, trivial_policies
from .tasks import Task, evaluate, load_cascade, make_task, optimum

ORACLE_NOTE = "uses ground truth the agent never sees: a reference line, not a competitor"


def run(task: Task, policies: dict, optima: dict) -> dict:
    env, out = task.env, {}
    for name, p in policies.items():
        r = evaluate(env, p, task.test, task.names, optima, task)
        out[name] = {"correct": r["correct_rate"], "optimal": r["optimal_rate"],
                     "regret": r["mean_regret"], "stop_base": r["stop_rate"],
                     "by_tier": {k: v["correct_rate"] for k, v in r.get("by_tier", {}).items()},
                     "by_kind": {k: v["correct_rate"] for k, v in r.get("by_kind", {}).items()},
                     "oracle": bool(getattr(p, "oracle", False))}
    return out


def table(rows: dict, tiers: list[str]) -> str:
    w = max(len(k) for k in rows) + 2
    head = f"{'rung':{w}s} {'correct':>8s} {'optimal':>8s} {'regret':>9s}"
    head += "".join(f" {t:>9s}" for t in tiers)
    lines = [head, "-" * len(head)]
    for k, v in rows.items():
        line = f"{k:{w}s} {v['correct']:8.3f} {v['optimal']:8.3f} {v['regret']:9.1f}"
        line += "".join(f" {v['by_tier'].get(t, float('nan')):9.3f}" for t in tiers)
        lines.append(line + ("   *" if v["oracle"] else ""))
    if any(v["oracle"] for v in rows.values()):
        lines.append(f"\n* {ORACLE_NOTE}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--cascade", default="R-HSA-202403")
    ap.add_argument("--target", default="Released NF-kB complex",
                    help="reaction name prefix, or 'auto' for the deepest reachable sink")
    # The seven tasks the ladder benchmarks. `fixed` is deliberately NOT among
    # them: it is the tabular sanity check (TCR -> NF-kB under four hand-picked
    # knockouts) and its train set IS its test set, so every rung scores itself
    # on what it was fitted to and the comparison the ladder exists to make is
    # meaningless there. rl/dqn.py still offers it.
    ap.add_argument("--task", default="heldout",
                    choices=["heldout", "mutation", "cellline", "newgene", "drug", "agonist", "reroute"])
    ap.add_argument("--n-goals", type=int, default=8)
    ap.add_argument("--all-sinks", action="store_true",
                    help="every wild-type-reachable terminal reaction is a goal "
                         "(99.6%% corpus coverage; prefer this to --n-goals when sweeping)")
    ap.add_argument("--goals-per-scenario", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=25, help="stepwise baseline epochs (0 to skip it)")
    ap.add_argument("--encoders", nargs="*", default=[], metavar="KIND",
                    choices=["towers", "flat", "gcn", "gat", "rgcn"],
                    help="extra hint-supervised rungs, one per encoder (rl/encoders.py): the model "
                         "ladder. Each is the `stepwise` rung with different message passing, so "
                         "they are comparable to it and to each other. Needs --epochs > 0.")
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--arch", default="towers", choices=["towers", "flat"])
    ap.add_argument("--explore", type=float, default=0.0)
    ap.add_argument("--dqn", default=None, help="a trained rl/dqn.py --save checkpoint (state_dict) to score as rung 3")
    ap.add_argument("--dqn-d", type=int, default=None, help="--d of the run that produced --dqn (default: --d)")
    ap.add_argument("--dqn-arch", default=None, choices=[None, "towers", "flat"],
                    help="--arch of the run that produced --dqn (default: --arch)")
    ap.add_argument("--soft", action="store_true",
                    help="MUST match the run that produced --dqn. Soft links add attention layers "
                         "to the encoder, so a checkpoint trained with them has parameters this "
                         "model does not and load_state_dict fails outright.")
    ap.add_argument("--link", type=float, default=0.0, metavar="W",
                    help="accepted and IGNORED: the link-prediction loss is a training objective "
                         "and does not change the architecture. It exists so one arm's flag list "
                         "can be passed to rl.dqn and rl.ladder unchanged (hpc_scripts/sbatch_all.sh).")
    ap.add_argument("--unwired-frac", type=float, default=1/3, metavar="F",
                    help="MUST match the --unwired-frac of the run that produced --dqn (1/3): it "
                         "changes which training genes are detached, so a mismatch scores the "
                         "checkpoint on a different graph. Node count is unchanged by it, so the "
                         "fingerprint check cannot catch this one.")
    ap.add_argument("--allow-graph-mismatch", action="store_true",
                    help="score a checkpoint whose graph fingerprint differs from the graph being "
                         "scored, with a warning instead of an error. For deliberate cross-graph "
                         "scoring only; otherwise a mismatch means the cascade build has changed "
                         "since training and the numbers are meaningless.")
    ap.add_argument("--mask-ablation", action="store_true",
                    help="also score the trained agent with unfireable reactions masked out. An "
                         "ABLATION, marked as an oracle: masking hands over the enabled set, which "
                         "is what the agent exists to infer (methods section 10). Reuses the same "
                         "weights, so it costs one rollout, not a retrain.")
    ap.add_argument("--no-fp", action="store_true",
                    help="drug/agonist tasks: the checkpoint was trained with rl/dqn.py --no-fp, "
                         "so rebuild its observation without the fingerprint block too")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hpa", default="data/hpa/rna_celline_cascade_genes.tsv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    C = load_cascade(args.cascades, args.cascade)
    expr = None
    if args.task == "cellline":
        from reactome_graphs.context import hpa_table
        expr = hpa_table(args.hpa)
    task = make_task(C, args.target, args.task, seed=args.seed, expression=expr,
                     n_goals=0 if args.all_sinks else args.n_goals,
                     goals_per_scenario=args.goals_per_scenario,
                     all_sinks=args.all_sinks, unwired_frac=args.unwired_frac)
    env = task.env
    optima = {p: optimum(env, *p) for p in set(task.train) | set(task.test)}
    reach = reachable_labels(env, task.test)
    print(f"{C.graph['name']}: task {args.task}, {len(task.train)} train / {len(task.test)} test pairs "
          f"over {len(task.scenarios())} scenarios x {len(task.eval_goals)} goals; "
          f"{reach.mean():.3f} of test pairs reachable")

    policies = trivial_policies(env, seed=args.seed)
    rows = run(task, policies, optima)

    if args.epochs:
        from .stepwise import train_reachability
        print("\none-shot reachability:")
        _, predict, rcurve = train_reachability(env, task.train, epochs=args.epochs, d=args.d,
                                                arch=args.arch, seed=args.seed, log=print)
        rows["reachability (learnt)"] = run(task, {"x": ReachabilityProbe(env, predict)}, optima)["x"]
        held = reachable_labels(env, task.test)
        pred = np.array([predict(s, env.targets[g]) for s, g in task.test])
        rows["reachability (learnt)"]["probe_acc"] = float((pred == held).mean())
        rows["reachability (learnt)"]["train_acc"] = rcurve[-1]["acc"]

        # ---- the same question, per encoder, on OUTCOME supervision only ---
        # This is the rung that matches how the thing would actually be used:
        # you have a graph, someone asks "what if we knock out this protein /
        # add this inhibitor", and you answer once. It needs one label per
        # (scenario, goal) -- did the target still fire -- which is what a
        # simulator or an experiment gives you, and NOT the per-step optimal
        # action the `stepwise` rungs are trained on. Step-level supervision
        # is the most expensive signal in this table and the least like
        # deployment, so the encoder comparison is repeated here on the
        # cheapest one.
        #
        # `probe_acc` is the number to read: held-out classification accuracy,
        # no oracle anywhere in it. The rung's `correct` score is marked oracle
        # because the rollout hands the search to an oracle path once the
        # reachability call is made -- that isolates the decision, but it is
        # not a deployment metric.
        for kind in args.encoders:
            print(f"\none-shot reachability, encoder {kind}:")
            _, pr, rc = train_reachability(env, task.train, epochs=args.epochs, d=args.d,
                                           arch=kind, seed=args.seed, log=print)
            key = f"reachability:{kind}"
            rows[key] = run(task, {"x": ReachabilityProbe(env, pr)}, optima)["x"]
            rows[key]["probe_acc"] = float((np.array([pr(s, env.targets[g]) for s, g in task.test])
                                            == held).mean())
            rows[key]["train_acc"] = rc[-1]["acc"]
            rows[key]["oracle"] = True

    if args.epochs:
        from .stepwise import train as train_stepwise
        print("\nstepwise (hint-supervised):")
        model, curve = train_stepwise(env, task.train, epochs=args.epochs, d=args.d, arch=args.arch,
                                      seed=args.seed, explore=args.explore, log=print)
        rows["stepwise"] = run(task, {"x": model}, optima)["x"]
        rows["stepwise"]["hint_acc"] = curve[-1]["hint_acc"]

    # ---- the model ladder ------------------------------------------------
    # The same hint supervision, the same heads, the same pairs, the same
    # rollout -- only the message passing differs, which is the only way
    # "does the encoder matter?" is answerable. `stepwise` above is this same
    # rung with the agent's own encoder (--arch), so it is the control, and
    # `rl (dqn)` below is the same encoder on a delayed reward, which is the
    # signal comparison. Rows are named stepwise:<kind> so the two readings
    # stay legible in one table.
    #
    # They are built here rather than in their own array on purpose: the
    # expensive part of a run is make_task and the rollouts, not the training
    # (measured 2027-01-01 on MITF-M: four encoders trained in 299 s against a
    # shared setup of comparable size, with gcn 3x FASTER than towers), so
    # scoring every encoder in one process amortises that cost and guarantees
    # identical pairs. A separate array per encoder would pay the build again
    # each time and risk the pair sets drifting apart.
    for kind in args.encoders:
        print(f"\nstepwise, encoder {kind} (hint-supervised):")
        from .stepwise import train as train_stepwise
        m, c = train_stepwise(env, task.train, epochs=args.epochs, d=args.d, arch=kind,
                              seed=args.seed, explore=args.explore, log=print)
        key = f"stepwise:{kind}"
        rows[key] = run(task, {"x": m}, optima)["x"]
        rows[key]["hint_acc"] = c[-1]["hint_acc"]

    if args.dqn:
        # rl/dqn.py --save writes a state_dict, so rebuild the model around the
        # same env. --dqn-d / --dqn-arch must match the run that produced it.
        from .gnn import GraphHeads
        from .graph_obs import GraphObs
        # The observation has to be built exactly as rl/dqn.py built it, or the
        # state_dict will not load. On the drug and agonist tasks dqn.py adds a
        # fingerprint block for the drug nodes (PCA to 32 dims), so a GraphObs
        # without it is 42 features wide where the checkpoint is 75 -- which is
        # how the whole drug + agonist half of the 2026-12-31 ladder sweep
        # died, 102 of 456 tasks, every one of them at `load_state_dict`.
        df = None
        if args.task in ("drug", "agonist") and not args.no_fp:
            from reactome_graphs.drugs import fingerprints
            df = fingerprints(list(env.drugs.values()))
        # And the same RNG state, not just the same features. GraphObs reduces a
        # feature block with torch.pca_lowrank, which is randomised, so the basis
        # it lands in depends on the torch RNG: dqn.train() seeds immediately
        # before building the observation, while the rungs above have since
        # consumed the stream. Without re-seeding here the state_dict loads
        # cleanly onto features in a DIFFERENT basis (measured: max abs
        # difference 10.9 on R-HSA-9730414) and the rl rung silently scores
        # nonsense -- worse than the crash, because nothing says so.
        torch.manual_seed(args.seed)
        q = GraphHeads(GraphObs(env, drug_features=df), d=args.dqn_d or args.d,
                       arch=args.dqn_arch or args.arch, soft=args.soft)
        from .fingerprint import load_checkpoint
        fp = load_checkpoint(args.dqn, q, q.go, strict=not args.allow_graph_mismatch)
        if fp:
            print(f"  checkpoint graph {fp}: matches the graph being scored")
        q.eval()
        rows["rl (dqn)"] = run(task, {"x": q}, optima)["x"]

        # The masking ablation: the SAME trained weights, rolled out with
        # unfireable reactions scored -inf. It needs no extra training, so the
        # disagreement with the design guide (mask vs penalise) costs one more
        # rollout per run rather than another 456 training jobs. Marked as an
        # oracle: it reads the simulator's enabled set at every step, which is
        # what the agent is supposed to be inferring.
        if args.mask_ablation:
            from .masked import MaskedPolicy
            rows["rl (dqn, masked) (oracle)"] = run(task, {"x": MaskedPolicy(q, env)}, optima)["x"]

    best = max(rows["always_stop"]["correct"], rows["wild_type_path"]["correct"])
    order = (["always_stop", "wild_type_path", "random_action", "random_legal (oracle)",
              "stop_or_wild_type (oracle)", "reachability (learnt)"]
             # the model-ladder rungs sit next to the control they differ from
             # by one thing: the outcome-supervised rows beside the
             # reachability rung, the hint-supervised ones beside `stepwise`
             + [f"reachability:{k}" for k in args.encoders]
             + ["stepwise"]
             + [f"stepwise:{k}" for k in args.encoders]
             + ["rl (dqn)"]
             + (["rl (dqn, masked) (oracle)"] if args.mask_ablation else [])
             + ["oracle"])
    rows = {k: rows[k] for k in order if k in rows}
    tiers = sorted({t for v in rows.values() for t in v["by_tier"]})
    print("\n" + table(rows, tiers))
    kinds = sorted({k for v in rows.values() for k in v["by_kind"]})
    if kinds:
        print("\ncorrect by what the perturbation did to the route:")
        print("\n" + table({k: {**v, "by_tier": v["by_kind"]} for k, v in rows.items()}, kinds))
    print(f"\nbest trivial (the bar): {best:.3f}")
    if "stop_or_wild_type (oracle)" in rows:
        print(f"no-search ceiling (perfect reachability + wild-type route): "
              f"{rows['stop_or_wild_type (oracle)']['correct']:.3f} -- beating this needs real routing")
    if "reachability (learnt)" in rows:
        r = rows["reachability (learnt)"]
        print(f"one-shot reachability: {r['probe_acc']:.3f} held-out accuracy "
              f"(train {r['train_acc']:.3f}); its rollout score is that decision alone, "
              f"since the search is handed to an oracle")
    if "stepwise" in rows:
        print(f"stepwise hint accuracy {rows['stepwise']['hint_acc']:.3f} vs rollout correct "
              f"{rows['stepwise']['correct']:.3f}  -- the gap is behaviour-cloning drift")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"config": vars(args), "best_trivial": best,
                       "n_test_pairs": len(task.test), "reachable_frac": float(reach.mean()),
                       "goal_depth": {str(g): task.depth[g] for g in task.eval_goals},
                       "rows": rows}, f, indent=1)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
