"""The held-out PATHWAY task: train one model across many cascades, then score it
on cascades it has never seen, without a single gradient step on them.

Every other task in rl/tasks.py holds out an *entity* -- a gene, a cell line, a
drug, a lesion site -- inside one cascade, and trains a fresh model per cascade.
None of them asks the question a user actually brings: *I loaded my own pathway,
does any of this transfer?* This module asks only that.

The model is graph-agnostic by construction (rl/encoders.py, rl/gnn.py: the
encoders read their edge list from the GraphObs handed to `forward`, and the
heads score one output per reaction from [h_r, h_target, g]). So the same
weights can be pointed at a graph of a different size. `rebind` does the
pointing; `GraphObs` feature width must match, which `check_width` enforces.

Training is SEQUENTIAL, not interleaved: the shared model visits each training
cascade in turn, warm-started from the last. That reuses rl/dqn.py's train loop
whole, which is the tested one, at the cost of letting the model forget earlier
cascades -- see `--epochs` (more passes over the same list) and the per-cascade
`train_correct` trace in the output, which is what forgetting shows up in. An
interleaved loop sampling a cascade per update would be the stronger design and
needs a replay buffer per action space; it is not what this does.

Scoring is zero-shot on each held-out cascade, against the same trivial rungs
the per-cascade ladder uses (rl/baselines.py), so the numbers sit on the same
bars as results.md 3.2. The comparison that matters is not RL against those
bars but zero-shot against the per-cascade model trained ON the test pathway,
which is the existing sweep and the ceiling here.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch

from .baselines import trivial_policies
from .dqn import train
from .env import REWARDS
from .graph_obs import GraphObs
from .ladder import run as ladder_run
from .tasks import evaluate, load_cascade, make_task, optimum


def rebind(model, go: GraphObs):
    """Point a trained model at a different graph.

    The encoder holds `go` and a `types` buffer sized to that graph's N; the
    heads hold `go` for the link head and the affordance metrics. Everything
    else is per-node or per-reaction MLP weight and is size-free. Rebinding is
    what makes cross-pathway transfer possible at all, and it is also why a
    checkpoint must record which graph it was trained on (rl/fingerprint.py) --
    a silent rebind to the wrong graph produces plausible numbers.
    """
    model.go = go
    enc = getattr(model, "enc", None)
    if enc is not None:
        enc.go = go
        if hasattr(enc, "types"):
            enc.types = go.types
    return model


def check_width(a: GraphObs, b: GraphObs) -> None:
    """Refuse a transfer between graphs whose features do not line up."""
    if a.n_features != b.n_features:
        raise ValueError(
            f"feature width {a.n_features} != {b.n_features}: the model's first layer is "
            "sized to the feature vector, so these graphs cannot share weights. A width "
            "gap usually means one cascade carries a feature block the other does not "
            "(expression, fingerprints); build both with the same flags."
        )


def build(cascades: str, cid: str, kind: str, seed: int, *, expr=None, n_synth: int = 120,
          all_sinks: bool = True, unwired_frac: float = 1 / 3, n_goals: int = 0,
          goals_per_scenario=None, mode=None, fingerprints: bool = True) -> dict:
    """Assemble one cascade: task, env, pairs, optima, observation.

    Mirrors rl/dqn.py's _main so a pathway run and a per-cascade run see the
    same environment; anything that diverges here makes the two incomparable.
    """
    C = load_cascade(cascades, cid)
    task = make_task(C, "auto", kind, mode=mode or REWARDS["goal"], seed=seed, n_synth=n_synth,
                     expression=expr, n_goals=n_goals, goals_per_scenario=goals_per_scenario,
                     all_sinks=all_sinks, unwired_frac=unwired_frac)
    env, names, tr, te = task.env, task.names, task.train, task.test
    df = None
    if kind in ("drug", "agonist") and fingerprints:
        from reactome_graphs.drugs import fingerprints as fps
        df = fps(list(env.drugs.values()))
    optima = {p: optimum(env, *p) for p in set(tr) | set(te)}
    go = GraphObs(env, drug_features=df)
    return dict(cid=cid, name=C.graph.get("name", cid), task=task, env=env, names=names,
                train=tr, test=te, optima=optima, go=go, drug_features=df)


def zero_shot(model, spec: dict, seed: int = 0) -> dict:
    """Score `model` on a cascade it was never trained on, beside the trivial rungs.

    The model is rebound to this graph and evaluated with no gradient step, so
    `test_correct` here is transfer, not fit.
    """
    env, task, optima = spec["env"], spec["task"], spec["optima"]
    rebind(model, spec["go"])
    rows = ladder_run(task, trivial_policies(env, seed=seed, include_oracles=True), optima)
    a = evaluate(env, model, spec["test"], spec["names"], optima, task)
    rows["rl (dqn, zero-shot)"] = dict(correct=a["correct_rate"], optimal=a["optimal_rate"],
                                       regret=a["mean_regret"])
    return rows


def train_across(specs: list[dict], *, epochs: int = 1, steps: int = 4000, seed: int = 0,
                 arch: str = "towers", d: int = 32, log=print, **kw) -> tuple[object, list[dict]]:
    """Train one model over every cascade in `specs`, in turn, warm-started.

    Returns the model and a per-visit trace. The trace is the point: a model
    that scores well on the cascade it just saw and badly on the one before it
    has not learnt to route, it has fit the latest graph, and the cross-pathway
    claim does not survive that.
    """
    model, trace, rng = None, [], random.Random(seed)
    order = list(range(len(specs)))
    for ep in range(epochs):
        rng.shuffle(order)
        for k, i in enumerate(order):
            s = specs[i]
            if model is not None:
                check_width(model.go, s["go"])
                rebind(model, s["go"])
            t0 = time.time()
            model, curve = train(s["env"], s["train"], steps=steps, seed=seed, arch=arch, d=d,
                                 drug_features=s["drug_features"], q0=model, log=lambda *a: None, **kw)
            a = evaluate(s["env"], model, s["test"], s["names"], s["optima"], s["task"])
            trace.append(dict(epoch=ep, visit=k, cid=s["cid"], n_reactions=s["env"].n,
                              test_correct=a["correct_rate"], test_regret=a["mean_regret"],
                              seconds=round(time.time() - t0, 1)))
            log(f"  [{ep}.{k:02d}] {s['cid']:18} n={s['env'].n:4}  "
                f"correct {a['correct_rate']:.3f}  regret {a['mean_regret']:7.1f}  "
                f"{trace[-1]['seconds']:6.1f}s")
    return model, trace


def folds(cids, n_folds: int, n_test: int, n_train: int, split_seed: int = 0):
    """Deterministic disjoint train/test splits over cascade ids.

    The split seed is SEPARATE from the run seed on purpose: fold 2 must name
    the same held-out pathways at every seed, or the seeds stop being repeats of
    one measurement and become a different measurement each. Test blocks across
    folds are disjoint, so every cascade is held out at most once.
    """
    xs = sorted(cids)
    if n_folds * n_test > len(xs):
        raise ValueError(f"{n_folds} folds x {n_test} test cascades needs {n_folds * n_test}, "
                         f"but only {len(xs)} cascades were given")
    random.Random(split_seed).shuffle(xs)
    out = []
    for k in range(n_folds):
        test = xs[k * n_test:(k + 1) * n_test]
        held = set(test)
        train = [c for c in xs if c not in held][:n_train]
        if len(train) < n_train:
            raise ValueError(f"fold {k}: only {len(train)} cascades left to train on, wanted {n_train}")
        out.append((train, test))
    return out


def read_cascade_list(path: str) -> list[str]:
    """One cascade id per line; blank lines and # comments ignored."""
    with open(path) as fh:
        return [ln.split()[0] for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--train-cascades", nargs="+",
                    help="cascade ids to train on, in any order")
    ap.add_argument("--test-cascades", nargs="+",
                    help="cascade ids to score zero-shot; must not appear in --train-cascades")
    ap.add_argument("--cascade-list", default=None,
                    help="file of cascade ids, one per line, to split into folds with --fold")
    ap.add_argument("--fold", type=int, default=None,
                    help="which fold of --cascade-list to run (0-based); needs --cascade-list")
    ap.add_argument("--n-folds", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=4, help="held-out pathways per fold")
    ap.add_argument("--n-train", type=int, default=12, help="training pathways per fold")
    ap.add_argument("--min-train", type=int, default=8,
                    help="fail rather than report transfer from fewer training pathways than this")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="seeds the fold split only, never training; keep it fixed across --seed")
    ap.add_argument("--task", default="heldout",
                    help="the per-cascade task used while training; the held-out PATHWAY is the "
                         "axis under test, so this only says what varies within each training graph")
    ap.add_argument("--epochs", type=int, default=1, help="passes over the training cascades")
    ap.add_argument("--steps", type=int, default=4000, help="vector steps per cascade visit")
    ap.add_argument("--arch", default="towers", choices=["towers", "flat", "gcn", "gat", "rgcn"])
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--unwired-frac", type=float, default=1 / 3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.fold is not None:
        if not args.cascade_list:
            raise SystemExit("--fold needs --cascade-list")
        if args.train_cascades or args.test_cascades:
            raise SystemExit("--fold and explicit --train-cascades/--test-cascades are alternatives")
        fs = folds(read_cascade_list(args.cascade_list), args.n_folds, args.n_test,
                   args.n_train, args.split_seed)
        if not 0 <= args.fold < len(fs):
            raise SystemExit(f"--fold {args.fold} out of range for {len(fs)} folds")
        args.train_cascades, args.test_cascades = fs[args.fold]
        print(f"fold {args.fold} of {args.n_folds} (split-seed {args.split_seed}): "
              f"{len(args.train_cascades)} train, {len(args.test_cascades)} held out")
    if not args.train_cascades or not args.test_cascades:
        raise SystemExit("give --train-cascades and --test-cascades, or --cascade-list with --fold")

    overlap = set(args.train_cascades) & set(args.test_cascades)
    if overlap:
        raise SystemExit(f"--test-cascades must be unseen; these are in both: {sorted(overlap)}. "
                         "A test pathway that was trained on makes the whole measurement vacuous.")

    print(f"building {len(args.train_cascades)} train + {len(args.test_cascades)} test cascades")

    # A fold is hours of sequential training, so one unbuildable cascade must
    # not take the whole job down -- a per-cascade stage loses one run, a fold
    # loses everything. Skips are RECORDED, never silent: a fold that quietly
    # trained on 9 cascades instead of 12, or scored 3 held-out pathways instead
    # of 4, is not the run that was asked for and the output has to say so.
    skipped = {"train": [], "test": []}

    def build_all(cids, which):
        out = []
        for c in cids:
            try:
                out.append(build(args.cascades, c, args.task, args.seed,
                                 unwired_frac=args.unwired_frac))
            except Exception as e:                                  # noqa: BLE001
                skipped[which].append({"cid": c, "error": f"{type(e).__name__}: {e}"})
                print(f"  SKIP {which} {c}: {type(e).__name__}: {e}")
        return out

    tr_specs = build_all(args.train_cascades, "train")
    te_specs = build_all(args.test_cascades, "test")
    if not te_specs:
        raise SystemExit("no held-out cascade could be built: nothing to measure")
    if len(tr_specs) < args.min_train:
        raise SystemExit(f"only {len(tr_specs)} of {len(args.train_cascades)} training cascades "
                         f"built, below --min-train {args.min_train}: a model trained on that few "
                         "says little about transfer. Skipped: "
                         f"{[x['cid'] for x in skipped['train']]}")
    if skipped["train"] or skipped["test"]:
        print(f"  ({len(skipped['train'])} train + {len(skipped['test'])} test cascades skipped; "
              "recorded in the output json)")
    for s in tr_specs[1:] + te_specs:
        check_width(tr_specs[0]["go"], s["go"])
    print(f"feature width {tr_specs[0]['go'].n_features} on all "
          f"{len(tr_specs) + len(te_specs)} cascades\n")

    model, trace = train_across(tr_specs, epochs=args.epochs, steps=args.steps, seed=args.seed,
                                arch=args.arch, d=args.d)

    print("\nzero-shot on held-out pathways:")
    out = {}
    for s in te_specs:
        rows = zero_shot(model, s, seed=args.seed)
        out[s["cid"]] = rows
        best_triv = max((v["correct"] for k, v in rows.items()
                         if k in ("always_stop", "wild_type_path")), default=float("nan"))
        rl = rows["rl (dqn, zero-shot)"]["correct"]
        print(f"  {s['cid']:18} n={s['env'].n:4}  zero-shot {rl:.3f}  "
              f"best trivial {best_triv:.3f}  delta {rl - best_triv:+.3f}")

    if args.save:
        from .fingerprint import save_checkpoint
        save_checkpoint(args.save, model, model.go)
        print(f"\nsaved {args.save} (fingerprinted to the LAST graph it was rebound to; "
              "a pathway model is not tied to one graph, so that guard does not apply here)")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(dict(config=vars(args), trace=trace, zero_shot=out, skipped=skipped,
                           n_train_built=len(tr_specs), n_test_built=len(te_specs)), fh, indent=1)
        print(f"wrote {args.out}")
    return model, trace, out


if __name__ == "__main__":
    main()
