"""Pool the corpus ladder sweep into the tables `results.md` §3.2 reports.

One `rl/ladder.py` run writes one JSON per (task, cascade, seed). The sweep
writes hundreds into a single directory, and the question they answer -- how
the rungs compare, per task -- needs them pooled.

    PYTHONPATH=. uv run --no-sync python -m analysis.aggregate_corpus
    PYTHONPATH=. uv run --no-sync python -m analysis.aggregate_corpus --markdown
    PYTHONPATH=. uv run --no-sync python -m analysis.aggregate_corpus --by-cascade heldout

Four things it does that a plain mean over the files does not, each of them a
mistake that has already been made once:

**It groups by task.** The predecessor of this script pooled by cascade, so
seven tasks in one output directory collapsed to one arbitrary task per cell
and were reported as a clean result. Files carry the task in their name *and*
in `config.task`; this reads the config, because the name is not authoritative
(the pre-2026-12-30 files have no task prefix at all and still say
`task: heldout` inside).

**It drops runs with an empty test split.** A run whose task built no test
pairs still writes a JSON, with `reachable_frac: NaN` and every rate computed
over nothing. Three `reroute` runs on R-HSA-2151201:0 are in that state, as
were 18 runs of the 2026-12-31 dqn stage. Presence of the file is not evidence
of a result, so `n_test_pairs == 0` is excluded everywhere and counted in the
header.

**It reports macro and micro separately.** Macro (equal weight per run) is what
§3.2 quotes, because a corpus mean should not be decided by whichever cascade
builds the most pairs -- and one does: `cellline` draws most of its pairs from
a handful of wide cascades. Micro (pair-weighted) is printed beside it so the
gap is visible rather than a choice made silently.

**It says what is missing.** Given the sweep's manifest it names the
(task, cascade, seed) rows with no JSON, which is the difference between "this
task scored badly" and "this task did not run".
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

OUT = "results/rl_gnn/ladder_corpus"

# The order rl/ladder.py writes them in: trivial, oracle, learnt. Oracle rungs
# are reference lines, not competitors, and are marked with * wherever printed.
RUNGS = ["always_stop", "wild_type_path", "random_action", "random_legal (oracle)",
         "stop_or_wild_type (oracle)", "reachability (learnt)", "stepwise", "rl (dqn)", "oracle"]
# The model ladder (rl/ladder.py --encoders): the `stepwise` rung with a
# different encoder, named stepwise:<kind>. Which of these a run has depends on
# how it was submitted, so they are discovered from the files rather than
# assumed, and inserted after `stepwise` -- beside the control they differ from.
_KINDS = ["towers", "flat", "rgcn", "gat", "gcn"]
# Two supervision levels per encoder: reachability:<kind> is outcome-only
# (one label per scenario-goal pair, the deployment framing) and
# stepwise:<kind> is per-step hints (the expensive signal). Read
# probe_acc for the first and correct for the second.
MODEL_RUNGS = ([f"reachability:{k}" for k in _KINDS] + [f"stepwise:{k}" for k in _KINDS])


def rungs_present(runs: dict) -> list[str]:
    """RUNGS, with whichever model-ladder rungs actually appear, in a fixed order."""
    seen = {k for r in runs.values() for d in r for k in d["rows"]}
    extra = [k for k in MODEL_RUNGS if k in seen] + sorted(
        k for k in seen
        if (k.startswith("stepwise:") or k.startswith("reachability:")) and k not in MODEL_RUNGS)
    if not extra:
        return RUNGS
    i = RUNGS.index("stepwise") + 1
    return RUNGS[:i] + extra + RUNGS[i:]
# The tasks, in the order the paper lists them.
TASKS = ["heldout", "mutation", "cellline", "newgene", "drug", "agonist", "reroute"]


def load(out: str) -> tuple[dict, list, list]:
    """-> ({task: [run]}, skipped, unreadable). A run is the parsed JSON.

    `skipped` holds the (task, cascade, seed) of runs with an empty test
    split; they are dropped from every statistic below.
    """
    runs: dict[str, list] = defaultdict(list)
    skipped, bad = [], []
    for f in sorted(Path(out).glob("*.json")):
        if f.name.startswith("dqn_"):
            continue                                  # the dqn stage's own record
        try:
            d = json.load(open(f))
            c = d["config"]
            task, cid, seed = c["task"], c["cascade"], c["seed"]
        except (json.JSONDecodeError, KeyError) as e:
            bad.append((f.name, f"{type(e).__name__}"))
            continue
        if not d.get("n_test_pairs"):
            skipped.append((task, cid, seed))
            continue
        runs[task].append(d)
    return dict(runs), skipped, bad


def pending(out: str, manifest: str | None) -> list[tuple[str, str, str]]:
    """The manifest rows with no result JSON. [] if there is no manifest."""
    path = Path(manifest or Path(out) / "manifest.txt")
    if not path.exists():
        return []
    missing = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        task, cid, seed = line.split()
        if not (Path(out) / f"{task}_{cid}_s{seed}.json").exists():
            missing.append((task, cid, seed))
    return missing


def macro(runs: list, rung: str) -> list[float]:
    """`correct` for one rung, one value per run that has it."""
    if rung == "best trivial":
        return [d["best_trivial"] for d in runs]
    return [d["rows"][rung]["correct"] for d in runs if rung in d["rows"]]


def micro(runs: list, rung: str) -> float:
    """`correct` for one rung, weighted by each run's test pairs."""
    num = den = 0.0
    for d in runs:
        if rung == "best trivial":
            v = d["best_trivial"]
        elif rung in d["rows"]:
            v = d["rows"][rung]["correct"]
        else:
            continue
        num += v * d["n_test_pairs"]
        den += d["n_test_pairs"]
    return num / den if den else float("nan")


def headroom(d: dict) -> float:
    """1 - best_trivial: how much of the score a model could possibly add.

    A cell with little headroom cannot rank anything. On R-HSA-9730414/heldout
    the bar is 0.989, so every competent rung scores 0.989 and the comparison
    the ladder exists to make is unavailable there -- not because the models
    are equal but because the task is already solved by replaying the
    wild-type route.
    """
    return 1.0 - d["best_trivial"]


def captured(d: dict, rung: str) -> float | None:
    """Share of the available headroom a rung captured, in (-inf, 1].

    1.0 is the oracle, 0.0 is "no better than the best trivial policy", and
    negative is worse than doing the obvious thing. This is the comparable
    number across cascades; `correct` is not, because it is dominated by how
    high the bar already sits.
    """
    if rung not in d["rows"]:
        return None
    h = headroom(d)
    if h < 1e-9:
        return None                       # nothing to capture: cell is uninformative
    return (d["rows"][rung]["correct"] - d["best_trivial"]) / h


def fmt(vals: list[float]) -> str:
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{st.mean(vals):.3f} ± {st.pstdev(vals):.3f}"


def table(runs: dict, rungs: list[str], markdown: bool) -> str:
    """The per-task table: one row per task, one column per rung."""
    cols = ["best trivial"] + rungs
    head = ["task", "runs", "casc.", "pairs"] + [c.replace(" (oracle)", "*") for c in cols]
    rows = []
    for t in TASKS:
        r = runs.get(t, [])
        if not r:
            rows.append([f"`{t}`" if markdown else t, "--", "--", "--"] + ["--"] * len(cols))
            continue
        rows.append([f"`{t}`" if markdown else t,
                     str(len(r)),
                     str(len({d["config"]["cascade"] for d in r})),
                     f"{sum(d['n_test_pairs'] for d in r):,}"]
                    + [fmt(macro(r, c)) for c in cols])
    return render(head, rows, markdown)


def paired(runs_t: list[dict], a: str, b: str) -> tuple[list[float], list[float]]:
    """Scores of rungs `a` and `b` on the runs where BOTH were scored.

    Pairing matters: cascades differ in difficulty far more than models differ
    from each other, so an unpaired test across cascades is mostly measuring
    which cascades happened to land in each group.
    """
    xs, ys = [], []
    for d in runs_t:
        if a in d["rows"] and b in d["rows"]:
            xs.append(d["rows"][a]["correct"])
            ys.append(d["rows"][b]["correct"])
    return xs, ys


def wilcoxon(xs: list[float], ys: list[float]) -> dict:
    """Paired Wilcoxon signed-rank of `a` against `b`, two-sided.

    Signed-rank, not a t-test: these scores are bounded in [0, 1], pile up at
    the ceiling on easy cascades and are plainly not normal. Zero differences
    (both rungs scoring the same, which is common when both collapse to the
    wild-type route) are dropped by the default "wilcox" handling, so `n_eff`
    is reported -- a row with a great many ties has little evidence either way,
    whatever its p-value.
    """
    import numpy as np
    from scipy import stats
    d = np.array(xs) - np.array(ys)
    nz = d[d != 0]
    out = {"n": len(d), "n_eff": len(nz), "median_delta": float(np.median(d)) if len(d) else float("nan"),
           "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum())}
    if len(nz) < 6:          # too few non-tied pairs for the test to say anything
        out["p"] = float("nan")
        return out
    out["p"] = float(stats.wilcoxon(xs, ys, zero_method="wilcox", alternative="two-sided").pvalue)
    return out


def bh(ps: list[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg: which of these p-values survive at FDR `q`.

    The table runs one test per (task, rung) cell, so without correction a
    handful of "significant" results is the expected yield of noise alone.
    NaNs (too few non-tied pairs) never pass and do not count toward m.
    """
    idx = [i for i, x in enumerate(ps) if x == x]
    keep = [False] * len(ps)
    m = len(idx)
    if not m:
        return keep
    order = sorted(idx, key=lambda i: ps[i])
    crit = 0
    for rank, i in enumerate(order, start=1):
        if ps[i] <= q * rank / m:
            crit = rank
    for rank, i in enumerate(order, start=1):
        if rank <= crit:
            keep[i] = True
    return keep


def render(head: list[str], rows: list[list[str]], markdown: bool) -> str:
    if markdown:
        return "\n".join(["| " + " | ".join(head) + " |",
                          "|" + "---|" * len(head)]
                         + ["| " + " | ".join(r) + " |" for r in rows])
    w = [max(len(head[i]), *(len(r[i]) for r in rows)) if rows else len(head[i])
         for i in range(len(head))]
    line = "  ".join(h.ljust(w[i]) for i, h in enumerate(head))
    out = [line, "-" * len(line)]
    out += ["  ".join(r[i].ljust(w[i]) for i in range(len(head))) for r in rows]
    return "\n".join(out)


def by_cascade(runs: list, markdown: bool) -> str:
    """One task, one row per cascade: where a task's mean comes from."""
    per: dict[str, list] = defaultdict(list)
    for d in runs:
        per[d["config"]["cascade"]].append(d)
    head = ["cascade", "seeds", "pairs", "best trivial", "stepwise", "rl (dqn)"]
    rows = []
    for cid, ds in sorted(per.items(), key=lambda kv: -sum(d["n_test_pairs"] for d in kv[1])):
        rows.append([cid, str(len(ds)), f"{sum(d['n_test_pairs'] for d in ds):,}",
                     fmt(macro(ds, "best trivial")), fmt(macro(ds, "stepwise")),
                     fmt(macro(ds, "rl (dqn)"))])
    return render(head, rows, markdown)


def model_table(runs: dict, metric: str, prefix: str, markdown: bool, extra: list[str] = ()) -> str:
    """The model ladder as models x tasks: one row per encoder, one column per task.

    `metric` is "probe_acc" for the outcome-supervised rows (the deployment
    number: graph + perturbation -> is the target still reachable, no oracle in
    it) or "correct" for the hint-supervised ones (rollout score). `extra`
    names reference rows to print underneath, e.g. always_stop and rl (dqn).
    """
    keys = [k for k in MODEL_RUNGS if k.startswith(prefix)]
    seen = {k for r in runs.values() for d in r for k in d["rows"]}
    keys = [k for k in keys if k in seen] + [k for k in extra if k in seen]
    if not keys:
        return ""
    tasks = [t for t in TASKS if runs.get(t)]
    head = ["model"] + tasks
    rows = []
    for k in keys:
        cells = []
        for t in tasks:
            vals = [d["rows"][k][metric] for d in runs[t]
                    if k in d["rows"] and d["rows"][k].get(metric) is not None
                    and d["rows"][k][metric] == d["rows"][k][metric]]
            cells.append(fmt(vals))
        name = k.split(":", 1)[1] if ":" in k else k
        rows.append([f"`{name}`" if markdown else name] + cells)
    return render(head, rows, markdown)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=OUT, help=f"sweep output directory ({OUT})")
    p.add_argument("--manifest", default=None,
                   help="the sweep's manifest, for the missing-runs report "
                        "(default: <out>/manifest.txt)")
    p.add_argument("--markdown", action="store_true", help="tables as markdown, to paste into results.md")
    p.add_argument("--by-cascade", default=None, metavar="TASK",
                   help="also break one task down per cascade")
    p.add_argument("--models", action="store_true",
                   help="the model ladder as models x tasks (needs runs made with rl/ladder.py --encoders)")
    p.add_argument("--min-headroom", type=float, default=0.05, metavar="H",
                   help="drop cells with less than this much room above the trivial bar "
                        "from the normalised table (0.05)")
    p.add_argument("--stats", action="store_true",
                   help="paired Wilcoxon signed-rank of every rung against --against, "
                        "with Benjamini-Hochberg correction across the whole table")
    p.add_argument("--against", default="always_stop", metavar="RUNG",
                   help="the rung --stats tests against (always_stop)")
    p.add_argument("--fdr", type=float, default=0.05, metavar="Q",
                   help="false discovery rate for the Benjamini-Hochberg step (0.05)")
    p.add_argument("--normalised", action="store_true",
                   help="score the share of available headroom captured, and report how "
                        "discriminating each task is")
    p.add_argument("--micro", action="store_true",
                   help="also print the pair-weighted table (macro is the default, see the docstring)")
    a = p.parse_args(argv)

    runs, skipped, bad = load(a.out)
    if not runs:
        why = ""
        if bad:
            why = ("; " + ", ".join(f"{n} ({w})" for n, w in bad[:4])
                   + (f" and {len(bad) - 4} more" if len(bad) > 4 else "") + " could not be parsed")
        elif skipped:
            why = f"; {len(skipped)} run(s) are there but have an empty test split"
        raise SystemExit(f"no ladder results in {a.out} -- dqn_*.json are the training "
                         f"stage's records, not ladder runs{why}")
    n = sum(len(v) for v in runs.values())
    print(f"{a.out}: {n} scored runs over {len(runs)} task(s)\n")

    missing = pending(a.out, a.manifest)
    if missing or skipped or bad:
        print("NOT IN THE TABLES BELOW")
        if missing:
            per = defaultdict(int)
            for t, _, _ in missing:
                per[t] += 1
            print(f"  {len(missing)} manifest row(s) with no result: "
                  + ", ".join(f"{k} {v}" for k, v in sorted(per.items())))
            for t, cid, seed in missing[:6]:
                print(f"      {t} {cid} s{seed}")
            if len(missing) > 6:
                print(f"      ... and {len(missing) - 6} more")
        if skipped:
            per = defaultdict(int)
            for t, _, _ in skipped:
                per[t] += 1
            print(f"  {len(skipped)} run(s) with an empty test split, excluded: "
                  + ", ".join(f"{k} {v}" for k, v in sorted(per.items())))
        for name, why in bad:
            print(f"  unreadable: {name} ({why})")
        print()

    rungs = rungs_present(runs)
    print("correct rate, mean ± SD over runs (equal weight per run). * = oracle rung.")
    print(table(runs, rungs, a.markdown))

    if a.micro:
        print("\ncorrect rate, weighted by test pairs (micro). Differs from the above "
              "wherever one cascade dominates a task.")
        head = ["task", "pairs"] + [c.replace(" (oracle)", "*") for c in ["best trivial"] + rungs]
        rows = []
        for t in TASKS:
            r = runs.get(t, [])
            if not r:
                continue
            rows.append([f"`{t}`" if a.markdown else t, f"{sum(d['n_test_pairs'] for d in r):,}"]
                        + [f"{micro(r, c):.3f}" for c in ["best trivial"] + rungs])
        print(render(head, rows, a.markdown))

    # The two supervised rungs scored as classification, which is the
    # behaviour-cloning-drift comparison: hint accuracy against rollout score.
    print("\nprobe and hint accuracy, against the rollout scores above")
    head = ["task", "reach probe_acc", "stepwise hint_acc", "dqn optimal", "dqn regret"]
    rows = []
    for t in TASKS:
        r = runs.get(t, [])
        if not r:
            continue
        pa = [d["rows"]["reachability (learnt)"]["probe_acc"] for d in r
              if "reachability (learnt)" in d["rows"]
              and d["rows"]["reachability (learnt)"].get("probe_acc") ==
              d["rows"]["reachability (learnt)"].get("probe_acc")]
        ha = [d["rows"]["stepwise"]["hint_acc"] for d in r if "stepwise" in d["rows"]]
        op = [d["rows"]["rl (dqn)"]["optimal"] for d in r if "rl (dqn)" in d["rows"]]
        rg = [d["rows"]["rl (dqn)"]["regret"] for d in r if "rl (dqn)" in d["rows"]]
        rows.append([f"`{t}`" if a.markdown else t, fmt(pa), fmt(ha), fmt(op),
                     f"{st.mean(rg):.1f} ± {st.pstdev(rg):.1f}" if rg else "--"])
    print(render(head, rows, a.markdown))

    # The claim the ladder exists to test, per task: does the agent beat the
    # bar, and does it beat the ceiling that needs no search at all?
    print("\nruns where rl (dqn) beats best trivial, and where it beats the no-search ceiling")
    head = ["task", "beats best trivial", "beats stop_or_wild_type*"]
    rows = []
    for t in TASKS:
        r = [d for d in runs.get(t, []) if "rl (dqn)" in d["rows"]]
        if not r:
            continue
        bar = sum(1 for d in r if d["rows"]["rl (dqn)"]["correct"] > d["best_trivial"] + 1e-9)
        ceil = sum(1 for d in r if "stop_or_wild_type (oracle)" in d["rows"]
                   and d["rows"]["rl (dqn)"]["correct"]
                   > d["rows"]["stop_or_wild_type (oracle)"]["correct"] + 1e-9)
        rows.append([f"`{t}`" if a.markdown else t, f"{bar}/{len(r)}", f"{ceil}/{len(r)}"])
    print(render(head, rows, a.markdown))

    if a.models:
        t1 = model_table(runs, "probe_acc", "reachability:", a.markdown, ["reachability (learnt)"])
        t2 = model_table(runs, "correct", "stepwise:", a.markdown, ["stepwise", "rl (dqn)", "always_stop"])
        if not t1 and not t2:
            print("\nno model-ladder rungs in these runs; submit with "
                  "LADDER_ENCODERS=\"rgcn gat gcn\" (or rl/ladder.py --encoders)")
        if t1:
            print("\nMODEL LADDER, outcome supervision only -- held-out accuracy of "
                  "'is the target still reachable?'")
            print("the deployment framing: one label per (scenario, goal), no optimal path, "
                  "no oracle in the number")
            print(t1)
        if t2:
            print("\nMODEL LADDER, per-step hint supervision -- rollout `correct`")
            print("the expensive signal: the optimal action at every step. Reference rows below "
                  "the encoders.")
            print(t2)

    if a.normalised:
        rungs_n = [r for r in rungs_present(runs) if r not in ("always_stop", "wild_type_path", "oracle")]
        print("\nSHARE OF AVAILABLE HEADROOM CAPTURED: (correct - best_trivial) / (1 - best_trivial)")
        print("1.0 = oracle, 0.0 = no better than the best trivial policy, negative = worse than it.")
        print(f"Comparable across cascades, which `correct` is not. Cells with headroom < "
              f"{a.min_headroom} are dropped: dividing by a tiny headroom turns a rounding "
              "difference into a huge ratio, so those cells add variance and no information.")
        head = ["task", "cells used"] + [r.replace(" (oracle)", "*") for r in rungs_n]
        rows = []
        for t in TASKS:
            r = runs.get(t, [])
            if not r:
                continue
            usable = [d for d in r if headroom(d) >= a.min_headroom]
            cells = []
            for rung in rungs_n:
                v = [x for x in (captured(d, rung) for d in usable) if x is not None]
                cells.append(fmt(v))
            rows.append([f"`{t}`" if a.markdown else t, f"{len(usable)}/{len(r)}"] + cells)
        print(render(head, rows, a.markdown))

        print("\nHOW DISCRIMINATING IS EACH TASK? headroom = 1 - best_trivial, per run")
        head = ["task", "runs", "mean headroom", "runs with headroom < 0.05"]
        rows = []
        for t in TASKS:
            r = runs.get(t, [])
            if not r:
                continue
            hs = [headroom(d) for d in r]
            thin = sum(1 for h in hs if h < 0.05)
            rows.append([f"`{t}`" if a.markdown else t, str(len(r)),
                         fmt(hs), f"{thin}/{len(r)}"])
        print(render(head, rows, a.markdown))

    if a.stats:
        base = a.against
        print(f"\nPAIRED WILCOXON SIGNED-RANK vs `{base}`, per task, on `correct`")
        print("Paired across cascades: each pair is one run scored by both rungs. Two-sided.")
        print("n_eff drops tied pairs -- many ties means little evidence, whatever p says.")
        print(f"sig = survives Benjamini-Hochberg at FDR {a.fdr} across every cell of this table.")
        cells, ps = [], []
        for t in TASKS:
            r = runs.get(t, [])
            if not r:
                continue
            for rung in rungs_present(runs):
                if rung == base:
                    continue
                xs, ys = paired(r, rung, base)
                if not xs:
                    continue
                w = wilcoxon(xs, ys)
                cells.append((t, rung, w))
                ps.append(w["p"])
        keep = bh(ps, a.fdr)
        head = ["task", "rung", "n", "n_eff", "median delta", "W/L/T", "p", "sig"]
        rows = []
        for (t, rung, w), k in zip(cells, keep):
            pv = "n/a" if w["p"] != w["p"] else (f"{w['p']:.2e}" if w["p"] < 1e-3 else f"{w['p']:.3f}")
            rows.append([f"`{t}`" if a.markdown else t, rung, str(w["n"]), str(w["n_eff"]),
                         f"{w['median_delta']:+.3f}",
                         f"{w['wins']}/{w['losses']}/{w['ties']}", pv, "yes" if k else ""])
        print(render(head, rows, a.markdown))
        n_sig = sum(keep)
        print(f"\n{n_sig} of {len([x for x in ps if x == x])} testable cells survive correction "
              f"({len([x for x in ps if x != x])} untestable: under 6 non-tied pairs).")

    if a.by_cascade:
        if a.by_cascade not in runs:
            raise SystemExit(f"no runs for task {a.by_cascade!r}; have {sorted(runs)}")
        print(f"\n{a.by_cascade}, per cascade (widest first)")
        print(by_cascade(runs[a.by_cascade], a.markdown))


if __name__ == "__main__":
    main()
