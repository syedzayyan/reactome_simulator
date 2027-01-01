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

    print("correct rate, mean ± SD over runs (equal weight per run). * = oracle rung.")
    print(table(runs, RUNGS, a.markdown))

    if a.micro:
        print("\ncorrect rate, weighted by test pairs (micro). Differs from the above "
              "wherever one cascade dominates a task.")
        head = ["task", "pairs"] + [c.replace(" (oracle)", "*") for c in ["best trivial"] + RUNGS]
        rows = []
        for t in TASKS:
            r = runs.get(t, [])
            if not r:
                continue
            rows.append([f"`{t}`" if a.markdown else t, f"{sum(d['n_test_pairs'] for d in r):,}"]
                        + [f"{micro(r, c):.3f}" for c in ["best trivial"] + RUNGS])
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

    if a.by_cascade:
        if a.by_cascade not in runs:
            raise SystemExit(f"no runs for task {a.by_cascade!r}; have {sorted(runs)}")
        print(f"\n{a.by_cascade}, per cascade (widest first)")
        print(by_cascade(runs[a.by_cascade], a.markdown))


if __name__ == "__main__":
    main()
