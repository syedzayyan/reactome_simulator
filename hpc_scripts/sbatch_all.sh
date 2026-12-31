#!/bin/bash
#SBATCH --job-name=hpc
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#
# Every HPC job this repo runs, submitted with one command. Replaces
# hpc_scripts/sbatch_sim.sh and hpc_scripts/sbatch_ladder.sh, which were two
# scripts that built the same environment, needed the same corpus, and had to
# be remembered separately -- and on 2026-12-27 the second half was in fact
# forgotten: the ladder sweep ran while the `temporal` architectures appended
# to ARCHS the same day were never queued at all.
#
#   bash hpc_scripts/sbatch_all.sh            # everything
#   bash hpc_scripts/sbatch_all.sh sim        # the learned propagator only
#   bash hpc_scripts/sbatch_all.sh ladder     # the baseline ladder only
#   bash hpc_scripts/sbatch_all.sh train      # one stage
#
# Run it directly, not through sbatch: it submits the arrays itself with the
# right sizes and dependencies, then exits. SLURM re-runs this same file as
# each array task, which is how one file is both submitter and worker --
# $SLURM_ARRAY_TASK_ID is set in a task and empty in the submitter.
#
# THE STAGES
#   corpus        1 task    parse BioPAX -> data/cascades/ (only if absent)
#   dataset      16 tasks   sim Phase 1, (cascade, perturbation) -> labels
#   feasibility  16 tasks   sim Phase 0, the do-nothing baselines
#   train        81 tasks   sim Phases 2/3, after dataset
#   dqn          3/cascade  one DQN per (cascade, seed), saved as a checkpoint
#   ladder       3/cascade  every ladder rung scored, after dqn
#
# dataset and feasibility go at once (both only read data/); train waits on
# dataset with --dependency=afterok, so a failed dataset array cancels it
# rather than training on a half-written one. dqn and ladder chain the same
# way. All of them wait on corpus when corpus is part of the same submit.
#
# The two halves are INDEPENDENT once the corpus exists -- the sim grid and the
# ladder sweep share no file -- so `all` queues both at once and the scheduler
# interleaves them.
#
# One stage alone, or a smoke test before committing the queue:
#   bash hpc_scripts/sbatch_all.sh dataset
#   sbatch --array=0-0 hpc_scripts/sbatch_all.sh train
#
# SETTINGS, as environment variables. The two halves had a name collision when
# they were separate files and both called it EPOCHS -- 30 training epochs on
# one side, 25 stepwise-baseline epochs on the other -- so the ladder's are now
# LADDER_EPOCHS and LADDER_SEEDS. Setting EPOCHS here moves the sim grid only.
#   KINDS          scenario classes (default: ko gof inhibit agonise context)
#   EPOCHS         sim training epochs (15)
#   DATA           sim dataset dir (data/sim/full)
#   TRAIN_TIME     walltime for the sim train stage (48:00:00)
#   LIST           ladder cascade list (rl/ladder_cascades.txt)
#   LADDER_SEEDS   ladder seeds ("0 1 2")
#   LADDER_TASKS   ladder tasks (all seven; see the note by its default)
#   REUSE_MANIFEST 1 to reuse $OUT/manifest.txt instead of re-probing
#   DQN_TIME       walltime for the dqn stage (20:00:00)
#   LADDER_TIME    walltime for the ladder stage (20:00:00)
#   LADDER_GOALS_PER_SCENARIO  cap goals per scenario in every ladder run (unset)
#   LADDER_SKIP    task/cascade pairs to leave out of the manifest; see its default
#   LADDER_EPOCHS  ladder stepwise-baseline epochs (25)
#   STEPS          DQN steps per run (10000)
#   OUT            ladder output dir (results/rl_gnn/ladder_corpus)
#   SKIP_SYNC=1    do not touch .venv
#
# THE ENVIRONMENT -- you do not have to build it yourself. The submitter runs
# `uv sync --extra gnn` first if .venv is missing or has no torch, and it runs
# on the submit host, which is where there is network and where a 2 GB torch
# download belongs.
#
# It has to happen before the tasks because every stage runs `uv run
# --no-sync`, which does NOT create or update an environment: with no .venv a
# task runs against a bare interpreter and fails on `import networkx`.
# Dropping --no-sync would also work -- concurrent `uv run` is safe, uv locks
# the environment -- but it would have each task reach for the network from a
# compute node, and wait on the one unlucky task building torch while the
# walltime clock runs. Once, up front, is better.
#
# dataset, feasibility and corpus need only the base dependencies (networkx,
# numpy, pandas, openpyxl); train, dqn and ladder need torch. torch-geometric
# is NOT needed -- the relational layer in sim/model.py is hand-rolled over
# index_add_.
#
# THE CORPUS -- data/ is not in git, so a fresh clone has none of it. Either
# let the corpus stage parse it here, or send the two pickles from the machine
# that built them (28 MB; rebuilding instead would mean shipping the 2.1 GB
# data/biopax3 to produce the same 28 MB):
#
#   scripts/stage_data.sh user@cluster:/path/to/repo             # 28 MB
#   scripts/stage_data.sh --context user@cluster:/path/to/repo   # + HPA, 195 MB
#
# The HPA table is only needed for the `context` class. Without it, run with
#   KINDS="ko gof inhibit agonise" bash hpc_scripts/sbatch_all.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

self="hpc_scripts/sbatch_all.sh"

# ---- sim settings
N_SHARDS=16
N_TRAIN=81
KINDS=${KINDS:-"ko gof inhibit agonise context"}
# 15, not 30. At 30 the deep configurations ran past the ~20 h ceiling the
# queue actually enforces: on 2026-12-30, 17 of 81 tasks were killed mid-run,
# every recurrent:16 among them (epoch 14-18 of 30). It cost nothing, because
# test accuracy plateaus around epoch 12 and only wanders afterwards -- over
# all 81 runs the best epoch was 12-26 and the last epoch was usually below it.
# 15 epochs keeps the plateau, finishes every configuration inside ~10 h, and
# makes the runs epoch-matched, which the mixed 14-to-30 batch is not.
EPOCHS=${EPOCHS:-15}
DATA=${DATA:-data/sim/full}

# ---- ladder settings
CASCADES=${CASCADES:-data/cascades/cascades.pkl}
LIST=${LIST:-rl/ladder_cascades.txt}
# All seven tasks, not one. The ladder is a per-task benchmark and had only
# ever been run on heldout (+ reroute on TCR by hand), so five of the seven had
# no ladder evidence at all. TASK_KIND is still honoured as the default if it
# is set, so an old one-task invocation keeps working.
LADDER_TASKS=${LADDER_TASKS:-${TASK_KIND:-"heldout mutation cellline newgene drug agonist reroute"}}
LADDER_SEEDS=${LADDER_SEEDS:-"0 1 2"}
LADDER_EPOCHS=${LADDER_EPOCHS:-25}
# The ladder scores every (scenario, goal) pair, and the seven tasks build
# wildly different numbers on the same cascade: on SUMOylation (R-HSA-2990846:0,
# 88 goals) heldout makes 13,288 pairs and cellline makes 514,184. The largest
# run that has ever finished was heldout's 13,288, in under 12 h.
#
# MEASURED 2026-12-30, and it is not what it looks like: the cost is in
# building the scenarios, NOT in pairing them. make_task for cellline on
# SUMOylation did not return in 6 minutes even at goals_per_scenario=4, so
# --goals-per-scenario does NOT rescue these combinations and the submitter
# cannot afford to build one just to measure it. Set this to cap every run
# uniformly if the big cellline tasks overrun; empty means no cap, which is
# what every result so far used.
LADDER_GOALS_PER_SCENARIO=${LADDER_GOALS_PER_SCENARIO:-}

# (task, cascade) pairs left out of the manifest, space separated, each
# "task/cascade" -- the cascade id may itself contain a colon, so the separator
# is a slash and only the first one is significant.
#
# cellline/R-HSA-2990846:0 (SUMOylation) is here because it does not fit and is
# not worth making fit. Measured 2026-12-31: its three seeds were the only tasks
# of the 462 killed at the 20 h wall, while the largest run that DID finish on
# that cascade (agonist) took 7.7 h over 51,920 pairs; cellline there is roughly
# ten times that, so it needs ~80 h against a ceiling of 20. Nor would the number
# say anything -- every other task on this cascade scores 0.97-1.00 against an
# always-STOP base rate of 0.04, because SUMOylation is wide and shallow and its
# target is essentially never unreachable. It would also swamp the aggregate:
# cellline already draws 75% of its 209,769 pairs from 6 of 23 cascades, and this
# one alone would be ~71% of every micro-averaged cellline figure.
#
# This is a list and not a size rule on purpose. No cheap structural measure
# separates it: R-HSA-9730414 has reactions x proteins of 20,881 against this
# cascade's 22,477 and finished normally. Deciding by size would need the pair
# count, and getting that means building the task, which is the thing that is
# too slow to do in a probe. Set LADDER_SKIP= to run everything.
LADDER_SKIP=${LADDER_SKIP-"cellline/R-HSA-2990846:0"}
STEPS=${STEPS:-10000}
OUT=${OUT:-results/rl_gnn/ladder_corpus}

SIM_STAGES="corpus dataset feasibility train"
LADDER_STAGES="dqn ladder"

# read_list <array name> -- the cascade ids in $LIST, one per line. A line may
# carry a trailing "# 47 rx  name" comment, so only the first field is the id.
read_list() {
    local __name=$1 line id
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%%#*}
        id=$(echo "$line" | tr -d '[:space:]')
        [ -n "$id" ] && eval "$__name+=(\"\$id\")"
    done < "$LIST"
}

# ---------------------------------------------------------------- submitter
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    want=${1:-all}
    mkdir -p logs

    case "$want" in
        all)    do_sim=1; do_ladder=1 ;;
        sim)    do_sim=1; do_ladder=0 ;;
        ladder) do_sim=0; do_ladder=1 ;;
        corpus|dataset|feasibility|train) do_sim=1; do_ladder=0 ;;
        dqn)    do_sim=0; do_ladder=1 ;;
        *) echo "usage: bash $self [all|sim|ladder|$(echo $SIM_STAGES | tr ' ' '|')|dqn]" >&2
           exit 2 ;;
    esac
    # `ladder` names both a stage and the pair of stages. Alone it means the
    # pair, which is what you want 99 times out of 100; LADDER_ONLY=1 scores
    # the rungs against checkpoints that are already on disk.
    [ "$want" = ladder ] && [ "${LADDER_ONLY:-0}" = 1 ] && want=ladder_stage

    # Build the environment here, on the submit host, before any task needs it.
    if [ "${SKIP_SYNC:-0}" != "1" ]; then
        if [ ! -d .venv ]; then
            echo "no .venv -- building it (uv sync --extra gnn); the tasks run --no-sync and cannot"
            uv sync --extra gnn
        elif ! uv run --no-sync python -c "import torch" >/dev/null 2>&1; then
            echo ".venv has no torch, which the train/dqn/ladder stages need -- uv sync --extra gnn"
            uv sync --extra gnn
        fi
    fi

    submit() {                                   # submit <stage> <array> [dep] [deptype]
        local stage=$1 array=$2 dep=${3:-} deptype=${4:-afterok}
        local args=(--job-name "$stage" --array "$array" --export ALL)
        # afterok on an ARRAY job waits for every task of it to exit 0, and
        # SLURM marks the whole dependent job DependencyNeverSatisfied the
        # moment one of them does not. For two arrays of the same length whose
        # index means the same thing in both -- dqn and ladder, which share a
        # manifest line per index -- aftercorr is what is wanted instead: task
        # N waits for task N alone. One bad cascade then costs its own ladder
        # task, not all 462, and scoring starts as training finishes rather
        # than after the last one.
        [ -n "$dep" ] && args+=(--dependency "$deptype:$dep")
        case "$stage" in
            # The parse is one long serial job, not a sharded one, and wants
            # memory rather than cores; the header is sized for training.
            corpus) args+=(--time 08:00:00 --cpus-per-task 2 --mem 96G) ;;
            # Training cost scales with message-passing depth. But note:
            # asking for 48 h does NOT get 48 h here. In the 2026-12-30 batch
            # every killed task died between 19.1 and 20.2 h and the longest
            # survivor ran 19.7 h, so something upstream of this script -- a
            # partition or QOS limit -- caps these around 20 h whatever is
            # requested. The request is left at 48 h because it costs nothing
            # and would be honoured on a queue without the cap; EPOCHS is what
            # was cut to fit (see its default below).
            train)  args+=(--time "${TRAIN_TIME:-48:00:00}") ;;
            # 24 h was requested before and is above the ~20 h the queue
            # actually grants, so it only ever meant "killed at 20 h". Asking
            # for 20 h is the same compute and schedules honestly.
            dqn)    args+=(--time "${DQN_TIME:-20:00:00}") ;;
            # Scoring is cheaper than training -- it fits only the stepwise
            # rung and replays the rest -- but 12 h was sized on heldout alone.
            # cellline and mutation build far bigger tasks on the same
            # cascades (8,981 and 2,160 pairs against heldout's 259 on
            # R-HSA-1433557:0 and R-HSA-201556), so the ladder stage now asks
            # for the same ceiling as dqn rather than a quarter of it.
            ladder) args+=(--time "${LADDER_TIME:-20:00:00}") ;;
        esac
        # Sim settings go as arguments after the script name, which sbatch
        # forwards verbatim. They must NOT go through --export as VAR=value:
        # SLURM splits that on commas, so a multi-word KINDS arrives as
        # KINDS=ko plus stray names. The ladder stages take theirs from the
        # environment instead, which `--export ALL` passes through whole; both
        # forms are as they were proven on the cluster, so neither changed here.
        case "$stage" in
            dqn|ladder) sbatch --parsable "${args[@]}" "$self" "$stage" ;;
            *)          sbatch --parsable "${args[@]}" "$self" "$stage" "$KINDS" "$EPOCHS" "$DATA" ;;
        esac
    }

    # ---- preconditions -------------------------------------------------
    # EVERY data file the chosen classes need, in dependency order. This table
    # is the whole list: it was assembled by tracing what each scenario class
    # actually opens, after four submits each died on a different missing file
    # that was checked in the wrong place or not at all.
    #
    #   file | classes needing it | how to get it | needs the corpus first
    #
    # "needs the corpus first" marks a file DERIVED from the parse -- keyed on
    # genes or reactions that do not exist until cascades.pkl does. Those cannot
    # be built on a bare clone, so the parse is submitted alone and the rest
    # waits for a second run of this script.
    #
    # The GtoPdb files CANNOT be fetched: since 2026-11-20 every GtoPdb download
    # needs a GTP-API-Key header, and they are not committed either. They have to
    # be copied from a machine that has them (scripts/stage_data.sh gtopdb), so
    # the command below will fail and say so rather than silently fix anything.
    #
    # Not listed, deliberately: data/chembl/activities.csv is read by
    # rl/link_prior.py, not by any stage here, and data/top_level_pathways.json
    # and data/reactome_reaction_info.json are caches their callers refetch.
    REQUIREMENTS="\
data/gtopdb/interactions.csv|inhibit agonise|scripts/download_data.sh gtopdb|no
data/gtopdb/ligands.csv|inhibit agonise|scripts/download_data.sh gtopdb|no
data/biopax3/R-HSA-1643685.xml|gof|scripts/download_data.sh biopax3|no
data/cascades/cascades_disease.pkl|gof|uv run --no-sync python -m reactome_graphs.disease_corpus|yes
data/hpa/rna_celline_cascade_genes.tsv|context|scripts/download_data.sh hpa|yes"

    # The ladder used to need only the corpus. Running all seven tasks changes
    # that: drug and agonist read GtoPdb, cellline reads the HPA table. Same
    # table shape as REQUIREMENTS, keyed on task names instead of classes.
    LADDER_REQUIREMENTS="\
data/gtopdb/interactions.csv|drug agonist|scripts/download_data.sh gtopdb|no
data/gtopdb/ligands.csv|drug agonist|scripts/download_data.sh gtopdb|no
data/hpa/rna_celline_cascade_genes.tsv|cellline|scripts/download_data.sh hpa|yes"

    # $WANTED is whichever list the table in hand is keyed on -- KINDS for the
    # sim classes, LADDER_TASKS for the ladder tasks -- so one checker serves
    # both. $WANTED_NAME is only used to print a correct skip hint.
    WANTED=$KINDS; WANTED_NAME=KINDS
    needs_class() {           # is any of $1 (space separated) in $WANTED?
        local c
        for c in $1; do
            case " $WANTED " in *" $c "*) return 0 ;; esac
        done
        return 1
    }
    skip_hint() {             # $WANTED without the entries in $1
        local keep="" k drop=" $1 "
        for k in $WANTED; do
            case "$drop" in *" $k "*) ;; *) keep="$keep $k" ;; esac
        done
        echo "$WANTED_NAME=\"${keep# }\""
    }

    CORPUS=data/cascades/cascades.pkl
    need_corpus=0; [ -f "$CORPUS" ] || need_corpus=1

    missing_now=""      # buildable here
    missing_later=""    # derived; needs the parse first
    collect_missing() {                     # collect_missing <table>
        while IFS='|' read -r file classes how derived; do
            [ -n "$file" ] || continue
            needs_class "$classes" || continue
            [ -f "$file" ] && continue
            case "$missing_now$missing_later" in *"$file|"*) continue ;; esac
            if [ "$derived" = yes ] && [ "$need_corpus" = 1 ]; then
                missing_later="$missing_later$file|$classes|$how
"
            else
                missing_now="$missing_now$file|$classes|$how
"
            fi
        done <<EOF
$1
EOF
    }
    if [ "$do_sim" = 1 ]; then
        WANTED=$KINDS; WANTED_NAME=KINDS
        collect_missing "$REQUIREMENTS"
    fi
    if [ "$do_ladder" = 1 ]; then
        WANTED=$LADDER_TASKS; WANTED_NAME=LADDER_TASKS
        collect_missing "$LADDER_REQUIREMENTS"
    fi

    if [ "$need_corpus" = 1 ]; then
        # Prints how many pathway exports are missing, or nothing if the check
        # itself fails. Anything but a clean "0" means fetch: fetching what is
        # already there is free (fetch_biopax skips cached files), while skipping
        # what is absent costs a queue wait and a failed job.
        n_missing=$(uv run --no-sync python -c "
from pathlib import Path
from reactome_graphs.cascades import top_level_pathways, DISEASE
ids = [p['stId'] for p in top_level_pathways('data/top_level_pathways.json')]
if DISEASE not in ids:
    ids.append(DISEASE)
print(sum(not (Path('data/biopax3')/f'{i}.xml').exists() for i in ids))
" 2>/dev/null | tail -1)
        case "$n_missing" in
            0) echo "all pathway exports already present" ;;
            ''|*[!0-9]*) echo "cannot tell which exports are present -- fetching to be sure"
                         scripts/download_data.sh biopax3 ;;
            *) echo "$n_missing pathway exports missing -- fetching them here"
               scripts/download_data.sh biopax3 ;;
        esac
    fi

    # Everything that can be got now, got now: the submit host has the network a
    # compute node may not, and a job that waits in a queue to discover a missing
    # file has wasted the wait.
    if [ -n "$missing_now" ]; then
        printf '%s' "$missing_now" | while IFS='|' read -r file classes how; do
            [ -n "$file" ] && echo "missing $file (needed by: $classes)"
        done
        printf '%s' "$missing_now" | {
            while IFS='|' read -r file classes how; do
                [ -n "$file" ] || continue
                [ -f "$file" ] && continue      # an earlier command may have got it
                echo "==> $how"
                eval "$how" || true
                if [ ! -f "$file" ]; then
                    cat >&2 <<EOF

$file is still not there, so nothing was queued: the $classes
class would fail inside the job. Look at the output above, then either:

  $how
  $(skip_hint "$classes") bash $self
EOF
                    exit 1
                fi
            done
        } || exit 1
    fi

    # ---- the ladder's cascade list -------------------------------------
    # Needs the corpus to validate against, so on a bare clone it waits for the
    # parse along with everything else derived.
    n_ladder=0
    if [ "$do_ladder" = 1 ] && [ "$need_corpus" = 0 ]; then
        # The cascade list is a committed, explicit file so a sweep is
        # reproducible and so a cascade that turns out to be unusable can simply
        # be deleted from it. Built once if absent, from the parse's own summary.
        if [ ! -f "$LIST" ]; then
            echo "no $LIST -- choosing cascades from data/cascades/cascades.csv"
            uv run --no-sync python -c "
import csv, sys
rows = [r for r in csv.DictReader(open('data/cascades/cascades.csv'))]
# 20-150 reactions: under 20 the ladder's rungs collapse onto each other
# (too few decisions to separate them), over 150 a DQN run will not finish in
# the walltime. Spread evenly over that range by size rather than taking the
# biggest, so the sweep says something about small cascades too.
ok = sorted((r for r in rows if 20 <= int(r['reactions']) <= 150),
            key=lambda r: int(r['reactions']))
n = min(24, len(ok))
pick = [ok[round(i * (len(ok) - 1) / max(n - 1, 1))] for i in range(n)]
seen, out = set(), []
for r in pick:
    if r['id'] not in seen:
        seen.add(r['id']); out.append(r)
sys.stderr.write(f'{len(out)} cascades, {out[0][\"reactions\"]}-{out[-1][\"reactions\"]} reactions\n')
print('\n'.join(f'{r[\"id\"]}' for r in out))
" > "$LIST"
        fi

        IDS=(); read_list IDS
        n_cas=${#IDS[@]}
        [ "$n_cas" -gt 0 ] || { echo "$LIST is empty" >&2; exit 1; }

        # The list is built from one machine's corpus, and the cluster may hold a
        # different Reactome release with different cascade ids. Checking here
        # costs one pickle load; not checking costs a queue wait and a task that
        # dies in load_cascade with a bare StopIteration.
        printf '%s\n' "${IDS[@]}" | uv run --no-sync python -c "
import pickle, sys
want = [l.strip() for l in sys.stdin if l.strip()]
have = {C.graph['id'] for C in pickle.load(open('$CASCADES', 'rb'))}
missing = [w for w in want if w not in have]
if missing:
    sys.exit(f'{len(missing)} of {len(want)} cascades in $LIST are not in $CASCADES, '
             f'e.g. {missing[:3]}.\nThis corpus holds {len(have)} cascades -- a different '
             'Reactome release names them differently.\nDelete $LIST and re-run to rebuild '
             'it from this machine\'s own data/cascades/cascades.csv.')
print(f'all {len(want)} cascades present in a corpus of {len(have)}')
"
        # ---- the manifest -------------------------------------------
        # The (task, cascade) grid is NOT rectangular, so the array index
        # cannot be arithmetic on it the way it was for one task. agonist
        # needs activating ligands and roughly half the corpus has none
        # (_agonist_task raises); a naive 7 x N x S array would queue
        # hundreds of tasks that die on arrival.
        #
        # So the submitter probes make_task once per (task, cascade) and
        # writes one line per runnable (task, cascade, seed). The array is
        # exactly as long as that file, and the worker reads its own line.
        # The probe costs a few seconds per cascade and needs no GPU.
        #
        # It is also the run's provenance: results/ is gitignored and
        # nothing recorded which runs produced which numbers.
        mkdir -p "$OUT"
        MANIFEST=${MANIFEST:-$OUT/manifest.txt}
        if [ "${REUSE_MANIFEST:-0}" = 1 ] && [ -s "$MANIFEST" ]; then
            echo "reusing $MANIFEST ($(grep -c . "$MANIFEST") tasks)"
        else
            echo "probing $n_cas cascades x $(echo "$LADDER_TASKS" | wc -w | tr -d ' ') tasks for runnable combinations"
            uv run --no-sync python - "$CASCADES" "$LIST" "$LADDER_TASKS" "$LADDER_SEEDS" "${LADDER_SKIP:-}" \
                > "$MANIFEST.partial" <<'PYEOF' || { echo "probe failed; $MANIFEST not written" >&2; exit 1; }
import sys, warnings
warnings.filterwarnings("ignore")
cascades, listfile, tasks, seeds, skip = sys.argv[1:6]
tasks, seeds = tasks.split(), seeds.split()

# LADDER_SKIP: "task/cascade" pairs, split on the FIRST slash only, because a
# cascade id may contain a colon but never a slash.
skipped = set()
for item in skip.split():
    t, _, cid = item.partition("/")
    if not cid:
        sys.exit(f"LADDER_SKIP entry {item!r} is not task/cascade")
    skipped.add((t, cid))
if skipped:
    print(f"skipping {len(skipped)} (task, cascade) pair(s) from LADDER_SKIP: "
          + ", ".join(f"{t}/{c}" for t, c in sorted(skipped)), file=sys.stderr)

import pickle

have = {C.graph["id"]: C for C in pickle.load(open(cascades, "rb"))}
ids = []
for line in open(listfile):
    cid = line.split("#")[0].strip()
    if cid:
        ids.append(cid)

# Feasibility is decided STRUCTURALLY, never by building the task. Calling
# make_task here was the obvious implementation and it is far too slow: on
# the widest cascades a single cellline build runs for many minutes, which
# is not something to do 150 times on a login node.
#
# Two tasks can be impossible, both for want of a ligand: _agonist_task
# raises with no activator, _drug_task with no inhibitor. Everything else is
# built from the cascade's own genes and always has scenarios. If some other
# combination turns out to be impossible, its own job fails and says so --
# one failed task, not a wrong manifest.
def runnable(C, task):
    if task == "agonist":
        from reactome_graphs.drugs import load_activators
        n = len(load_activators(C))
        return n > 0, f"{n} activators"
    if task == "drug":
        from reactome_graphs.drugs import load_inhibitors
        n = len(load_inhibitors(C))
        return n > 0, f"{n} inhibitors"
    return True, ""

n_ok = n_skip = 0
for cid in ids:
    C = have.get(cid)
    if C is None:
        print(f"  {cid}: not in this corpus, skipped", file=sys.stderr)
        continue
    row = []
    for task in tasks:
        if (task, cid) in skipped:
            ok, why = False, "LADDER_SKIP"
        else:
            try:
                ok, why = runnable(C, task)
            except Exception as e:
                ok, why = False, f"{type(e).__name__}"
        if ok:
            for s in seeds:
                print(f"{task} {cid} {s}")
            n_ok += 1
            row.append(task)
        else:
            n_skip += 1
            row.append(f"{task}:SKIP({why})")
    print(f"  {cid:<20} " + "  ".join(row), file=sys.stderr)
print(f"{n_ok} runnable (task, cascade) pairs, {n_skip} not applicable", file=sys.stderr)
PYEOF
            mv "$MANIFEST.partial" "$MANIFEST"
        fi
        n_ladder=$(grep -c . "$MANIFEST")
        [ "$n_ladder" -gt 0 ] || { echo "$MANIFEST is empty -- nothing to run" >&2; exit 1; }
        echo "$n_ladder ladder tasks per stage (from $MANIFEST)"
    fi

    # ---- derived files on a bare clone ---------------------------------
    # The parse has to run before they exist, so it goes alone and the rest
    # waits for a second run of this script.
    if [ "$need_corpus" = 1 ] && [ "$want" != corpus ]; then
        corpus_id=$(submit corpus 0-0)
        cat <<EOF
submitted
  corpus       $corpus_id   (1 task, the parse)
EOF
        echo
        echo "Nothing else is queued yet. These need the parse before they exist:"
        printf '  %-42s (%s)\n' "$CORPUS" "every stage"
        [ "$do_ladder" = 1 ] && printf '  %-42s (%s)\n' "$LIST" "ladder, validated against the corpus"
        printf '%s' "$missing_later" | while IFS='|' read -r file classes how; do
            [ -n "$file" ] && printf '  %-42s (%s)\n' "$file" "$classes"
        done
        cat <<EOF

When that job completes, run the same command again -- it will build them and
queue the rest:

  bash $self $want
EOF
        exit 0
    fi

    sim_lines=""
    ladder_lines=""

    queue_sim() {                                # queue_sim [dep]
        local dep=${1:-} data_id feas_id train_id
        data_id=$(submit dataset "0-$((N_SHARDS - 1))" "$dep")
        feas_id=$(submit feasibility "0-$((N_SHARDS - 1))" "$dep")
        train_id=$(submit train "0-$((N_TRAIN - 1))" "$data_id")
        sim_lines="  dataset      $data_id   ($N_SHARDS tasks${dep:+, after corpus})
  feasibility  $feas_id   ($N_SHARDS tasks${dep:+, after corpus})
  train        $train_id   ($N_TRAIN tasks, after dataset)
"
    }

    queue_ladder() {                             # queue_ladder [dep]
        local dep=${1:-} dqn_id lad_id
        dqn_id=$(submit dqn "0-$((n_ladder - 1))" "$dep")
        lad_id=$(submit ladder "0-$((n_ladder - 1))" "$dqn_id" aftercorr)
        ladder_lines="  dqn          $dqn_id   ($n_ladder tasks${dep:+, after corpus})
  ladder       $lad_id   ($n_ladder tasks, each after its own dqn task)
"
    }

    case "$want" in
        corpus)       sim_lines="  corpus       $(submit corpus 0-0)   (1 task, the parse)
" ;;
        dataset)      sim_lines="  dataset      $(submit dataset "0-$((N_SHARDS - 1))")   ($N_SHARDS tasks)
" ;;
        feasibility)  sim_lines="  feasibility  $(submit feasibility "0-$((N_SHARDS - 1))")   ($N_SHARDS tasks)
" ;;
        train)        sim_lines="  train        $(submit train "0-$((N_TRAIN - 1))")   ($N_TRAIN tasks)
" ;;
        dqn)          ladder_lines="  dqn          $(submit dqn "0-$((n_ladder - 1))")   ($n_ladder tasks)
" ;;
        ladder_stage) ladder_lines="  ladder       $(submit ladder "0-$((n_ladder - 1))")   ($n_ladder tasks, scoring existing checkpoints)
" ;;
        sim)          queue_sim ;;
        ladder)       queue_ladder ;;
        all)          queue_sim; queue_ladder ;;
    esac

    printf 'submitted\n%s%s' "$sim_lines" "$ladder_lines"
    echo
    echo "when they finish:"
    [ -n "$sim_lines" ] && cat <<EOF
  PYTHONPATH=. uv run --no-sync python -m sim.feasibility --merge results/sim_feasibility
  PYTHONPATH=. uv run --no-sync python -m sim.train --summarise results/sim
EOF
    [ -n "$ladder_lines" ] && cat <<EOF
  PYTHONPATH=. uv run --no-sync python results/rl_gnn/ladder/aggregate_corpus.py '$OUT/*.json'
EOF
    exit 0
fi

# -------------------------------------------------------------------- worker
TASK=${SLURM_ARRAY_TASK_ID}
STAGE=${1:?no stage argument -- submit with: bash hpc_scripts/sbatch_all.sh}
export PYTHONPATH=.

if [ ! -d .venv ]; then
    echo "no .venv -- 'uv run --no-sync' will not create one. Run 'uv sync --extra gnn'" >&2
    exit 1
fi

echo "stage=$STAGE task=$TASK of ${SLURM_ARRAY_TASK_COUNT:-?}"

case "$STAGE" in
corpus|dataset|feasibility|train)
    # The sim stages take their settings positionally; see submit().
    KINDS=${2:-$KINDS}
    EPOCHS=${3:-$EPOCHS}
    DATA=${4:-$DATA}
    ;;
esac

case "$STAGE" in
corpus)
    # Parse BioPAX into data/cascades/. Writes cascades.pkl, cascades_disease.pkl,
    # reaction_graph.pkl and cascades.csv. Everything else here depends on it.
    mkdir -p data/cascades
    rel=$(cat data/biopax3/RELEASE 2>/dev/null || echo "unrecorded")
    echo "parsing Reactome release $rel from data/biopax3"
    # Fail here rather than 28 pathways in: the parse opens these paths directly
    # and a compute node may have no network to fetch a missing one. The Disease
    # export is required too when `gof` is in KINDS, because this stage goes on
    # to overlay it -- checking it only after the parse would waste the parse.
    NEED_DISEASE=0
    case " $KINDS " in *" gof "*) NEED_DISEASE=1 ;; esac
    NEED_DISEASE=$NEED_DISEASE uv run --no-sync python -c "
import os, sys
from pathlib import Path
from reactome_graphs.cascades import top_level_pathways, DISEASE
ids = [p['stId'] for p in top_level_pathways('data/top_level_pathways.json')
       if p['stId'] != DISEASE]
if os.environ.get('NEED_DISEASE') == '1':
    ids.append(DISEASE)
missing = [i for i in ids if not (Path('data/biopax3')/f'{i}.xml').exists()]
if missing:
    sys.exit(f'{len(missing)} of {len(ids)} pathway exports missing, e.g. {missing[:3]}.\\n'
             'Fetch them on the submit host:  scripts/download_data.sh biopax3')
print(f'all {len(ids)} pathway exports present')
"
    uv run --no-sync python -m reactome_graphs.cascades data/biopax3 --out data/cascades

    # cascades.pkl alone is not the whole corpus: the `gof` class reads
    # variant_of edges, which only exist once the Disease pathway is overlaid.
    # The parse above excludes Disease deliberately, so this second pass builds
    # cascades_disease.pkl from its output. Without it the dataset stage would
    # fail on load_disease, after this job had already succeeded.
    case " $KINDS " in *" gof "*)
        echo "overlaying the Disease pathway"
        if [ ! -f data/reactome_reaction_info.json ]; then
            echo "  no reaction-info cache; it will be fetched, which needs network"
        fi
        uv run --no-sync python -m reactome_graphs.disease_corpus
        ;;
    esac
    # The HPA cell-line table is a subset keyed on the cascade genes, so it can
    # only be built once the parse above exists. Needed by the `context` class.
    case " $KINDS " in *" context "*)
        if [ ! -f data/hpa/rna_celline_cascade_genes.tsv ]; then
            echo "KINDS includes context but the HPA table is missing."
            echo "It needs network, which a compute node may not have. On the submit host:"
            echo "    scripts/download_data.sh hpa"
            echo "Or drop context: KINDS=\"ko gof inhibit agonise\""
            exit 1
        fi ;;
    esac
    ;;

dataset)
    mkdir -p "$DATA"
    # Each task writes one .npz per cascade, named by the pathway's stable id,
    # so shards cannot collide and nothing has to be merged afterwards.
    uv run --no-sync python -m sim.dataset \
        --kinds $KINDS \
        --shard "$TASK" --n-shards "${SLURM_ARRAY_TASK_COUNT:-$N_SHARDS}" \
        --out "$DATA"
    ;;

feasibility)
    mkdir -p results/sim_feasibility
    uv run --no-sync python -m sim.feasibility \
        --kinds $KINDS \
        --shard "$TASK" --n-shards "${SLURM_ARRAY_TASK_COUNT:-$N_SHARDS}" \
        --out "results/sim_feasibility/shard_${TASK}.csv"
    ;;

train)
    mkdir -p results/sim
    # 9 architectures x 3 splits x 3 seeds. Depth is compared at matched hops:
    # a fixed stack sees as many hops as it has layers, while the weight-tied
    # recurrent form buys depth for no extra parameters, which is the shape a
    # fixpoint computation wants. The parameter counts differ by design.
    # APPEND ONLY. The task id encodes the architecture, so inserting one here
    # would silently rename every result after it: results/sim/*.json from the
    # 2026-12-26 batch were produced by indices 0-62 of this exact order.
    ARCHS=(fixed:2 fixed:4 fixed:8 recurrent:2 recurrent:4 recurrent:8 recurrent:16
           temporal:8 temporal:16)
    SPLITS=(cascade gene target)
    SEEDS=(0 1 2)
    n_seed=${#SEEDS[@]}
    n_split=${#SPLITS[@]}

    seed=${SEEDS[$(( TASK % n_seed ))]}
    split=${SPLITS[$(( (TASK / n_seed) % n_split ))]}
    arch=${ARCHS[$(( TASK / (n_seed * n_split) ))]}
    mode=${arch%%:*}
    depth=${arch##*:}

    # `temporal` and `recurrent` are the same weight-tied layer iterated the
    # same number of times; only the readout differs, so they share --n-steps.
    if [ "$mode" = "fixed" ]; then
        depth_args=(--mode fixed --n-layers "$depth")
    else
        depth_args=(--mode "$mode" --n-steps "$depth")
    fi

    name="${mode}${depth}_${split}_s${seed}"
    echo "  -> $name"
    uv run --no-sync python -m sim.train \
        --data "$DATA" --split "$split" "${depth_args[@]}" \
        --epochs "$EPOCHS" --seed "$seed" \
        --out "results/sim/${name}.json"
    ;;

dqn|ladder)
    # The ladder stages take their settings from the environment; see submit().
    #
    # THE TARGET. There is no "the" target outside TCR: `Released NF-kB complex`
    # exists in one cascade. Every task here runs with `--target auto`, which
    # rl.tasks.default_target resolves to the deepest wild-type-reachable sink,
    # and with --all-sinks, which makes every reachable terminal reaction an
    # evaluation goal (99.6% corpus coverage; see analysis/goal_coverage.py).
    mkdir -p "$OUT"
    # One line per runnable (task, cascade, seed), written by the submitter.
    # The grid is not rectangular -- agonist is impossible on about half the
    # corpus -- so the index cannot be arithmetic; it is a line number.
    MANIFEST=${MANIFEST:-$OUT/manifest.txt}
    [ -s "$MANIFEST" ] || { echo "no $MANIFEST -- submit through this script, which writes it" >&2; exit 1; }
    line=$(grep . "$MANIFEST" | sed -n "$((TASK + 1))p")
    [ -n "$line" ] || { echo "task $TASK past the end of $MANIFEST" >&2; exit 1; }
    read -r kind cid seed <<< "$line"
    # Applied to every run or to none, so the tasks stay comparable.
    # Set, then expanded as ${a[@]+"${a[@]}"}: a bare "${a[@]}" on an EMPTY
    # array is an unbound-variable error under `set -u` on bash 3.2 and
    # 4.0-4.3, which is the default (uncapped) path and so the one that
    # would have failed on every task.
    goalcap=()
    [ -n "${LADDER_GOALS_PER_SCENARIO:-}" ] && goalcap=(--goals-per-scenario "$LADDER_GOALS_PER_SCENARIO")
    name="${kind}_${cid}_s${seed}"
    ckpt="$OUT/dqn_${name}.pt"
    echo "  -> task=$kind cascade=$cid seed=$seed"

    if [ "$STAGE" = dqn ]; then
        uv run --no-sync python -m rl.dqn \
            --cascades "$CASCADES" --cascade "$cid" --target auto \
            --task "$kind" --all-sinks ${goalcap[@]+"${goalcap[@]}"} \
            --steps "$STEPS" --seed "$seed" \
            --save "$ckpt" --out "$OUT/dqn_${name}.json"
    else
        # --dqn is given only if the checkpoint exists: a cascade whose DQN
        # failed still produces every other rung, which is more useful than no
        # row at all.
        args=(--cascades "$CASCADES" --cascade "$cid" --target auto
              --task "$kind" --all-sinks ${goalcap[@]+"${goalcap[@]}"}
              --epochs "$LADDER_EPOCHS" --seed "$seed"
              --out "$OUT/${name}.json")
        if [ -f "$ckpt" ]; then
            args+=(--dqn "$ckpt")
        else
            echo "  no $ckpt -- scoring without the rl rung"
        fi
        uv run --no-sync python -m rl.ladder "${args[@]}"
    fi
    ;;

*)
    echo "unknown STAGE: $STAGE" >&2
    exit 2
    ;;
esac
