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
#   ARMS_OUT       newgene 2x2 output dir (results/rl_gnn/newgene_arms)
#   ARMS_TASK      the task the 2x2 runs over (newgene)
#   ARMS_STEPS     dqn steps per arm (10000, as the corpus sweep)
#   ARMS_TIME      wall clock per arm task (48:00:00); it trains AND scores
#   ARMS_LADDER_EPOCHS  trained rungs when scoring an arm (0: rl rung only)
#   LINK_W         --link weight for the soft arms (0.1) -- UNTUNED, no run
#                  in this repo has established a good value
#   LADDER_EPOCHS  ladder stepwise-baseline epochs (25); 0 skips every trained
#                  rung, leaving the trivial rows plus the rl checkpoint
#   MASK_ABLATION  1 adds the masked-rollout oracle row (rl/masked.py). With
#                  LADDER_EPOCHS=0 and its own OUT, this scores the ablation
#                  over the existing checkpoints without retraining anything
#   LADDER_ENCODERS  extra hint-supervised rungs, e.g. "rgcn gat gcn" (none)
#   STEPS          DQN steps per run (10000)
#   OUT            ladder output dir (results/rl_gnn/ladder_corpus)
#   SKIP_SYNC=1    do not touch .venv
#   FORCE=1        queue every task, even ones whose output is already on disk
#   PARTITION      -p, partition to submit to (default: the cluster's default)
#   ACCOUNT        -A, the allocation to charge (e.g. pilot_andrena)
#   GPUS           --gres=gpu:N for the sim train stage only; rl/ is CPU-only
#   CPUS_PER_GPU   cores per GPU when GPUS is set (8)
#   MEM_PER_CPU    memory per core when GPUS is set (4G)
#   SIM_DEVICE     --device for sim/train.py: cpu (default), cuda, or auto
#
# WHERE THIS RUNS. Nothing here asked for a partition until 2027-01-01, so
# every run so far went to the cluster default on CPU nodes, and sim/train.py
# was left on its default --device cpu -- which is why none of this has ever
# touched a GPU. On Apocrita the GPU nodes are the Andrena set (64 A100s, same
# Slurm); `andrena` is the PARTITION and `pilot_andrena` is the ACCOUNT on it:
#
#   PARTITION=andrena ACCOUNT=pilot_andrena GPUS=1 SIM_DEVICE=auto \
#       bash hpc_scripts/sbatch_all.sh sim
#
# The defaults above (8 cores per GPU, 4G per core) are from a header known to
# work on that allocation.
#
# Note what this does NOT fix: the expensive part of the ladder half is
# make_task, single-threaded CPU graph work, so a GPU does nothing for it.
# Only the sim grid is GPU-bound today; rl/ would need device plumbing first.
#
# RESUMING IS THE DEFAULT. Each stage queues only the indices with no output
# file yet, as a sparse array against the same indices a full run would use
# (--array=3,7,40-61), so a resumed sweep stays comparable with the one it
# continues and `aftercorr` still pairs ladder task N with dqn task N. A stage
# with nothing left to do is not submitted at all. `FORCE=1` is the failsafe:
# it ignores what is on disk and queues the whole array, which is what you want
# after changing the code that produced those files -- the check is existence,
# not freshness, so it cannot tell a stale result from a current one.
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
# The model ladder: extra hint-supervised rungs, one per encoder, scored on the
# same pairs in the same process (rl/ladder.py --encoders, rl/encoders.py).
# Empty by default, so the rung set of every result so far is unchanged. The
# cost is not linear in the number of encoders -- the task build and the
# rollouts dominate, and gcn/gat train FASTER than the agent's own encoder --
# but it is not free either, so it is opt-in:
#   LADDER_ENCODERS="rgcn gat gcn" bash hpc_scripts/sbatch_all.sh ladder
LADDER_ENCODERS=${LADDER_ENCODERS:-}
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
# cellline/R-HSA-2990846:0 (SUMOylation) is here because of its size. Measured
# 2026-12-31: its three seeds were the only tasks of the 462 killed at the wall,
# while the largest run that DID finish on that cascade (agonist) took 7.7 h over
# 51,920 pairs; cellline there is roughly ten times that, so it needs ~80 h.
#
# NOTE, 2027-01-01: the "ceiling of 20 h" that first justified this entry was
# never real -- every partition allows 240 h (see the walltime comment in
# submit()), so ~80 h fits and this pair CAN be run:
#     LADDER_SKIP= DQN_TIME=120:00:00 LADDER_TIME=120:00:00 bash hpc_scripts/sbatch_all.sh ladder
# What survives of the argument is only the second half below -- the number it
# would produce says little and distorts the micro average -- and the aggregator
# now reports macro (equal weight per run) first, which blunts even that. Treat
# this entry as a choice to be revisited, not a constraint.
#
# Nor would the number say anything much: every other task on this cascade scores
# 0.97-1.00 against an always-STOP base rate of 0.04, because SUMOylation is wide
# and shallow and its target is essentially never unreachable. It would also
# swamp the micro average:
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
# rl/ is CPU-only by construction (no cuda, no device argument anywhere), so
# GPUS is applied to the `train` stage alone -- see the header. Asking for the
# GPU PARTITION without a --gres is what the scheduler rejects as QOSMinGRES:
# andrena's QOS requires a minimum GPU allocation, and a CPU-only stage has no
# reason to reserve a card. Caught here, at the top level, because submit()
# runs in a command substitution and cannot end the script.
case "${PARTITION:-}:${1:-}" in
    andrena:dqn|andrena:ladder|andrena:arms|andrena:pathway)
        echo "PARTITION=andrena is the GPU partition and '${1}' is CPU-only work (rl/ has no" >&2
        echo "cuda path), so its QOS rejects a job with no --gres: that is the QOSMinGRES" >&2
        echo "error. Submit this stage with no PARTITION/ACCOUNT, as the 456 ladder and 288" >&2
        echo "arms runs were:" >&2
        echo "    bash hpc_scripts/sbatch_all.sh ${1}" >&2
        exit 1 ;;
esac
OUT=${OUT:-results/rl_gnn/ladder_corpus}
# Defaulted HERE, not inside a stage: the arms worker indexes the same manifest
# and runs before the dqn|ladder branch that used to set it, which left
# arms_rows grepping an unset path -> n_rows 0 -> "division by 0" on the
# compute node (job 42755200). The per-stage `${MANIFEST:-...}` lines below are
# now no-ops, and are left in place so neither path depends on this one.
MANIFEST=${MANIFEST:-$OUT/manifest.txt}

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

# ---- the sim grid's index arithmetic ------------------------------------
# Defined here, above the submitter/worker split, because BOTH halves need it:
# the worker to know which configuration it is, and the submitter to know which
# output file that configuration would write and therefore whether it is
# already done. It used to live in the worker's `train` case alone, and a
# second copy in the submitter would be a second thing to keep in step.
#
# ARCHS is APPEND ONLY. The task id encodes the architecture, so inserting one
# would silently rename every result after it: results/sim/*.json from the
# 2026-12-26 batch were produced by indices 0-62 of this exact order, and
# temporal:8 / temporal:16 were appended as 63-80.
ARCHS=(fixed:2 fixed:4 fixed:8 recurrent:2 recurrent:4 recurrent:8 recurrent:16
       temporal:8 temporal:16)
SPLITS=(cascade gene target)
SEEDS=(0 1 2)

# train_name <index> -> "<mode><depth>_<split>_s<seed>", the basename of both
# the run's result JSON and its log line.
train_name() {
    local t=$1 n_seed=${#SEEDS[@]} n_split=${#SPLITS[@]} seed split arch mode depth
    seed=${SEEDS[$(( t % n_seed ))]}
    split=${SPLITS[$(( (t / n_seed) % n_split ))]}
    arch=${ARCHS[$(( t / (n_seed * n_split) ))]}
    mode=${arch%%:*}; depth=${arch##*:}
    echo "${mode}${depth}_${split}_s${seed}"
}

# The newgene 2x2. APPEND-ONLY, like ARCHS: an arm's position is its index in
# every array ever submitted, so reordering or removing one silently rescores
# work done under a different configuration. Add new arms at the end.
#
# `newgene` holds out genes whose protein nodes are UNWIRED, so only their
# features say where they belong -- and the corpus sweep ran it with
# soft=False, link=0.0, i.e. with the soft-link attention that places such a
# node switched off. Worse, _add_new_genes unwires a third of the TRAINING
# genes unconditionally, feeding a loss that was weighted zero. These four arms
# separate the two effects.
ARMS=(
    "base:"
    "soft:--soft --link ${LINK_W:-0.1}"
    "nouw:--unwired-frac 0"
    "soft_nouw:--soft --link ${LINK_W:-0.1} --unwired-frac 0"
)
ARMS_OUT=${ARMS_OUT:-results/rl_gnn/newgene_arms}
ARMS_TASK=${ARMS_TASK:-newgene}
# The held-out PATHWAY stage. One array task = one (fold, seed): a fold trains a
# single model over PATHWAY_TRAIN cascades in turn and scores it zero-shot on
# PATHWAY_TEST cascades it never saw. The split itself is computed in
# rl/pathway.py (tested in tests/test_pathway.py), not here, so fold k names the
# same held-out pathways at every seed.
# submit() runs inside command substitution, so it cannot exit the script; it
# records a rejected sbatch here and the top level checks this path.
SUBMIT_FAILED=${TMPDIR:-/tmp}/sbatch_all.$$.failed
PATHWAY_OUT=${PATHWAY_OUT:-results/rl_gnn/pathway}
PATHWAY_LIST=${PATHWAY_LIST:-rl/ladder_cascades.txt}
PATHWAY_FOLDS=${PATHWAY_FOLDS:-4}
PATHWAY_TRAIN=${PATHWAY_TRAIN:-12}
PATHWAY_TEST=${PATHWAY_TEST:-4}
PATHWAY_SEEDS=${PATHWAY_SEEDS:-3}
N_PATHWAY=$(( PATHWAY_FOLDS * PATHWAY_SEEDS ))
pathway_fold() { echo $(( $1 / PATHWAY_SEEDS )); }
pathway_seed() { echo $(( $1 % PATHWAY_SEEDS )); }
pathway_name() { echo "fold$(pathway_fold "$1")_s$(pathway_seed "$1")"; }

# The rows of $MANIFEST this grid runs over: the ARMS_TASK ones.
# Tolerate a missing or row-less manifest: N_ARMS is computed for EVERY stage,
# so under `set -euo pipefail` a bare grep here made an unrelated stage (one
# that never reads the manifest, such as `pathway`) fail before it could
# submit. The arms stage itself still refuses to run without rows -- that check
# is in its worker branch, where it belongs.
arms_rows() { [ -s "$MANIFEST" ] || return 0; grep -E "^${ARMS_TASK}[[:space:]]" "$MANIFEST" || true; }

# arms_spec <index> -> "<arm name>|<arm flags>|<cascade>|<seed>"
# index = arm * n_rows + row, so an arm's block is contiguous and one arm can
# be resumed without disturbing the others' indices.
arms_spec() {
    local i=$1 n_rows a r line
    n_rows=$(arms_rows | wc -l | tr -d ' ')
    a=$(( i / n_rows )); r=$(( i % n_rows ))
    line=$(arms_rows | sed -n "$((r + 1))p")
    printf '%s|%s|%s|%s\n' "${ARMS[$a]%%:*}" "${ARMS[$a]#*:}" \
        "$(echo "$line" | awk '{print $2}')" "$(echo "$line" | awk '{print $3}')"
}

arms_name() {                                    # arms_name <index> -> file stem
    local spec; spec=$(arms_spec "$1")
    local arm cid seed
    arm=$(echo "$spec" | cut -d'|' -f1); cid=$(echo "$spec" | cut -d'|' -f3)
    seed=$(echo "$spec" | cut -d'|' -f4)
    echo "${ARMS_TASK}_${cid}_s${seed}__${arm}"
}

# ---------------------------------------------------------------- submitter
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    want=${1:-all}
    mkdir -p logs

    case "$want" in
        all)    do_sim=1; do_ladder=1; do_arms=1; do_pathway=1 ;;
        sim)    do_sim=1; do_ladder=0; do_arms=0; do_pathway=0 ;;
        ladder) do_sim=0; do_ladder=1; do_arms=0; do_pathway=0 ;;
        corpus|dataset|feasibility|train) do_sim=1; do_ladder=0; do_arms=0; do_pathway=0 ;;
        dqn)    do_sim=0; do_ladder=1; do_arms=0; do_pathway=0 ;;
        arms)   do_sim=0; do_ladder=0; do_arms=1; do_pathway=0 ;;
        pathway) do_sim=0; do_ladder=0; do_arms=0; do_pathway=1 ;;
        *) echo "usage: bash $self [all|sim|ladder|$(echo $SIM_STAGES | tr ' ' '|')|dqn|arms]" >&2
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

    # ---- resume: queue only what is not on disk -------------------------
    #
    # A sweep this size never finishes in one go -- a handful of tasks hit the
    # wall clock, or fail on a bug that affects one task kind -- and the whole
    # array then had to be resubmitted, retraining hundreds of runs that were
    # already sitting in $OUT. By default every stage now queues only the
    # indices whose output file is missing, and FORCE=1 queues all of them.
    #
    # The indices themselves never change: the array is still indexed against
    # the FULL manifest (or the full 81-run sim grid), and the submitted array
    # is a sparse list of those same indices, e.g. --array=3,7,40-61. That is
    # what keeps a resumed run comparable with the one it continues, and what
    # keeps `aftercorr` pairing dqn task N with ladder task N.
    #
    # "Done" is the existence of the output file, not its contents. A run that
    # wrote a file and then crashed counts as done; the three reroute runs with
    # an empty test split count as done. Delete the file to redo the task.

    # compact: sorted indices on stdin -> "0-5,8,11-13" on stdout
    compact() {
        awk 'function emit() { printf "%s%s", (n++ ? "," : ""), (s == p ? s : s "-" p) }
             NR == 1       { s = $1; p = $1; next }
             $1 == p + 1   { p = $1; next }
                           { emit(); s = $1; p = $1 }
             END           { if (NR) emit() }'
        echo
    }

    # pending <stage> -> the indices of that stage that have no output yet,
    # one per line. With FORCE=1 every index is pending.
    pending() {
        local stage=$1 i=0 kind cid seed name
        case "$stage" in
        dqn|ladder)
            while read -r kind cid seed; do
                name="${kind}_${cid}_s${seed}"
                if [ "${FORCE:-0}" = 1 ]; then
                    echo "$i"
                elif [ "$stage" = dqn ]; then
                    # Both, because the ladder needs the checkpoint and the
                    # .json is the run's own record.
                    { [ -s "$OUT/dqn_${name}.pt" ] && [ -s "$OUT/dqn_${name}.json" ]; } || echo "$i"
                else
                    [ -s "$OUT/${name}.json" ] || echo "$i"
                fi
                i=$((i + 1))
            done < <(grep . "$MANIFEST")
            ;;
        train)
            for ((i = 0; i < N_TRAIN; i++)); do
                name=$(train_name "$i")
                if [ "${FORCE:-0}" = 1 ] || [ ! -s "results/sim/${name}.json" ]; then
                    echo "$i"
                else
                    # A killed run leaves a parseable file with "complete":
                    # false (sim/train.py checkpoints every epoch), and that is
                    # a run to redo, not to keep.
                    grep -q '"complete": *true' "results/sim/${name}.json" || echo "$i"
                fi
            done
            ;;
        pathway)
            # One task is a whole fold: it trains across cascades and scores
            # zero-shot, so its .json is the complete record and a lost fold
            # resumes on its own without touching the others.
            for ((i = 0; i < N_PATHWAY; i++)); do
                if [ "${FORCE:-0}" = 1 ] || [ ! -s "$PATHWAY_OUT/$(pathway_name "$i").json" ]; then
                    echo "$i"
                fi
            done
            ;;
        arms)
            # One task trains AND scores, so the scored .json is the whole
            # record: no aftercorr pairing to get wrong, and a half-finished
            # arm resumes per (arm, cascade, seed) rather than per stage.
            for ((i = 0; i < N_ARMS; i++)); do
                name=$(arms_name "$i")
                if [ "${FORCE:-0}" = 1 ] || [ ! -s "$ARMS_OUT/${name}.json" ]; then
                    echo "$i"
                fi
            done
            ;;
        feasibility)
            for ((i = 0; i < N_SHARDS; i++)); do
                if [ "${FORCE:-0}" = 1 ] || [ ! -s "results/sim_feasibility/shard_${i}.csv" ]; then
                    echo "$i"
                fi
            done
            ;;
        dataset)
            # A dataset shard owns the cascades at `index % n_shards == shard`
            # of the name-sorted corpus, and writes one .npz per cascade, so a
            # shard is done when every cascade it owns has its file. The split
            # is replayed with sim.dataset's own loader rather than a second
            # copy of the rule.
            if [ "${FORCE:-0}" = 1 ]; then
                for ((i = 0; i < N_SHARDS; i++)); do echo "$i"; done
            else
                uv run --no-sync python - "$CASCADES" "$DATA" "$N_SHARDS" <<'PYEOF'
import sys
from pathlib import Path
from sim.dataset import load_cascades
cascades, data, n = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
Cs = load_cascades(cascades)
Cs.sort(key=lambda C: C.graph["name"])
for s in range(n):
    if any(not (data / f"{C.graph['id']}.npz").exists()
           for i, C in enumerate(Cs) if i % n == s):
        print(s)
PYEOF
            fi
            ;;
        esac
    }

    # array_for <stage> <total> -> a compact sparse array spec, or "" when
    # there is nothing left to run.
    array_for() {
        local stage=$1 total=$2 idx spec n
        idx=$(pending "$stage" | sort -n)
        n=$(printf '%s' "$idx" | grep -c . || true)
        [ "$n" = 0 ] && { echo ""; return; }
        spec=$(printf '%s\n' "$idx" | compact)
        # Say what is being skipped, so a short array is never a silent one.
        if [ "$n" != "$total" ]; then
            echo "  $stage: $n of $total to run, $((total - n)) already on disk" >&2
        fi
        echo "$spec"
    }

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
        # PARTITION: which partition to ask for. Empty means the cluster
        # default, which is where every run up to 2027-01-01 went -- the script
        # asked for no partition at all, which is the whole reason none of this
        # has ever run on a GPU node.
        [ -n "${PARTITION:-}" ] && args+=(--partition "$PARTITION")
        # ACCOUNT: -A, the allocation the job is charged to. On Apocrita the
        # GPU nodes are partition `andrena` and the pilot allocation on them is
        # the ACCOUNT `pilot_andrena` -- two different flags, which is the
        # mistake this comment exists to stop being made again:
        #     -p andrena -A pilot_andrena
        [ -n "${ACCOUNT:-}" ] && args+=(--account "$ACCOUNT")
        # GPUS: --gres=gpu:N, and only where the code can use one. sim/train.py
        # takes --device; rl/ (dqn, stepwise, ladder) has no device plumbing at
        # all and is CPU-only, so asking for a GPU there would reserve a card
        # and leave it idle.
        case "$stage" in
            train) [ -n "${GPUS:-}" ] && args+=(--gres "gpu:${GPUS}" --cpus-per-gpu "${CPUS_PER_GPU:-8}"
                                                --mem-per-cpu "${MEM_PER_CPU:-4G}") ;;
        esac
        case "$stage" in
            # The parse is one long serial job, not a sharded one, and wants
            # memory rather than cores; the header is sized for training.
            corpus) args+=(--time 08:00:00 --cpus-per-task 2 --mem 96G) ;;
            # THE ~20 h CEILING THIS SCRIPT WAS BUILT AROUND DOES NOT EXIST.
            # Measured on the cluster 2027-01-01, `scontrol show partition`:
            # MaxTime=10-00:00:00 -- 240 h -- on andrena, apini, bciwiph,
            # compute, gpu, highmem, parallel, sae and student; only
            # computeshort and gpushort are limited, to 1 h. The only TIME
            # LIMIT kills in the logs are the three dqn tasks, and dqn asked
            # for exactly 20:00:00, so they died at the limit this file set
            # itself. Nothing upstream was ever capping anything.
            #
            # So these are free to grow: cellline on SUMOylation needs ~80 h
            # and fits. 48 h is kept as the default because it schedules
            # sooner than a 240 h request and covers every task that has ever
            # finished; raise DQN_TIME / LADDER_TIME for the wide builds.
            train)  args+=(--time "${TRAIN_TIME:-48:00:00}") ;;
            dqn)    args+=(--time "${DQN_TIME:-48:00:00}") ;;
            # Scoring is cheaper than training -- it fits only the stepwise
            # rung and replays the rest -- but 12 h was sized on heldout alone.
            # cellline and mutation build far bigger tasks on the same
            # cascades (8,981 and 2,160 pairs against heldout's 259 on
            # R-HSA-1433557:0 and R-HSA-201556), so the ladder stage asks for
            # the same ceiling as dqn rather than a quarter of it.
            ladder) args+=(--time "${LADDER_TIME:-48:00:00}") ;;
            # One arms task trains (10,000 steps, as the sweep) and then
            # scores, so it needs the dqn budget plus the scoring budget.
            arms)   args+=(--time "${ARMS_TIME:-48:00:00}") ;;
            # A fold trains over PATHWAY_TRAIN cascades IN SEQUENCE, so its wall
            # clock is that many per-cascade runs end to end, not one.
            pathway) args+=(--time "${PATHWAY_TIME:-72:00:00}") ;;
        esac
        # Sim settings go as arguments after the script name, which sbatch
        # forwards verbatim. They must NOT go through --export as VAR=value:
        # SLURM splits that on commas, so a multi-word KINDS arrives as
        # KINDS=ko plus stray names. The ladder stages take theirs from the
        # environment instead, which `--export ALL` passes through whole; both
        # forms are as they were proven on the cluster, so neither changed here.
        case "$stage" in
            dqn|ladder|arms|pathway) sbatch --parsable "${args[@]}" "$self" "$stage" || : >"$SUBMIT_FAILED" ;;
            *)          sbatch --parsable "${args[@]}" "$self" "$stage" "$KINDS" "$EPOCHS" "$DATA" \
                            || : >"$SUBMIT_FAILED" ;;
        esac
        # sbatch's exit status was ignored until 2027-01-02, so a REJECTED
        # submission still printed "submitted" with a blank job id -- on the
        # cluster, QOSMinGRES on `andrena` looked like a successful submit.
        # submit() runs inside a command substitution, so `exit` here would end
        # only that subshell; the failure is recorded in a file and checked at
        # the top level, just before "submitted" is printed.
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
    # do_arms too: the 2x2 indexes the ARMS_TASK rows of this same manifest,
    # so `arms` on its own still needs it built (or reused).
    if { [ "$do_ladder" = 1 ] || [ "$do_arms" = 1 ]; } && [ "$need_corpus" = 0 ]; then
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

    # n_in <spec> -- how many indices a compact array spec covers, for the
    # summary line.
    n_in() {
        printf '%s' "$1" | awk -F, '{for (i = 1; i <= NF; i++)
            { n = split($i, r, "-"); t += (n == 2 ? r[2] - r[1] + 1 : 1) } } END { print t + 0 }'
    }

    # queue_one <stage> <total> <nothing-to-do phrase> -- one stage on its own,
    # with no dependency. Prints the summary line for it.
    queue_one() {
        local stage=$1 total=$2 phrase=$3 spec jid
        spec=$(array_for "$stage" "$total")
        if [ -z "$spec" ]; then
            printf '  %-12s -         (all %s %s)\n' "$stage" "$total" "$phrase"
            return
        fi
        jid=$(submit "$stage" "$spec")
        printf '  %-12s %s   (%s tasks)\n' "$stage" "$jid" "$(n_in "$spec")"
    }

    queue_sim() {                                # queue_sim [dep]
        local dep=${1:-} data_id feas_id train_id a_data a_feas a_train
        a_data=$(array_for dataset "$N_SHARDS")
        a_feas=$(array_for feasibility "$N_SHARDS")
        a_train=$(array_for train "$N_TRAIN")
        sim_lines=""
        if [ -n "$a_data" ]; then
            data_id=$(submit dataset "$a_data" "$dep")
            sim_lines+="  dataset      $data_id   ($(n_in "$a_data") tasks${dep:+, after corpus})
"
        else
            sim_lines+="  dataset      -         (all $N_SHARDS shards on disk)
"
        fi
        if [ -n "$a_feas" ]; then
            feas_id=$(submit feasibility "$a_feas" "$dep")
            sim_lines+="  feasibility  $feas_id   ($(n_in "$a_feas") tasks${dep:+, after corpus})
"
        else
            sim_lines+="  feasibility  -         (all $N_SHARDS shards on disk)
"
        fi
        if [ -n "$a_train" ]; then
            # Only chain to dataset if dataset is actually running; otherwise
            # the data is already there and the dependency would be a wait on
            # a job that does not exist.
            train_id=$(submit train "$a_train" "${data_id:-}")
            sim_lines+="  train        $train_id   ($(n_in "$a_train") tasks${data_id:+, after dataset})
"
        else
            sim_lines+="  train        -         (all $N_TRAIN runs complete)
"
        fi
    }

    queue_arms() {                               # queue_arms [dep]
        local dep=${1:-} spec jid
        mkdir -p "$ARMS_OUT"
        spec=$(array_for arms "$N_ARMS")
        if [ -z "$spec" ]; then
            printf '  %-12s -         (all %s arm runs on disk)\n' "arms" "$N_ARMS"
            return
        fi
        jid=$(submit arms "$spec" "$dep")
        printf '  %-12s %s   (%s tasks%s)\n' "arms" "$jid" "$(n_in "$spec")" "${dep:+, after corpus}"
    }

    queue_pathway() {                            # queue_pathway [dep]
        local dep=${1:-} spec jid
        mkdir -p "$PATHWAY_OUT"
        spec=$(array_for pathway "$N_PATHWAY")
        if [ -z "$spec" ]; then
            printf '  %-12s -         (all %s folds on disk)\n' "pathway" "$N_PATHWAY"
            return
        fi
        jid=$(submit pathway "$spec" "$dep")
        printf '  %-12s %s   (%s tasks%s)\n' "pathway" "$jid" "$(n_in "$spec")" "${dep:+, after corpus}"
    }

    queue_ladder() {                             # queue_ladder [dep]
        local dep=${1:-} dqn_id lad_id dqn_idx lad_idx a_dqn a_lad a_lad_dep a_lad_free
        dqn_idx=$(pending dqn | sort -n | grep . || true)
        lad_idx=$(pending ladder | sort -n | grep . || true)
        a_dqn=$(printf '%s\n' "$dqn_idx" | grep . | compact || true)
        a_lad=$(printf '%s\n' "$lad_idx" | grep . | compact || true)
        [ -n "$a_dqn" ] && [ "$(n_in "$a_dqn")" != "$n_ladder" ] &&
            echo "  dqn: $(n_in "$a_dqn") of $n_ladder to run, the rest already on disk" >&2 || true
        [ -n "$a_lad" ] && [ "$(n_in "$a_lad")" != "$n_ladder" ] &&
            echo "  ladder: $(n_in "$a_lad") of $n_ladder to run, the rest already scored" >&2 || true
        ladder_lines=""
        if [ -n "$a_dqn" ]; then
            dqn_id=$(submit dqn "$a_dqn" "$dep")
            ladder_lines+="  dqn          $dqn_id   ($(n_in "$a_dqn") tasks${dep:+, after corpus})
"
        else
            ladder_lines+="  dqn          -         (all $n_ladder checkpoints on disk)
"
        fi
        if [ -z "$a_lad" ]; then
            ladder_lines+="  ladder       -         (all $n_ladder runs scored)
"
            return
        fi
        if [ -z "${dqn_id:-}" ]; then
            # Every checkpoint exists already: nothing to wait for.
            lad_id=$(submit ladder "$a_lad" )
            ladder_lines+="  ladder       $lad_id   ($(n_in "$a_lad") tasks, scoring existing checkpoints)
"
            return
        fi
        # aftercorr pairs ladder task N with dqn task N, so it can only be used
        # for indices the dqn array actually contains -- an index outside it
        # would wait forever. Split the pending ladder indices on that: the
        # ones being trained now chain to their own dqn task, the rest already
        # have a checkpoint and go straight in with no dependency.
        a_lad_dep=$(awk 'NR == FNR { a[$1]; next } ($1 in a)' \
                        <(printf '%s\n' "$dqn_idx") <(printf '%s\n' "$lad_idx") | grep . | compact || true)
        a_lad_free=$(awk 'NR == FNR { a[$1]; next } !($1 in a)' \
                        <(printf '%s\n' "$dqn_idx") <(printf '%s\n' "$lad_idx") | grep . | compact || true)
        if [ -n "$a_lad_dep" ]; then
            lad_id=$(submit ladder "$a_lad_dep" "$dqn_id" aftercorr)
            ladder_lines+="  ladder       $lad_id   ($(n_in "$a_lad_dep") tasks, each after its own dqn task)
"
        fi
        if [ -n "$a_lad_free" ]; then
            lad_id=$(submit ladder "$a_lad_free")
            ladder_lines+="  ladder       $lad_id   ($(n_in "$a_lad_free") tasks, checkpoints already on disk)
"
        fi
    }

    NL=$'\n'                                      # printf %s does not expand \n in a variable
    # After the manifest exists: how many (arm, cascade, seed) runs the 2x2 is.
    N_ARMS=$(( ${#ARMS[@]} * $(arms_rows | wc -l | tr -d ' ') ))

    case "$want" in
        corpus)       sim_lines="  corpus       $(submit corpus 0-0)   (1 task, the parse)
" ;;
        dataset)      sim_lines=$(queue_one dataset "$N_SHARDS" "shards already built") ;;
        feasibility)  sim_lines=$(queue_one feasibility "$N_SHARDS" "shards already built") ;;
        train)        sim_lines=$(queue_one train "$N_TRAIN" "runs already complete") ;;
        dqn)          ladder_lines=$(queue_one dqn "$n_ladder" "checkpoints already on disk") ;;
        ladder_stage) ladder_lines=$(queue_one ladder "$n_ladder" "runs already scored") ;;
        sim)          queue_sim ;;
        ladder)       queue_ladder ;;
        arms)         arms_lines=$(queue_arms) ;;
        pathway)      pathway_lines=$(queue_pathway) ;;
        # Everything still outstanding, in one submission. Each stage queues
        # only its own missing indices, so this is safe to re-run after a
        # partial sweep: it adds what is left and touches nothing on disk.
        all)          queue_sim; queue_ladder; arms_lines=$(queue_arms); pathway_lines=$(queue_pathway) ;;
    esac

    if [ -e "$SUBMIT_FAILED" ]; then
        rm -f "$SUBMIT_FAILED"
        echo "sbatch REJECTED at least one submission (its error is above); some or all of this" >&2
        echo "run was NOT queued. Check with: squeue -u \$USER" >&2
        exit 1
    fi
    printf 'submitted\n%s%s%s%s' "$sim_lines" "$ladder_lines" "${arms_lines:+$arms_lines$NL}" \
        "${pathway_lines:+$pathway_lines$NL}"
    echo
    echo "when they finish:"
    [ -n "$sim_lines" ] && cat <<EOF
  PYTHONPATH=. uv run --no-sync python -m sim.feasibility --merge results/sim_feasibility
  PYTHONPATH=. uv run --no-sync python -m sim.train --summarise results/sim
EOF
    [ -n "$ladder_lines" ] && cat <<EOF
  PYTHONPATH=. uv run --no-sync python -m analysis.aggregate_corpus --out $OUT
EOF
    [ -n "${arms_lines:-}" ] && cat <<EOF
  PYTHONPATH=. uv run --no-sync python -m analysis.aggregate_corpus --out $ARMS_OUT --stats --against "rl (dqn)"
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
    # The index arithmetic and the APPEND-ONLY ARCHS list are at the top of
    # this file, shared with the submitter's resume check.
    #
    # `temporal` and `recurrent` are the same weight-tied layer iterated the
    # same number of times; only the readout differs, so they share --n-steps.
    name=$(train_name "$TASK")
    arch=${ARCHS[$(( TASK / (${#SEEDS[@]} * ${#SPLITS[@]}) ))]}
    split=${SPLITS[$(( (TASK / ${#SEEDS[@]}) % ${#SPLITS[@]} ))]}
    seed=${SEEDS[$(( TASK % ${#SEEDS[@]} ))]}
    mode=${arch%%:*}; depth=${arch##*:}
    if [ "$mode" = "fixed" ]; then
        depth_args=(--mode fixed --n-layers "$depth")
    else
        depth_args=(--mode "$mode" --n-steps "$depth")
    fi

    # sim/train.py defaults to --device cpu, so a GPU allocation does nothing
    # unless this is passed. SIM_DEVICE is what the submitter sets; "auto"
    # takes the GPU when SLURM actually gave us one and falls back otherwise,
    # so the same submission works on a CPU partition.
    dev=${SIM_DEVICE:-cpu}
    if [ "$dev" = auto ]; then
        if [ -n "${SLURM_JOB_GPUS:-${SLURM_GPUS_ON_NODE:-}}" ]; then dev=cuda; else dev=cpu; fi
    fi
    echo "  -> $name  (device $dev)"
    uv run --no-sync python -m sim.train \
        --data "$DATA" --split "$split" "${depth_args[@]}" \
        --epochs "$EPOCHS" --seed "$seed" --device "$dev" \
        --out "results/sim/${name}.json"
    ;;

pathway)
    # THE HELD-OUT PATHWAY. Every other stage trains one model per cascade; this
    # trains ONE model across PATHWAY_TRAIN cascades and scores it on
    # PATHWAY_TEST cascades it has never seen, with no gradient step on them.
    # That is the only stage that asks whether anything transfers to a pathway
    # the model did not train on, which is what a user bringing their own graph
    # needs.
    #
    # Training is SEQUENTIAL (rl/pathway.py): the model visits each training
    # cascade in turn, warm-started from the last. So the per-visit trace in the
    # output json is part of the result, not logging -- a model that scores well
    # only on the cascade it just saw has fit the latest graph rather than learnt
    # to route, and the transfer claim does not survive that.
    mkdir -p "$PATHWAY_OUT"
    [ -s "$PATHWAY_LIST" ] || { echo "no cascade list at $PATHWAY_LIST" >&2; exit 1; }
    fold=$(pathway_fold "$SLURM_ARRAY_TASK_ID")
    seed=$(pathway_seed "$SLURM_ARRAY_TASK_ID")
    name=$(pathway_name "$SLURM_ARRAY_TASK_ID")
    echo "pathway fold $fold seed $seed  ($PATHWAY_TRAIN train / $PATHWAY_TEST held out, "\
         "from $PATHWAY_LIST)"
    uv run --no-sync python -m rl.pathway \
        --cascades "$CASCADES" --cascade-list "$PATHWAY_LIST" \
        --fold "$fold" --n-folds "$PATHWAY_FOLDS" \
        --n-train "$PATHWAY_TRAIN" --n-test "$PATHWAY_TEST" \
        --task "${PATHWAY_TASK:-heldout}" --epochs "${PATHWAY_EPOCHS:-2}" \
        --steps "${PATHWAY_STEPS:-4000}" --arch "${PATHWAY_ARCH:-towers}" \
        --seed "$seed" --split-seed "${PATHWAY_SPLIT_SEED:-0}" \
        --save "$PATHWAY_OUT/${name}.pt" --out "$PATHWAY_OUT/${name}.json"
    ;;

arms)
    # The newgene 2x2. One task = one (arm, cascade, seed): it trains AND
    # scores, so there is no aftercorr pairing to get wrong and a half-finished
    # grid resumes per run rather than per stage.
    #
    # The arm's flags go to BOTH commands. rl/ladder.py rebuilds the task from
    # scratch, so a --unwired-frac that differs from the training run scores the
    # checkpoint against a different graph -- and since unwiring changes which
    # edges exist, not how many nodes there are, the fingerprint check in
    # rl/fingerprint.py cannot catch that one.
    mkdir -p "$OUT"
    [ -s "$MANIFEST" ] || { echo "no $MANIFEST -- submit through this script, which writes it" >&2; exit 1; }
    n_rows=$(arms_rows | wc -l | tr -d ' ')
    [ "$n_rows" -gt 0 ] || { echo "no '$ARMS_TASK' rows in $MANIFEST -- nothing for the 2x2 to run" >&2; exit 1; }
    spec=$(arms_spec "$SLURM_ARRAY_TASK_ID")
    arm=$(echo "$spec" | cut -d'|' -f1)
    armflags=$(echo "$spec" | cut -d'|' -f2)
    cid=$(echo "$spec" | cut -d'|' -f3)
    seed=$(echo "$spec" | cut -d'|' -f4)
    name=$(arms_name "$SLURM_ARRAY_TASK_ID")
    ckpt="$ARMS_OUT/dqn_${name}.pt"
    mkdir -p "$ARMS_OUT"
    echo "arm $arm  cascade $cid  seed $seed  flags: ${armflags:-(none, = the corpus sweep)}"

    # $armflags is deliberately unquoted: it is a space-separated flag list,
    # and the `base` arm's empty string must add no argument at all.
    if [ ! -s "$ckpt" ]; then
        uv run --no-sync python -m rl.dqn \
            --cascades "$CASCADES" --cascade "$cid" --target auto \
            --task "$ARMS_TASK" --all-sinks $armflags \
            --steps "${ARMS_STEPS:-10000}" --seed "$seed" \
            --save "$ckpt" --out "$ARMS_OUT/dqn_${name}.json" || exit 1
    else
        echo "  checkpoint already on disk -- scoring it"
    fi
    uv run --no-sync python -m rl.ladder \
        --cascades "$CASCADES" --cascade "$cid" --target auto \
        --task "$ARMS_TASK" --all-sinks $armflags \
        --epochs "${ARMS_LADDER_EPOCHS:-0}" --seed "$seed" \
        --mask-ablation --dqn "$ckpt" --out "$ARMS_OUT/${name}.json"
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
        # LADDER_ENCODERS is a space-separated list, so it is deliberately
        # unquoted here; empty adds no argument at all, which keeps the rung
        # set identical to every result produced before 2027-01-01.
        encs=()
        [ -n "$LADDER_ENCODERS" ] && encs=(--encoders $LADDER_ENCODERS)
        # MASK_ABLATION=1 adds the masked-rollout oracle row. Pair it with
        # LADDER_EPOCHS=0 and a separate OUT to score the ablation alone: that
        # skips every training rung, so each run is one task build, the optima
        # and a few rollouts -- 76 s on the largest cascade -- and reuses the
        # dqn checkpoints that are already on disk.
        mask=()
        [ "${MASK_ABLATION:-0}" = "1" ] && mask=(--mask-ablation)
        args=(--cascades "$CASCADES" --cascade "$cid" --target auto
              --task "$kind" --all-sinks ${goalcap[@]+"${goalcap[@]}"}
              ${encs[@]+"${encs[@]}"} ${mask[@]+"${mask[@]}"}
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
