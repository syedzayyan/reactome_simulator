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
#   EPOCHS         sim training epochs (30)
#   DATA           sim dataset dir (data/sim/full)
#   TRAIN_TIME     walltime for the sim train stage (48:00:00)
#   LIST           ladder cascade list (rl/ladder_cascades.txt)
#   LADDER_SEEDS   ladder seeds ("0 1 2")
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
EPOCHS=${EPOCHS:-30}
DATA=${DATA:-data/sim/full}

# ---- ladder settings
CASCADES=${CASCADES:-data/cascades/cascades.pkl}
LIST=${LIST:-rl/ladder_cascades.txt}
TASK_KIND=${TASK_KIND:-heldout}
LADDER_SEEDS=${LADDER_SEEDS:-"0 1 2"}
LADDER_EPOCHS=${LADDER_EPOCHS:-25}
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

    submit() {                                   # submit <stage> <array> [dep]
        local stage=$1 array=$2 dep=${3:-}
        local args=(--job-name "$stage" --array "$array" --export ALL)
        [ -n "$dep" ] && args+=(--dependency "afterok:$dep")
        case "$stage" in
            # The parse is one long serial job, not a sharded one, and wants
            # memory rather than cores; the header is sized for training.
            corpus) args+=(--time 08:00:00 --cpus-per-task 2 --mem 96G) ;;
            # Training cost scales with message-passing depth, and the header's
            # 12 h was sized on the shallow configurations. In the first full
            # batch every task at depth 8 or 16 was cancelled at the time limit
            # -- 26 of 63 -- while depth 2 and 4 all finished comfortably.
            # recurrent:16 had reached only epoch 12-15 of 30 after 12 h, so 30
            # epochs needs roughly 30 h; 48 h leaves headroom on a busier node.
            train)  args+=(--time "${TRAIN_TIME:-48:00:00}") ;;
            dqn)    args+=(--time 24:00:00) ;;
            # Scoring is far cheaper than training: it trains only the stepwise
            # rung and replays the rest.
            ladder) args+=(--time 12:00:00) ;;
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

    needs_class() {           # is any of $1 (space separated) in KINDS?
        local c
        for c in $1; do
            case " $KINDS " in *" $c "*) return 0 ;; esac
        done
        return 1
    }
    skip_hint() {             # KINDS without the classes in $1
        local keep="" k drop=" $1 "
        for k in $KINDS; do
            case "$drop" in *" $k "*) ;; *) keep="$keep $k" ;; esac
        done
        echo "KINDS=\"${keep# }\""
    }

    CORPUS=data/cascades/cascades.pkl
    need_corpus=0; [ -f "$CORPUS" ] || need_corpus=1

    # The sim requirement table is about scenario classes, which only the sim
    # stages have; the ladder needs the corpus and nothing else.
    missing_now=""      # buildable here
    missing_later=""    # derived; needs the parse first
    if [ "$do_sim" = 1 ]; then
        while IFS='|' read -r file classes how derived; do
            [ -n "$file" ] || continue
            needs_class "$classes" || continue
            [ -f "$file" ] && continue
            if [ "$derived" = yes ] && [ "$need_corpus" = 1 ]; then
                missing_later="$missing_later$file|$classes|$how
"
            else
                missing_now="$missing_now$file|$classes|$how
"
            fi
        done <<EOF
$REQUIREMENTS
EOF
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
        n_seed=$(echo "$LADDER_SEEDS" | wc -w | tr -d ' ')
        n_ladder=$((n_cas * n_seed))
        echo "$n_cas cascades x $n_seed seeds = $n_ladder ladder tasks per stage"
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
        lad_id=$(submit ladder "0-$((n_ladder - 1))" "$dqn_id")
        ladder_lines="  dqn          $dqn_id   ($n_ladder tasks${dep:+, after corpus})
  ladder       $lad_id   ($n_ladder tasks, after dqn)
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
    IDS=(); read_list IDS
    read -r -a SEED_ARR <<< "$LADDER_SEEDS"
    n_seed=${#SEED_ARR[@]}
    cid=${IDS[$((TASK / n_seed))]}
    seed=${SEED_ARR[$((TASK % n_seed))]}
    name="${cid}_s${seed}"
    ckpt="$OUT/dqn_${name}.pt"
    echo "  -> cascade=$cid seed=$seed"

    if [ "$STAGE" = dqn ]; then
        uv run --no-sync python -m rl.dqn \
            --cascades "$CASCADES" --cascade "$cid" --target auto \
            --task "$TASK_KIND" --all-sinks \
            --steps "$STEPS" --seed "$seed" \
            --save "$ckpt" --out "$OUT/dqn_${name}.json"
    else
        # --dqn is given only if the checkpoint exists: a cascade whose DQN
        # failed still produces every other rung, which is more useful than no
        # row at all.
        args=(--cascades "$CASCADES" --cascade "$cid" --target auto
              --task "$TASK_KIND" --all-sinks --epochs "$LADDER_EPOCHS" --seed "$seed"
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
