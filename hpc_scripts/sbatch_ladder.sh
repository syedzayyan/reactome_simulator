#!/bin/bash
#SBATCH --job-name=ladder
#SBATCH --output=logs/ladder_%x_%A_%a.out
#SBATCH --error=logs/ladder_%x_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#
# The baseline ladder (rl/ladder.py) across many cascades, not just TCR.
#
#   bash hpc_scripts/sbatch_ladder.sh
#
# Run it directly, not through sbatch: it submits both arrays itself with the
# right sizes and the dependency between them, then exits. SLURM re-runs this
# same file as each array task -- $SLURM_ARRAY_TASK_ID is set in a task and
# empty in the submitter, exactly as hpc_scripts/sbatch_sim.sh does it.
#
#   dqn     one DQN per (cascade, seed), saved as a checkpoint
#   ladder  after dqn: every rung scored on the same pairs, incl. that
#           checkpoint as rung 3
#
# WHY TWO STAGES. rl/ladder.py trains the `stepwise` rung itself but takes
# rung 3 as a trained checkpoint (--dqn), because a DQN run is long enough to
# deserve its own job. Splitting them also means a failed ladder run can be
# re-scored without retraining the agent.
#
# WHY THIS EXISTS. Every ladder result so far is one cascade (R-HSA-202403,
# TCR -> NF-kB, 279 test pairs), while sim/ runs on 567-610. Pooled over 5
# seeds the headline comparison -- step-by-step supervision vs delayed-reward
# RL -- came out as a tie whose bootstrap CI crosses zero on all three
# metrics. Whether that holds across the corpus is the open question, and one
# cascade cannot answer it.
#
# THE TARGET. There is no "the" target outside TCR: `Released NF-kB complex`
# exists in one cascade. Every task here runs with `--target auto`, which
# rl.tasks.default_target resolves to the deepest wild-type-reachable sink,
# and with --all-sinks, which makes every reachable terminal reaction an
# evaluation goal (99.6% corpus coverage; see analysis/goal_coverage.py).
#
# THE CORPUS. data/ is not in git. Send the pickles from the machine that
# built them, as for sim/:  scripts/stage_data.sh user@cluster:/path/to/repo

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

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

CASCADES=${CASCADES:-data/cascades/cascades.pkl}
LIST=${LIST:-rl/ladder_cascades.txt}
TASK_KIND=${TASK_KIND:-heldout}
SEEDS=${SEEDS:-"0 1 2"}
STEPS=${STEPS:-10000}
EPOCHS=${EPOCHS:-25}
OUT=${OUT:-results/rl_gnn/ladder_corpus}

# ---------------------------------------------------------------- submitter
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    want=${1:-all}
    mkdir -p logs "$OUT"
    self="hpc_scripts/sbatch_ladder.sh"

    if [ "${SKIP_SYNC:-0}" != "1" ]; then
        if [ ! -d .venv ]; then
            echo "no .venv -- building it (uv sync --extra gnn); the tasks run --no-sync and cannot"
            uv sync --extra gnn
        elif ! uv run --no-sync python -c "import torch" >/dev/null 2>&1; then
            echo ".venv has no torch -- uv sync --extra gnn"
            uv sync --extra gnn
        fi
    fi

    [ -f "$CASCADES" ] || { echo "no $CASCADES -- send it with scripts/stage_data.sh" >&2; exit 1; }

    # The cascade list is a committed, explicit file so a sweep is reproducible
    # and so a cascade that turns out to be unusable can simply be deleted from
    # it. Built once if absent, from the parse's own summary table.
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
    n_seed=$(echo "$SEEDS" | wc -w | tr -d ' ')
    n_task=$((n_cas * n_seed))
    [ "$n_task" -gt 0 ] || { echo "$LIST is empty" >&2; exit 1; }
    echo "$n_cas cascades x $n_seed seeds = $n_task tasks per stage"

    submit() {                                   # submit <stage> <dep>
        local stage=$1 dep=${2:-}
        local args=(--job-name "ladder_$stage" --array "0-$((n_task - 1))" --export ALL)
        [ -n "$dep" ] && args+=(--dependency "afterok:$dep")
        # Scoring is far cheaper than training: it trains only the stepwise
        # rung and replays the rest.
        [ "$stage" = ladder ] && args+=(--time 12:00:00)
        sbatch --parsable "${args[@]}" "$self" "$stage"
    }

    case "$want" in
        dqn)    submit dqn ;;
        ladder) submit ladder ;;
        all)
            dqn_id=$(submit dqn)
            lad_id=$(submit ladder "$dqn_id")
            cat <<EOF
submitted
  dqn      $dqn_id   ($n_task tasks)
  ladder   $lad_id   ($n_task tasks, after dqn)

when they finish:
  PYTHONPATH=. uv run --no-sync python results/rl_gnn/ladder/aggregate.py '$OUT/*.json'
EOF
            ;;
        *) echo "usage: bash $self [all|dqn|ladder]" >&2; exit 2 ;;
    esac
    exit 0
fi

# -------------------------------------------------------------------- worker
TASK=${SLURM_ARRAY_TASK_ID}
STAGE=${1:?no stage argument -- submit with: bash hpc_scripts/sbatch_ladder.sh}
export PYTHONPATH=.

IDS=(); read_list IDS
read -r -a SEED_ARR <<< "$SEEDS"
n_seed=${#SEED_ARR[@]}
cid=${IDS[$((TASK / n_seed))]}
seed=${SEED_ARR[$((TASK % n_seed))]}
name="${cid}_s${seed}"
ckpt="$OUT/dqn_${name}.pt"

echo "stage=$STAGE task=$TASK cascade=$cid seed=$seed"

case "$STAGE" in
dqn)
    uv run --no-sync python -m rl.dqn \
        --cascades "$CASCADES" --cascade "$cid" --target auto \
        --task "$TASK_KIND" --all-sinks \
        --steps "$STEPS" --seed "$seed" \
        --save "$ckpt" --out "$OUT/dqn_${name}.json"
    ;;

ladder)
    # --dqn is given only if the checkpoint exists: a cascade whose DQN failed
    # still produces every other rung, which is more useful than no row at all.
    args=(--cascades "$CASCADES" --cascade "$cid" --target auto
          --task "$TASK_KIND" --all-sinks --epochs "$EPOCHS" --seed "$seed"
          --out "$OUT/${name}.json")
    if [ -f "$ckpt" ]; then
        args+=(--dqn "$ckpt")
    else
        echo "  no $ckpt -- scoring without the rl rung"
    fi
    uv run --no-sync python -m rl.ladder "${args[@]}"
    ;;

*)
    echo "unknown STAGE: $STAGE" >&2
    exit 2
    ;;
esac
