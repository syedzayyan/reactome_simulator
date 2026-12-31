# reactome-graphs

Turn Reactome's BioPAX Level 3 exports into signalling graphs you can simulate and
train agents on.

A protein-protein graph throws away the three things that decide what a pathway
actually does: **which inputs a reaction needs**, **whether a group of them is an
AND or an OR**, and **what order reactions happen in**. This package keeps all
three. Reactions are nodes, complexes are AND nodes, sets are OR nodes, and every
reaction carries its position in the pathway's causal order.

On top of that sits a step-by-step RL environment: an agent stands in a perturbed
cascade — a knockout, a drug, a cell line, a disease variant — and chooses which
reaction to fire next, or decides the target can no longer be reached.

![One environment, seven held-out axes: what is inside a reaction, and the seven
tasks built over it.](paper_files/main_paper_figures/17_tasks.png)

**(A)** A reaction fires only when every input is present, its catalyst is
present, and a producer of each need has already fired; a complex needs *all* its
components, a set needs *any one* member. **(B)** The seven tasks, each holding out
one axis of novelty and otherwise sharing the environment, rollout and metrics.
Two readings worth having: under `cellline` both routes are gone, so always-STOP is
correct, and under `reroute` the detour starts partway down the pathway, which is
the one task where both trivial policies are wrong by construction. Rebuild it with
`python -m analysis.task_figure`.

## Install

```bash
uv sync                      # parsing, propagation, corpus
uv sync --extra gym          # + the Gymnasium wrapper
uv sync --extra gnn          # + torch, for the agents
uv sync --extra notebooks    # + marimo, for the notebooks below
```

## The parser

```python
from reactome_graphs import load_cascades, scenario

C = next(c for c in load_cascades() if c.graph["id"] == "R-HSA-202403")
C.graph["name"], C.graph["reactions"]        # ('TCR signaling', 47)

wt = scenario(C)                             # boolean propagation
ko = scenario(C, genes=["ZAP70"])
wt["counts"], ko["counts"]
# {'fires': 47, 'absent': 0, 'blocked': 0, 'cut': 0}
# {'fires': 12, 'absent': 6,  'blocked': 0, 'cut': 29}
```

Knocking out ZAP70 costs 35 of 47 firing reactions — not because a node was
deleted, but because the complexes that needed it are empty and the reactions that
needed those complexes are starved, while anything whose need is an OR set with a
surviving member carries on.

To parse BioPAX yourself rather than loading the built corpus:

```python
from reactome_graphs import ReactomeBioPAX

G = ReactomeBioPAX().parse_biopax_into_networkx("R-HSA-168256")   # id, path or URL
```

## The environment

```python
from rl.env import CascadeEnv
from rl.gym_env import CascadeGym

env = CascadeGym(CascadeEnv(C, scenarios=[{}, {"genes": ["ZAP70"]}], mode="goal"))
obs, info = env.reset(seed=0, options={"scenario": 1})
obs, reward, terminated, truncated, info = env.step(env.action_space.n - 1)  # STOP
reward, info["outcome"]                      # (10.0, 'stop_right')
```

Actions are the reactions plus STOP. Firing costs −1, the target is +100, and a
wrong guess about reachability is ±10. The agent is **penalised for an illegal
action, not prevented from taking it** — working out which reactions are currently
enabled is the task, so a mask would hand over the answer.

STOP is the right answer exactly when the perturbation has killed the target, which
is what makes the two trivial baselines strong: always-STOP scores `stop_right` on
the ZAP70 knockout and `stop_wrong` on the wild type. Replaying the wild-type route
gets the other half. The better of the two scores 0.842 across the corpus, so a
learned policy has to clear that bar before it has shown anything.

`rl/tasks.py` builds seven tasks over this environment, each holding out one axis
of biological novelty — an unseen gene, cell line, disease variant, inhibitor,
agonist, uncurated gene or lesion site. `rl/ladder.py` scores nine rungs, from
always-STOP to oracles that are allowed to cheat, on identical (scenario, goal)
pairs.

## Notebooks

Two marimo notebooks, both executable and both documentation:

```bash
marimo edit notebooks/01_parser.py     # after: uv sync --extra notebooks
marimo edit notebooks/02_gym_env.py
```

`01_parser.py` is the schema reference: node kinds, edge directions, what a
reaction needs, pseudo-time steps, propagation, disease variants, and the gotchas
that cost time. `02_gym_env.py` covers the MDP, the Gymnasium surface, worked
episodes, the trivial baselines and the seven tasks.

## Layout

| path | holds |
|---|---|
| `reactome_graphs/` | the library: parser, cascade construction, propagation, cell context |
| `rl/` | the environment, tasks, baselines and agents |
| `sim/` | a learned RGCN propagator, as an alternative to the boolean one |
| `analysis/` | measurement scripts; their output goes to `results/` |
| `notebooks/` | the two documents above |

`data/` and `results/` are generated and git-ignored. `paper_files/` is the paper,
a separate repository this one ignores; the figure above is committed there, under
`paper_files/main_paper_figures/`, so it is **not present in a fresh clone of this
repository** and the image will not load until that directory is beside it. The corpus is
593 cascades over 8,608 reactions, built from exports dated September 2025 —
**a rebuild today uses newer Reactome releases and shifts every count**, so pin
`REACTOME_RELEASE` and re-measure rather than carrying old numbers forward.

## Sources

Reactome (Milacic et al. 2024, *NAR*) and BioPAX (Demir et al. 2010, *Nat
Biotechnol*). The overlays draw on UniProt, HPA, DepMap, Guide to Pharmacology,
ChEMBL and G2P; `paper_files/database.md` lists every source with its licence and
record counts.
