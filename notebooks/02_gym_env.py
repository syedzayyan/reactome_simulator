import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
    # The environment: walking a cascade

    An agent stands in a signalling cascade and chooses, one at a time, which
    reaction to fire, until it reaches a target or decides the target cannot be
    reached. The perturbation — a knockout, a drug, a cell line, a disease variant
    — is part of the episode, and the agent is never told what it did.

    `CascadeEnv` is the environment. `CascadeGym` is the Gymnasium-compliant
    wrapper around it, so SB3 / CleanRL / RLlib can be pointed at it.

    Needs the `gym` extra:

    ```bash
    uv sync --extra gym      # or: pip install 'gymnasium>=0.29'
    ```
    """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""## 1. Building one""")
    return


@app.cell
def _():
    import warnings

    warnings.filterwarnings("ignore")

    from reactome_graphs import load_cascades
    from rl.env import CascadeEnv

    C = next(c for c in load_cascades() if c.graph["id"] == "R-HSA-202403")

    # two scenarios: wild type, and a ZAP70 knockout
    env = CascadeEnv(C, scenarios=[{}, {"genes": ["ZAP70"]}], mode="goal", seed=0)
    {
        "cascade": C.graph["name"],
        "reactions (= actions, before STOP)": env.n,
        "actions": env.n_actions,
        "STOP is index": env.STOP,
        "targets": len(env.targets),
    }
    return C, CascadeEnv, env


@app.cell
def _(mo):
    mo.md(
        r"""
    **Actions are the reactions, plus STOP as the last index.** A reaction is an
    event node, so it fires atomically — all its inputs consumed, one step.

    **State is which reactions have fired so far**, under the episode's scenario.
    Ground truth comes from `propagate`: a reaction can fire only if its status in
    this scenario is `fires` **and**, for each of its needs, one of the producers
    of that need has already fired. Inside a feedback loop a need from another loop
    member counts as met, since a loop runs once entered.

    `targets` defaults to the cascade's terminal reactions.
    """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 2. Rewards, and why there is no action mask

    Two modes. `goal` is the task; `dense` is a sanity check.

    | outcome | `goal` | `dense` | when |
    |---|---|---|---|
    | `fire` | −1 | +10 | fired something that could fire |
    | `repeat` | −5 | 0 | chose one that already fired; nothing happens |
    | `invalid` | −10 | −10 | chose one that cannot fire now |
    | `goal` | +100 | 0 | fired the target; episode ends |
    | `stop_right` | +10 | 0 | STOP when the target is unreachable |
    | `stop_wrong` | −10 | −10 | STOP when it was reachable |

    **The agent is penalised for an illegal action, not prevented from taking it.**
    Which reactions are currently enabled is exactly what the agent is meant to
    work out — from the graph, the scenario and what has fired — so handing it a
    mask would hand it the answer. `invalid` leaves the state unchanged and costs
    −10.

    In `goal` mode each fire costs −1, so the agent is pushed toward the *shortest*
    route, and the +100 arrives only at the end: the reward is delayed. Under a
    perturbation STOP can be the correct answer, which is why `stop_right` is worth
    +10 — the agent has to know what is reachable, not just how to walk.
    """
    )
    return


@app.cell
def _():
    from rl.env import REWARDS

    REWARDS
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 3. The Gymnasium wrapper

    `CascadeGym` adds the compliant surface and nothing else — the dynamics,
    rewards and ground truth stay in `CascadeEnv`.
    """
    )
    return


@app.cell
def _(env):
    from rl.gym_env import CascadeGym

    gym_env = CascadeGym(env)
    {"action_space": str(gym_env.action_space), "observation_space": str(gym_env.observation_space)}
    return (gym_env,)


@app.cell
def _(gym_env):
    obs, info = gym_env.reset(seed=0, options={"scenario": 0})
    {"obs keys": sorted(obs), "fired so far": int(obs["fired"].sum()), "scenario": int(obs["scenario"])}
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    `reset(seed=..., options={"scenario": i, "target": j})` pins the episode;
    either left out is drawn at random. `step(a)` returns the usual 5-tuple, and
    `info["outcome"]` is the column name from the reward table above.

    It is also registrable, lazily, because an id has to carry a cascade:

    ```python
    from rl.gym_env import register
    register()
    env = gymnasium.make("reactome/Cascade-v0", cascade=C, target=t)
    ```
    """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 4. An episode

    The wild type, walked by an oracle that fires whatever is currently enabled
    until the target is reached. This is the shortest-route upper bound, not a
    policy you could learn without cheating.
    """
    )
    return


@app.cell
def _(gym_env):
    def rollout(g, scenario_i, policy, limit=60):
        o, _ = g.reset(seed=0, options={"scenario": scenario_i})
        log, total = [], 0.0
        for _ in range(limit):
            a = policy(g)
            o, r, term, trunc, inf = g.step(a)
            total += r
            log.append((g.env.name(a) if a != g.env.STOP else "STOP", r, inf["outcome"]))
            if term or trunc:
                break
        return total, log

    def oracle(g):
        # env.enabled() is the set of reaction indices that could fire right
        # now. An agent is NOT given this -- working it out is the task.
        ready = sorted(g.env.enabled())
        return ready[0] if ready else g.env.STOP

    total_wt, log_wt = rollout(gym_env, 0, oracle)
    {"return": total_wt, "steps": len(log_wt), "last": log_wt[-1]}
    return oracle, rollout


@app.cell
def _(gym_env, oracle, rollout):
    # the same policy under the ZAP70 knockout
    total_ko, log_ko = rollout(gym_env, 1, oracle)
    {"return": total_ko, "steps": len(log_ko), "last": log_ko[-1]}
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    Under the knockout the target is gone, so the walk runs out of enabled
    reactions and STOP is the correct answer — `stop_right`, +10. That difference
    between the two episodes *is* the task: the graph is the same, only the
    perturbation changed.

    ## 5. The trivial baselines, which are strong

    Two policies that use no learning at all:

    - **always STOP** — right whenever the perturbation kills the target
    - **the wild-type path** — replay the route that works in an unperturbed cell

    On the corpus the better of the two scores 0.842, so any learned policy has to
    beat that before it has shown anything. `rl/baselines.py` has them, along with
    the oracle rungs.
    """
    )
    return


@app.cell
def _(gym_env, rollout):
    always_stop = rollout(gym_env, 1, lambda g: g.env.STOP)[1][-1]
    always_stop_wt = rollout(gym_env, 0, lambda g: g.env.STOP)[1][-1]
    {"STOP under knockout": always_stop, "STOP in wild type": always_stop_wt}
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 6. Tasks: what is held out

    A bare env is one cascade and whatever scenarios you hand it. `rl/tasks.py`
    builds the benchmark tasks: an env plus named scenarios plus train / test
    **(scenario, goal) pairs**, split so that what the agent has not seen is one
    specific axis of biological novelty.

    | task | held out |
    |---|---|
    | `heldout` | an unseen gene |
    | `mutation` | a curated disease variant (training sees only synthetic lesions) |
    | `cellline` | an unseen cell line |
    | `newgene` | an uncurated gene: in the graph, no edges |
    | `drug` | an unseen inhibitor target set |
    | `agonist` | an unseen activator mechanism |
    | `reroute` | an unseen lesion site |

    `all_sinks=True` makes every wild-type-reachable terminal reaction an
    evaluation goal, which is what gives corpus-wide coverage; with a single
    target, a reaction that is not an ancestor of it cannot change the reward.
    """
    )
    return


@app.cell
def _(C):
    from rl.tasks import make_task

    task = make_task(C, "auto", task="heldout", all_sinks=True, seed=0)
    {
        "scenarios": len(task.scenarios()),
        "eval goals": len(task.eval_goals),
        "train pairs": len(task.train),
        "test pairs": len(task.test),
    }
    return (make_task,)


@app.cell
def _(C, make_task):
    reroute = make_task(C, "auto", task="reroute", all_sinks=True, seed=0)
    {"task": "reroute", "train pairs": len(reroute.train), "test pairs": len(reroute.test)}
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    Not every task is possible on every cascade: `agonist` needs an activating
    ligand and `drug` an inhibitor, and both raise a `ValueError` where the cascade
    has none. Of 593 cascades, 483 carry inhibitors and 153 carry activators.

    ## 7. Scoring: the ladder

    One run of `rl/ladder.py` scores nine rungs on the identical (scenario, goal)
    pairs — the trivial policies, random, oracle rungs that are allowed to cheat, a
    hint-supervised baseline, and the DQN:

    ```bash
    python -m rl.ladder --cascades data/cascades/cascades.pkl \
        --cascade R-HSA-202403 --target auto --task heldout --all-sinks --seed 0
    ```

    Scoring every rung on identical inputs is the point: it is the only way to see
    that a policy at 0.95 on one cascade has beaten a trivial baseline at 0.88,
    while the same number on another cascade has not.

    ## 8. Training

    ```bash
    python -m rl.dqn --cascades data/cascades/cascades.pkl \
        --cascade R-HSA-202403 --target auto --task heldout --all-sinks \
        --steps 10000 --seed 0 --save dqn.pt
    ```

    Double-Q, n-step returns, hindsight relabelling and a Monte-Carlo lower bound,
    over a GNN encoder of the cascade. PPO is in `rl/ppo.py` and was parked: on the
    held-out task it collapsed to always-STOP.

    Both the agents in `rl/` use `CascadeEnv` directly and never import
    `rl.gym_env` — the wrapper exists so that *other people's* implementations can
    be pointed at the benchmark.
    """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 9. One thing to be careful with

    `CascadeGym(env, expose_enabled=True)` adds `info["action_mask"]` and
    `info["reachable"]`. That is for building a masked or oracle *baseline*.

    **It must stay off for training or evaluating a learnt policy.** Which
    reactions are enabled, and whether the goal is reachable at all, are the two
    things the agent is supposed to infer. Handing either over turns the benchmark
    into a lookup, and the result will look excellent.
    """
    )
    return


if __name__ == "__main__":
    app.run()
