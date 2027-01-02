"""The cross-pathway transfer path: rebinding a trained model to a new graph.

`rebind` is the load-bearing piece of rl/pathway.py, and a wrong rebind does not
crash -- it message-passes over one graph's edges at another's node count and
returns plausible numbers. So the test that matters is not "it runs" but "a
model rebound to graph B computes exactly what a model built on B computes, for
the same weights".
"""

from __future__ import annotations

import copy

import pytest
import torch

from rl.gnn import GraphHeads
from rl.graph_obs import GraphObs
from rl.pathway import check_width, rebind
from rl.tasks import load_cascade, make_task

CASC = "data/cascades/cascades.pkl"
A, B = "R-HSA-114604", "R-HSA-201556"


def _go(cid):
    C = load_cascade(CASC, cid)
    task = make_task(C, "auto", "heldout", seed=0, all_sinks=True, n_synth=120)
    return task.env, GraphObs(task.env)


@pytest.fixture(scope="module")
def graphs():
    try:
        return _go(A), _go(B)
    except Exception as e:                                   # noqa: BLE001
        pytest.skip(f"corpus not available locally: {e}")


def _inputs(env, go, n=3):
    si = torch.zeros(n, dtype=torch.long)
    ti = torch.full((n,), env.targets[0], dtype=torch.long)
    f = torch.zeros(n, env.n)
    f[1, : max(1, env.n // 3)] = 1.0                         # a partly fired state
    return si, ti, f


def test_rebind_matches_a_model_built_on_that_graph(graphs):
    """The whole claim: same weights + rebind == same weights built on B."""
    (env_a, go_a), (env_b, go_b) = graphs
    torch.manual_seed(0)
    on_a = GraphHeads(go_a, d=16, arch="towers")
    on_b = GraphHeads(go_b, d=16, arch="towers")
    on_b.load_state_dict({k: v for k, v in on_a.state_dict().items()
                          if not k.endswith("types")}, strict=False)

    moved = rebind(copy.deepcopy(on_a), go_b)
    si, ti, f = _inputs(env_b, go_b)
    with torch.no_grad():
        q_moved, v_moved = moved(si, ti, f)
        q_native, v_native = on_b(si, ti, f)

    assert q_moved.shape == (len(si), env_b.n + 1), "action head must resize to the new graph"
    torch.testing.assert_close(q_moved, q_native, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(v_moved, v_native, rtol=1e-5, atol=1e-6)


def test_rebind_is_reversible(graphs):
    """A -> B -> A must return the original numbers, or sequential training
    silently carries the wrong graph into the next visit."""
    (env_a, go_a), (_, go_b) = graphs
    torch.manual_seed(0)
    q = GraphHeads(go_a, d=16, arch="towers")
    si, ti, f = _inputs(env_a, go_a)
    with torch.no_grad():
        before = q(si, ti, f)[0]
    rebind(q, go_b)
    rebind(q, go_a)
    with torch.no_grad():
        after = q(si, ti, f)[0]
    torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)


def test_rebind_actually_changes_the_graph(graphs):
    """Guard against a rebind that quietly does nothing.

    After rebinding to B, the old graph's state vector no longer fits: B has a
    different reaction count, so passing A's `fired` must fail loudly rather
    than broadcast into a wrong answer. That failure IS the evidence the rebind
    took effect -- a no-op rebind would happily keep accepting A's shape.
    """
    (env_a, go_a), (env_b, go_b) = graphs
    assert env_a.n != env_b.n, "pick two cascades of different size for this test"
    torch.manual_seed(0)
    q = GraphHeads(go_a, d=16, arch="towers")
    si, ti, f_a = _inputs(env_a, go_a)
    with torch.no_grad():
        q(si, ti, f_a)                                        # fine before the rebind
    rebind(q, go_b)
    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        with torch.no_grad():
            q(si, ti, f_a)                                    # A's state, B's graph
    with torch.no_grad():
        out = q(*_inputs(env_b, go_b))[0]                     # B's state, B's graph
    assert out.shape[1] == env_b.n + 1


def test_encoder_state_follows_the_rebind(graphs):
    """`types` is a buffer sized to N; if it is left behind, the encoder indexes
    the previous graph's node types at this graph's node count."""
    (_, go_a), (_, go_b) = graphs
    torch.manual_seed(0)
    q = GraphHeads(go_a, d=16, arch="towers")
    rebind(q, go_b)
    assert q.go is go_b
    assert q.enc.go is go_b
    if hasattr(q.enc, "types"):
        assert len(q.enc.types) == go_b.N
        torch.testing.assert_close(q.enc.types, go_b.types)


def test_check_width_refuses_a_mismatch(graphs):
    (_, go_a), (_, go_b) = graphs
    check_width(go_a, go_b)                                   # same flags -> same width

    class Narrow:
        n_features = go_a.n_features - 1
    with pytest.raises(ValueError, match="feature width"):
        check_width(go_a, Narrow())


def test_pathway_refuses_a_test_cascade_it_trained_on():
    """The measurement is vacuous if a test pathway was trained on, so the CLI
    must refuse rather than report a flattering number."""
    from rl.pathway import main
    with pytest.raises(SystemExit, match="unseen"):
        main(["--train-cascades", A, B, "--test-cascades", B, "--cascades", CASC])


def test_folds_are_disjoint_and_stable():
    """Fold k must name the same held-out pathways at every run seed, and no
    cascade may be both trained on and held out in the same fold."""
    from rl.pathway import folds
    cids = [f"C{i}" for i in range(40)]
    fs = folds(cids, n_folds=4, n_test=4, n_train=12, split_seed=0)
    assert len(fs) == 4
    seen = []
    for train, test in fs:
        assert len(train) == 12 and len(test) == 4
        assert not set(train) & set(test), "a fold trained on its own held-out pathway"
        seen += test
    assert len(set(seen)) == len(seen), "test blocks overlap across folds"
    assert folds(cids, 4, 4, 12, split_seed=0) == fs, "fold split is not deterministic"
    assert folds(cids, 4, 4, 12, split_seed=1) != fs, "split_seed has no effect"


def test_folds_refuse_an_impossible_split():
    from rl.pathway import folds
    with pytest.raises(ValueError, match="only 10 cascades"):
        folds([f"C{i}" for i in range(10)], n_folds=4, n_test=4, n_train=12)
    with pytest.raises(ValueError, match="left to train on"):
        folds([f"C{i}" for i in range(14)], n_folds=3, n_test=4, n_train=12)
