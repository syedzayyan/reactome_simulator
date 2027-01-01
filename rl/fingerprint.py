"""Tie a checkpoint to the graph it was trained on.

A checkpoint is a bare ``state_dict`` of per-node and per-reaction tensors. It
carries no record of WHICH graph those positions refer to, so loading it
against a different build of ``data/cascades/cascades.pkl`` is only caught when
a tensor's length happens to differ. Node count is a weak check and node
identity is what actually matters: a build that renames, reorders or swaps
nodes while keeping the count loads cleanly and scores nonsense, with nothing
to say so.

This is not hypothetical. On 2027-01-01, scoring the mask ablation locally hit
four cascades whose checkpoints would not load -- 143 vs 140, 408 vs 406, 101
vs 100 and 73 vs 101 nodes -- because this machine's cascade build was dated
2026-10-23 while the checkpoints came from 2026-12-31, and ``data/`` is
gitignored so the build was never versioned. Three of those four had been
scored in the published sweep. The eight that did load reproduced the cluster
to four decimals, so most of the corpus was fine -- which is the problem: the
failure is silent and selective, and the shape check caught only the cases
where the count moved.

So the fingerprint covers the ordered node labels, not just the counts. Same
graph -> same digest; any reordering, renaming or substitution -> a different
one.
"""
from __future__ import annotations

import hashlib
import json
import warnings

import torch

FINGERPRINT_KEY = "graph_fingerprint"
STATE_KEY = "state_dict"


def graph_fingerprint(go) -> str:
    """A digest of the graph a GraphObs was built on.

    Hashes ``go.nodes`` in order -- reactions first, then entities, exactly the
    ordering the model's per-node tensors are indexed by -- plus the shape
    triple. Feature width is included because a checkpoint trained with an
    optional feature block (drug fingerprints, for instance) is not
    interchangeable with one trained without it.
    """
    payload = json.dumps({
        "nodes": [str(x) for x in go.nodes],
        "n_react": int(go.n_react),
        "n_features": int(go.n_features),
    }, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def save_checkpoint(path: str, model, go) -> None:
    """Save a state_dict WITH the fingerprint of the graph it was trained on."""
    torch.save({STATE_KEY: model.state_dict(), FINGERPRINT_KEY: graph_fingerprint(go)}, path)


def load_checkpoint(path: str, model, go, strict: bool = True) -> str:
    """Load a checkpoint into `model`, refusing one trained on another graph.

    -> the checkpoint's fingerprint, or "" for one saved before fingerprinting.

    ``strict=False`` downgrades a mismatch to a warning, for deliberately
    scoring a checkpoint across graphs (the held-out-pathway task, where a
    different graph is the whole point).

    Checkpoints saved before this existed are bare state_dicts. Those still
    load -- all 459 of the 2026-12-31 corpus are of that form -- but they
    cannot be verified, so they warn. Re-train or re-save to get a checked one.
    """
    obj = torch.load(path, map_location="cpu")
    if not (isinstance(obj, dict) and STATE_KEY in obj):
        warnings.warn(
            f"{path} predates graph fingerprinting: it cannot be checked against the graph "
            "being scored. A build whose node COUNT matches but whose node IDENTITY differs "
            "will load cleanly here and score nonsense.",
            RuntimeWarning, stacklevel=2)
        model.load_state_dict(obj)
        return ""
    want = graph_fingerprint(go)
    got = obj.get(FINGERPRINT_KEY, "")
    if got and got != want:
        msg = (f"{path} was trained on a different graph: checkpoint {got}, current {want}. "
               "The cascade build has changed since this was trained -- check that "
               "data/cascades/cascades.pkl matches the one the run used (it is gitignored, "
               "so it is not versioned with the code).")
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    model.load_state_dict(obj[STATE_KEY])
    return got
