"""Alternative encoders for the model ladder: GCN, GAT and RGCN, from PyG.

The ladder's point is a comparison, and a comparison is only worth making if
everything but the thing compared is held fixed. So these are **encoders only**:
they consume the same ``GraphObs`` features, honour the same per-scenario edge
masks, and plug into the same ``GraphHeads`` action / STOP / value heads as the
agent's own encoder (``rl/gnn.py``). Swapping one in changes the message
passing and nothing else, which is what makes "does relation-awareness matter?"
answerable.

    from rl.encoders import PyGEncoder
    from rl.gnn import GraphHeads
    model = GraphHeads(go, d=32, encoder=PyGEncoder(go, d=32, kind="rgcn"))

Three kinds, in order of how much of the graph's structure they are allowed to
see:

``gcn``   every relation collapsed to one edge type. The control: the cascade's
          semantics live almost entirely in the relation types (an `input` edge
          and an `inhibits` edge mean opposite things), so this measures how far
          topology alone gets you. Expect it to be poor; that is the result.
``gat``   the same collapse, with attention over neighbours. Separates "needs
          relations" from "needs weighting of neighbours".
``rgcn``  one weight matrix per relation (Schlichtkrull et al. 2018) -- the
          heterogeneous graph done properly, and the closest of the three to
          what ``rl/gnn.py`` does by hand.

**Batching.** A ``GraphObs`` batch is B copies of ONE graph with different node
features, while PyG wants one big graph. The B copies are laid out as disjoint
blocks (node i of batch b becomes b * N + i) and the edge list is repeated with
that offset, which is exactly what ``torch_geometric.data.Batch`` would build,
without the per-item Data objects. The offset edge list is cached per batch
size, since it only depends on B.

**Edge masks are not optional.** ``go.edge_mask(si, rels)`` zeroes the edges
touching a node that is detached in that scenario (the unwired newgene / drug
nodes). Dropping it would hand these encoders information the agent's own
encoder does not get -- the leak that was found and fixed in 2026-11-20 -- so
masked edges are removed from the batched edge list per batch element.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_obs import RELATIONS, GraphObs

KINDS = ("gcn", "gat", "rgcn")


class PyGEncoder(nn.Module):
    """(X [B, N, F], si) -> (H [B, N, d], T), the ``rl.gnn.Encoder`` contract.

    ``T`` is the towers output, which only the two-tower architecture has; it
    is returned as ``H`` so that alignment-free callers work unchanged. The
    alignment loss is meaningless here and must not be used with these.
    """

    def __init__(self, go: GraphObs, d: int = 32, kind: str = "rgcn", n_layers: int = 4,
                 heads: int = 2, dropout: float = 0.0):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
        try:
            from torch_geometric.nn import GATConv, GCNConv, RGCNConv
        except ImportError as e:                      # pragma: no cover - env-dependent
            raise ImportError("rl.encoders needs torch-geometric: uv sync --extra gnn") from e
        # `go` is the DEFAULT graph, not the only one. The edge list is read
        # from whichever GraphObs is passed to forward, so one trained model
        # can be applied to a cascade it has never seen -- which the
        # held-out-pathway task needs and an encoder holding its own edge
        # buffers cannot do. (The agent's own RelLayer already works this way;
        # these did not until 2027-01-01, which would have made the vanilla
        # rows of the model ladder untransferable by construction.)
        #
        # What must match across graphs is the FEATURE WIDTH, since `inp` is a
        # fixed Linear: go.n_features is 42 on every cascade in the corpus, as
        # it is built from global one-hots, and stays constant as long as no
        # optional protein / drug feature block is added on one graph and not
        # another.
        self.go, self.d, self.kind, self.dropout = go, d, kind, dropout
        self.rel_idx = list(range(len(RELATIONS)))
        self.n_rel = len(self.rel_idx)
        self.inp = nn.Linear(go.n_features, d)
        if kind == "gcn":
            self.convs = nn.ModuleList([GCNConv(d, d, add_self_loops=True) for _ in range(n_layers)])
        elif kind == "gat":
            if d % heads:
                raise ValueError(f"d={d} must be divisible by heads={heads}")
            self.convs = nn.ModuleList([GATConv(d, d // heads, heads=heads, dropout=dropout)
                                        for _ in range(n_layers)])
        else:
            self.convs = nn.ModuleList([RGCNConv(d, d, num_relations=self.n_rel) for _ in range(n_layers)])
        self._cache: dict = {}

    def _batched_edges(self, go: GraphObs, B: int, mask: torch.Tensor | None):
        """Edge list over B disjoint copies of `go`'s graph, masked per copy.

        -> (edge_index [2, E'], edge_type [E'] or None). Cached per (graph,
        batch size) when no scenario in the batch detaches anything, which is
        the common case.
        """
        src0, dst0, rel0, _ = go.edges_for(self.rel_idx)
        N, E = go.N, src0.numel()
        key = (id(go), B)
        if mask is None and key in self._cache:
            return self._cache[key]
        off = (torch.arange(B, device=src0.device) * N).repeat_interleave(E)
        src = src0.long().repeat(B) + off
        dst = dst0.long().repeat(B) + off
        rel = rel0.long().repeat(B)
        if mask is not None:
            keep = mask.reshape(-1).to(torch.bool)
            src, dst, rel = src[keep], dst[keep], rel[keep]
        out = (torch.stack([src, dst]), rel if self.kind == "rgcn" else None)
        if mask is None:
            self._cache[key] = out
        return out

    def forward(self, X: torch.Tensor, si: torch.Tensor | None = None, extra_out: dict | None = None,
                go: GraphObs | None = None, extra_detach: torch.Tensor | None = None):
        # Same signature as rl/gnn.py's Encoder so either can stand in the same
        # GraphHeads. These have no soft links, so there is no link head for a
        # decoupled pass to supervise: say so rather than silently ignoring it.
        if extra_detach is not None and len(extra_detach):
            raise ValueError(f"extra_detach is for the soft-link pass; the {self.kind!r} encoder "
                             "has no link head. Use --arch towers (or flat) with --link-decouple.")
        go = go if go is not None else self.go
        B, N, _ = X.shape
        mask = go.edge_mask(si, self.rel_idx) if si is not None else None
        ei, et = self._batched_edges(go, B, mask)
        H = F.relu(self.inp(X)).reshape(B * N, self.d)
        for conv in self.convs:
            H = conv(H, ei, et) if et is not None else conv(H, ei)
            H = F.relu(H)
            if self.dropout and self.kind != "gat":       # GATConv does its own
                H = F.dropout(H, self.dropout, self.training)
        H = H.reshape(B, N, self.d)
        return H, H


def build(go: GraphObs, kind: str, d: int = 32, **kw):
    """`kind` -> an encoder, including the agent's own two under their names.

    One place that knows every row of the model ladder, so the ladder and the
    sweep cannot disagree about what a name means.
    """
    if kind in ("towers", "flat"):
        from .gnn import Encoder
        return Encoder(go, d, kind, **kw)
    if kind in KINDS:
        return PyGEncoder(go, d=d, kind=kind, **kw)
    raise ValueError(f"unknown encoder {kind!r}; have {('towers', 'flat') + KINDS}")


__all__ = ["PyGEncoder", "KINDS", "build"]
