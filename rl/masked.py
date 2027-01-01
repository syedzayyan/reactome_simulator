"""Action masking, as an ABLATION ONLY.

The ladder's agents are penalised for choosing a reaction that cannot fire
(``REWARDS[goal]["invalid"]``), never prevented from choosing it. That is
deliberate and is the point of the task: which reactions are enabled in a
given scenario is *the thing the agent has to infer*, so an agent handed the
enabled set at every step has been handed a large part of the answer. See
methods section 10.

The design guide this project's agent draws on recommends the opposite --
mask invalid actions rather than penalise them, reporting that penalties
"generally perform worse" and are hardest to learn from exactly when most of
the action space is invalid, which is the case here (well over 90% of the
reactions are unfireable at step 1). Rather than leave that disagreement
implicit, this wrapper makes the masked agent a rung of the ladder, marked as
an oracle next to ``random_legal`` and ``stop_or_wild_type``.

So: a number for anyone who asks "what if you had masked?", which cannot be
mistaken for a competitor, because it reads the simulator's own answer at
every step.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .env import CascadeEnv


class MaskedPolicy(nn.Module):
    """Wraps a policy so unfireable reactions score -inf. ORACLE: see module docstring.

    The attribute is named ``net`` because ``tasks.alignment_accuracy`` and
    ``ppo.AffordPolicy`` already unwrap that name, so a wrapped model stays
    usable everywhere a bare one is.
    """

    # ladder.py reads this off the policy object (not its name) to star the row
    # and print the "uses ground truth the agent never sees" footnote.
    oracle = True

    def __init__(self, net: nn.Module, env: CascadeEnv):
        super().__init__()
        self.net = net
        self.env = env

    def forward(self, si, ti, fired, **kw):
        out = self.net(si, ti, fired, **kw)
        if not (isinstance(out, tuple) and len(out) == 2):
            return out                      # return_all / return_towers: not the rollout path
        logits, value = out
        n = self.env.n
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[:, n] = True                   # STOP is always available
        for b in range(logits.shape[0]):
            f = frozenset(torch.nonzero(fired[b], as_tuple=True)[0].tolist())
            sc = self.env.scenarios[int(si[b])]
            legal = self.env.enabled(f, sc)
            if legal:
                mask[b, torch.tensor(sorted(legal), dtype=torch.long)] = True
        return logits.masked_fill(~mask, float("-inf")), value
