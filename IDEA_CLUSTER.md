# The idea-cluster extension point

The backbone is fixed and stays fixed. Your idea cluster (bank + router +
branches + condenser) plugs into ONE place: the token-level module of every
block, currently the dense FFN.

## Contract (see substrate/ffns.py)

```python
register_ffn("idea_cluster", IdeaCluster)      # once, at import time

forward(h_norm, h_stream, return_stats=False) -> delta [B, L, d]
```

- `h_norm`  [B,L,d] — RMSNorm'd input (the standard FFN input)
- `h_stream` [B,L,d] — the full residual stream at this point in the block:
  this is your branch point. Branch FROM here.
- return the **delta** only; the block adds it (`h = h + delta`). For the
  condenser design: compute your branch megastate inside the module and return
  the condensed delta as the module output.
- `return_stats=True` must also work — emit scalars/tensors for logging
  (router entropy, branch MI measurements, condenser attention entropy).
  `model.forward_with_stats(ids)` collects them per block.

## Wiring it in

1. Create `substrate/idea_cluster.py` with your module; at the bottom:
   `register_ffn("idea_cluster", lambda d_model, seq_len, **kw: IdeaCluster(...))`
2. Import it once — add `from . import idea_cluster  # noqa` in
   `substrate/__init__.py` (or in scripts/train.py).
3. Set in the config:

```yaml
model:
  ffn: idea_cluster
  ffn_kwargs: { n_ideas: 4096, top_k: 8, branch_depth: 2 }
```

Nothing else changes: trainer, data, checkpointing, eval, generation all treat
it as a black-box module.

## Rules of the road (from our design discussion)

- Keep the dense path: the cluster should be an *additive* branch on top of a
  (possibly downsized) dense FFN, not a replacement — bottleneck tax otherwise.
- The falsification experiment comes first, at small scale: condenser vs
  weighted-sum merge at matched FLOPs, plus the MI litmus (condenser attention
  weights vs router choices vs branch contents). `return_stats` is where those
  numbers come from.
- Do not touch attention/KV — branch in the FFN half of the block only. That
  keeps activation memory flat and the cache unchanged.
