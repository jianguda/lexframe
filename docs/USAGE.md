# Usage

`Frame` holds a loaded Hugging Face causal LM and its calibration. A `Trace` follows one token position
across layers. A `State` selects one layer at that position.

| Frame member | Result |
|---|---|
| `Frame(model, tokenizer=None)` | Wrap the model. Supply a tokenizer for text inputs and string labels |
| `frame.config(...)` | Update calibration settings and return the frame |
| `frame.calibrate(texts)` | Calibrate on unlabelled strings or batches of token IDs and return the frame |
| `frame.trace(text, position=-1)` | Run one string or token-ID sequence and follow the selected position |
| `frame.num_layers` | Number of model blocks and index of the final state |

```python
import torch
import lexframe as lf

frame = lf.Frame(model, tokenizer).calibrate(texts)
text = "The Eiffel Tower is located in the city of"
trace = frame.trace(text)
labels = trace[-1].logits().topk(2).indices.tolist()
scores = trace.logits(labels)
```

`frame.trace` follows the last token by default. Negative indices count from the end.
`trace[layer]` gives a State. `trace[1:4]` or `trace[[1, 3]]` gives a Trace. List indices must be strictly increasing.
Indices address the current selection. Layer 0 is the embedding in a full trace.
`trace.layers` and `trace.position` report the selected indices.
`trace.at(position)` follows another token in the same run and keeps the selected layers and previous interventions.
All hidden vectors, including the final layer's, are before final normalization.

| State member | Result |
|---|---|
| `layer`, `position` | Resolved layer and token position |
| `vector` | Native hidden vector `[hidden]` |
| `logits(labels=None)` | Geometric logits `[label]`, equal to the model's centered output at the final layer |
| `basis(labels=None)` | Native label basis vectors `[label, hidden]` |
| `compose(coefficients)` | Combine `[..., vocabulary]` label weights into `[..., hidden]` vectors |
| `project(hidden, labels=None)` | Read `[..., hidden]` vectors in this State's frame, returning `[..., label]` |
| `gradient(labels)` | Derivatives of centered output logits `[label, hidden]` with context fixed |
| `steer({label: change})` | Target changes in centered output logits and return a Trace |
| `ablate(part="all", source=None)` | Remove a block, sublayer or source contribution and return a Trace |
| `state + delta`, `state - delta` | Add or subtract a hidden-vector change and return a Trace |

A Trace exposes `vector`, `logits`, `gradient` and `basis` with a leading layer axis. Select one State for
composition, projection or intervention. Labels are nonnegative token IDs or strings that each encode one token.
Omit `labels` to read the full vocabulary with `logits`, `basis` and `project`. `gradient` requires explicit labels.
Use `trace.logits().softmax(-1)` for vocabulary probabilities. Applying softmax to selected labels
renormalizes over that subset.

`basis` returns the vectors for the requested labels. `compose` combines them using dense vocabulary weights
or a sparse `{label: scalar}` mapping. `project` reads hidden vectors in the same state's frame.
Both operations preserve leading batch dimensions and gradients with respect to their inputs.

For example, project the previous state and the block's write together. Their readings sum to `state.logits(labels)`.

```python
state = trace[1]
previous = trace[state.layer - 1].vector
write = state.vector - previous
parts = state.project(torch.stack([previous, write]), labels)
direction = state.compose({labels[0]: 1.0, labels[1]: -1.0})
restored = state.compose(state.logits())
```

To split the write into angular and radial components, compute `beta` over the full vocabulary.
Compare each component's reading with its first-order effect on the output.

```python
c = state.logits()
beta = (c @ state.project(write)) / c.square().sum()
radial = beta * state.vector
components = torch.stack((write - radial, radial))
readings = state.project(components, labels)
responses = components @ state.gradient(labels).T
```

Compare the initial and midpoint estimates with the actual effect of removing the write.

```python
delta = -write
predicted = state.gradient(labels) @ delta
midpoint = (state + 0.5 * delta)[state.layer]
midpoint_estimate = midpoint.gradient(labels) @ delta
moved = state + delta
observed = moved[-1].logits(labels) - trace[-1].logits(labels)
```

Interventions return all layers at the same token position. You can select another state from the returned trace
and intervene again. Previous moves stay in effect. For a change at an earlier token, compare
`moved.at(-1)[-1].logits(labels)` with `trace.at(-1)[-1].logits(labels)` to check the effect on the last token.

`state.steer({labels[0]: -0.1, labels[1]: 0.1})` requests changes in centered output logits.
Steering keeps the Euclidean state norm fixed and minimizes KL among untargeted labels.
If the solver warns that a target fell outside the 2% tolerance, check the returned trace for the achieved changes.

At layer `k`, `state.ablate()` removes the write of block `k-1`. Layer 0 has no preceding block.
Use `part="attention"` or `part="mlp"` to remove a single contribution. For recurrent layers, `"attention"`
removes the mixer write. To remove one token's attention contribution, leave `part` at its default and pass
`source`. Negative indices count back through the visible prefix, so `source=-1` selects the current token.
Source ablation requires attention weights and an output projection that reconstruct the write by source.

Call `frame.config(...)` before `calibrate` to change these settings.

| Setting | Default | Effect |
|---|---|---|
| `samples` | 64 | Paths averaged per reading |
| `size` | 1024 | Sequences sampled from texts |
| `length` | 256 | Tokens per sampled sequence |
| `cache` | `$LEXFRAME_CACHE` or `~/.cache/lexframe` | Set a folder or use `None` to disable caching |
| `progress` | `True` | Show calibration progress |

Supply a representative corpus with enough text for at least one sequence of `length` tokens.
Positions beyond the calibration range use the last available position offset.
Matching weights and data reuse the cached fit. To extend a corpus of token IDs, pass the original batches
followed by the new batches to the same frame. After editing weights, recalibrate and create fresh traces.

Gradients, interventions, final-layer readings and readings at position zero work without calibration.
Basis operations require a centered head of full column rank, nonzero normalization gains and a nonzero
state and reading. Final-logit softcapping is unsupported.

The optional lenses use `[layer, position]` indexing. Their gradients differentiate the lens readings.

```python
from lexframe.baselines import LogitLens, JacobianLens

LogitLens(model, tokenizer).state(text)[:, -1].logits(labels)
JacobianLens(model, tokenizer).fit(texts, size=100).state(text)[:, -1].logits(labels)
```

See [Mechanism](MECHANISM.md) for the derivations and the [walkthrough](../examples/walkthrough.py) for a complete example.
