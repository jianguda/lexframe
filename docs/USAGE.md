# Usage

`Frame` holds a loaded Hugging Face causal LM and its
calibration. A `Trace` follows one token position across layers; a `State` selects one layer at that position.

| Frame member | Result |
|---|---|
| `Frame(model, tokenizer=None)` | Wrap the loaded model; a tokenizer is required for text inputs and string labels |
| `frame.config(...)` | Update calibration settings and return the Frame |
| `frame.calibrate(texts)` | Calibrate on unlabelled strings or batches of token-ID tensors; return the Frame |
| `frame.trace(text, position=-1)` | Run one string or token-ID sequence and follow the selected position |
| `frame.num_layers` | Number of model blocks; this index is the final native state |

Set the position once in `frame.trace`; negative indices count from the end. `trace[layer]` gives a State.
`trace[slice]` or `trace[[indices]]` gives a Trace, with layers in increasing order and without duplicates.
Indices address the current selection; layer 0 is the embedding. `trace.layers` and `trace.position` report the selected indices.
`trace.at(position)` follows another token in the same run, retaining selected layers and previous interventions without another forward pass.
All hidden vectors, including the final layer's, are before final normalization.

| State member | Result |
|---|---|
| `layer`, `position` | Resolved layer and token position |
| `vector` | Native hidden vector `[hidden]` |
| `logits(labels=None)` | Geometric logits `[label]`, equal to the model's centered output at the final layer |
| `basis(labels=None)` | Native label basis vectors `[label, hidden]` |
| `compose(coefficients)` | Combine `[..., vocabulary]` label weights into `[..., hidden]` vectors |
| `project(hidden, labels=None)` | Read `[..., hidden]` vectors in this State's frame, returning `[..., label]` |
| `gradient(labels)` | True centered-output-logit derivatives `[label, hidden]`, with context fixed |
| `steer({label: change})` | Target changes in centered output logits; return a Trace |
| `ablate(part="all", source=None)` | Remove a block, sublayer or source contribution; return a Trace |
| `state + delta`, `state - delta` | Add or subtract a hidden-vector change and return a Trace |

Trace exposes `vector`, `logits`, `gradient` and `basis` with a leading layer axis. Select one State for composition,
projection or intervention. Labels are nonnegative token IDs or strings identifying one vocabulary entry; multi-token labels
are refused. `None` selects the full vocabulary for readings, bases and projections; `gradient` requires explicit labels.
An empty label list gives an empty label axis. The last axis contains labels: `logits().softmax(-1)` gives vocabulary probabilities;
applying softmax to selected labels renormalizes over that subset.

`basis` returns label vectors; `compose` combines them; `project` reads hidden vectors in the same State's frame.
A label's vector is independent of which other labels are requested. `compose` accepts dense vocabulary weights or a sparse
`{label: scalar}` mapping. `compose` and `project` keep the State fixed and preserve gradients with respect to their inputs.
They support leading batch dimensions, so several hidden components can be read together. For a complete Trace,
read the previous state and a block's write in the same frame:

```python
state = trace[16]
previous = trace[15].vector
write = state.vector - previous
contributions = state.project(torch.stack([previous, write]), labels)
contributions.sum(0)  # state.logits(labels), up to rounding
```

These are additive readings, not causal effects. A coefficient vector need not survive `project(compose(coefficients))`.
Split the write in the fixed output metric using the full vocabulary for `beta`. Compare its readings and true responses.

```python
c = state.logits().double()
beta = (c @ state.project(write).double()) / c.square().sum()
radial = beta * state.vector.double()
components = torch.stack((write.double() - radial, radial))
readings = state.project(components, labels)
responses = components @ state.gradient(labels).double().T
```

The angular and radial rows sum to the full-write projection and true derivative in their respective results. Subtract two
label entries to get a candidate logit difference. Compare the start and midpoint estimates with the actual write removal.

```python
delta = -write
predicted = state.gradient(labels) @ delta
midpoint = (state + 0.5 * delta)[state.layer]
midpoint_estimate = midpoint.gradient(labels) @ delta
moved = state + delta
observed = moved[-1].logits(labels) - trace[-1].logits(labels)
```

The walkthrough follows the radial write through the actual suffix using one backward pass and one JVP per block. The angular
contributions and final radial remainder sum to the starting state's true radial response. Check the sum in FP32 with a
centered finite difference.

```python
eps = 0.02
plus = (state + eps * radial)[-1].logits(labels).double()
minus = (state - eps * radial)[-1].logits(labels).double()
change = plus - minus
finite_response = (change[0] - change[1]) / (2 * eps)
```

Interventions return all layers at the same token position. Previous moves remain in effect, and another layer can be selected
from the returned Trace for a further intervention. Other positions at the changed layer stay fixed; later causal states may change.
For a move made from an already moved State, measure the difference against that run's final logits.

`steer` requests changes in centered logits, not probabilities. It keeps the Euclidean state norm and minimizes KL change among
untargeted output labels. The target tolerance is 2%; unreachable targets may stop short with a warning. Inspect the returned
output to measure what was achieved. An empty or all-zero request leaves the run unchanged.

At State layer `k`, `ablate()` removes block `k-1`'s write; layer 0 has no preceding block. `part` can be `all`, `attention` or `mlp`.
`source` selects one source token's attention contribution and requires accessible attention weights and an `o_proj` output
projection. Negative source indices count backward through the visible prefix, with `-1` selecting the current token.
Source ablation is refused when those do not reconstruct the attention write, as with unsupported attention sinks.

Configure calibration before calling `calibrate`:

| Setting | Default | Effect |
|---|---|---|
| `samples` | 64 | Integration points for logits; more points improve accuracy at proportional cost |
| `size` | 1024 | Calibration sequences |
| `length` | 256 | Tokens per calibration sequence |
| `cache` | `$LEXFRAME_CACHE` or `~/.cache/lexframe` | Calibration folder; `None` disables disk caching |
| `progress` | True | Show calibration progress |

Calibration samples blocks across the supplied texts, so pass a representative corpus. Positions beyond `length` use statistics
from the last positions seen. Calibrations are cached and reused for matching model weights and data.
Intermediate logits and bases require calibration; true gradients, interventions and final-layer readings/bases do not.
After changing model weights, recalibrate and create new traces.

Readings are deterministic at fixed settings. More selected layers and integration points increase reading cost;
a full-vocabulary basis uses `4 × vocabulary × hidden` bytes per State for the result alone. Request selected labels or use
`compose`/`project` when the full basis is unnecessary. Results are float32, but derivatives retain the model body's precision;
equivalent basis, composition and projection calculations can differ more with bf16/float16 bodies. Use a float32 model when
checking these identities closely. Basis operations require CPU or CUDA, final RMSNorm,
LayerNorm or Identity, a full-column-rank centered output head, nonzero normalization gains, and nonzero state and reading.
Final-logit softcapping is unsupported.
Calibration checks native logits. For recurrent mixers such as Qwen3.5's Gated DeltaNet, `ablate(part="attention")`
removes the full mixer write.

The optional lenses keep their own `[layer, position]` interface and return derivatives of lens readings:

```python
from lexframe.baselines import LogitLens, JacobianLens

LogitLens(model, tokenizer).state(text)[:, -1].logits(labels)
JacobianLens(model, tokenizer).fit(texts, size=100).state(text)[:, -1].logits(labels)
```

The Jacobian lens requires a separate fit and can be expensive. Install `pip install "lexframe[demo]"` for example dependencies.
