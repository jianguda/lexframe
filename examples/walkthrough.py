"""Read, attribute and steer SmolLM3 predictions, then compare two lenses."""

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import lexframe as lf
from lexframe._basis import _head_geometry, native_metric_chol
from lexframe._model import final, label_id
from lexframe._transport import Prefix, step as native_step
from lexframe.baselines import JacobianLens, LogitLens

name = "HuggingFaceTB/SmolLM3-3B"
model = AutoModelForCausalLM.from_pretrained(name, device_map="cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(name)
# the whole training split: the calibration takes 1024 blocks of 256 tokens spread evenly over it
texts = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]

frame = lf.Frame(model, tokenizer).calibrate(texts)
print(frame, frame.num_layers)

text = "The Eiffel Tower is located in the city of"
answer, rival = " Paris", " London"
pair = [answer, rival]
L = frame.num_layers
names = lambda ids: [tokenizer.decode([int(i)]) for i in ids]  # noqa: E731
answer_id = tokenizer.encode(answer, add_special_tokens=False)[0]

# 1. Read the layers.
trace = frame.trace(text)  # every layer at the last position; index it by layer
logp = trace.logits().log_softmax(-1).cpu()  # [layer, vocabulary]
kl = (logp[L].exp() * (logp[L] - logp)).sum(-1)
top = logp.topk(3)
for layer in trace.layers:
    print(layer, names(top.indices[layer]), top.values[layer].exp().numpy().round(2), round(float(kl[layer]), 2))
tops = (top.indices[:, 0] == answer_id).numpy()
decided = int(np.argmax(tops)) if tops.any() else -1
print("the answer first tops the logits at layer", decided if decided >= 0 else None)
lp_answer = logp[:, answer_id].numpy()
print("probability of the answer per layer", np.exp(lp_answer).round(3))
step = np.diff(lp_answer)  # difference between successive calibrated readings
print("the layers that raise it most", np.argsort(-step)[:3], step[np.argsort(-step)[:3]].round(3))

# 2. Read label bases and state components.
at = min(max(decided, L // 2), L - 1)  # from mid-depth on
state = trace[at]
bases = state.basis(pair)  # [label, hidden]
print("logits", state.logits(pair))
size, cosine = bases.norm(dim=-1) / state.vector.norm(), torch.cosine_similarity(bases, state.vector, dim=-1)
print("Euclidean basis size (in state norms)", size, "cosine with the state", cosine)
c = state.logits().double()
reconstructed = state.compose(c)
print("reconstructed state logits", state.project(reconstructed, pair))
write = state.vector - trace[at - 1].vector  # what layer at - 1 wrote at the last position
contributions = state.project(torch.stack([trace[at - 1].vector, write]), pair)
print("previous state and write contributions", contributions, "sum", contributions.sum(0))

# gradients for the same final logits at each suffix state
selection = state._selection
native = frame._m
prefix = Prefix(native, selection._xs)
position = state.position
states = [h[0, position] for h in selection._xs[at:]]
head = _head_geometry(frame)
chol = native_metric_chol(frame, head)

# write decomposition at the destination and angular change from the source
previous = trace[at - 1].vector.double() @ chol
delta_h = write.double() @ chol
current = states[0].double() @ chol
beta = (current @ delta_h) / current.square().sum()
radial = beta * states[0].double()
components = torch.stack((write.double() - radial, radial))
unit = previous / previous.norm()
parallel = unit @ delta_h
perpendicular = (delta_h - parallel * unit).norm()
radius = torch.hypot(previous.norm() + parallel, perpendicular)
angle = torch.atan2(perpendicular, previous.norm() + parallel).rad2deg()
print("reconstructed and measured radius, turn in degrees", float(radius), float(current.norm()), float(angle))


def next_vector(h, layer):
    return native_step(native, layer, h[None, None], prefix, [position])[0, 0]


nodes = [states[0].detach().requires_grad_(True)]
for layer, observed in enumerate(states[1:], at):
    value = next_vector(nodes[-1], layer)
    nodes.append(observed + (value - value.detach()))  # traced state with the native derivative
nodes[-1] = nodes[-1].float()
rows = head.rows([label_id(native, label) for label in pair]).float()
gradients = torch.stack(torch.autograd.grad(final(native, nodes[-1]), nodes, rows, is_grads_batched=True)).double()
gradient = gradients[0].float()
contrast = gradients[:, 0] - gradients[:, 1]
print("write components (angular, radial) for", pair)
print("projected logit readings", state.project(components, pair))
print("first-order output logit responses", components @ gradients[0].T)

# radial displacement carried into successive blocks
scale = beta
angular_parts = []
for layer, (x, y) in enumerate(zip(states, states[1:]), at):
    _, pushed = torch.autograd.functional.jvp(lambda h: next_vector(h, layer), x, x)
    pushed, y = pushed.double(), y.double()
    y_h = y @ chol
    gain = ((pushed @ chol) @ y_h) / y_h.square().sum()
    angular_parts.append(scale * (pushed - gain * y))
    scale = scale * gain
first_responses = (torch.stack(angular_parts) * contrast[1:]).sum(-1)
terminal_response = scale * (contrast[-1] @ states[-1].double())
current_response = contrast[0] @ radial
print("first angular responses by destination layer", list(range(at + 1, L + 1)), first_responses)
print("terminal radial response", float(terminal_response))

epsilon = 0.02
delta = epsilon * radial
plus, minus = state + delta, state - delta
logit_change = plus[-1].logits(pair).double() - minus[-1].logits(pair).double()
finite_response = (logit_change[0] - logit_change[1]) / (2 * epsilon)
print("suffix sum, current-layer response, finite estimate",
      float(first_responses.sum() + terminal_response), float(current_response), float(finite_response))

# 3. Measure the effect of removing block and sublayer writes.
words = names(tokenizer.encode(text, add_special_tokens=False))
base = float(trace[L].logits([answer])[0])
effect = np.array([[base - float(trace[k].ablate(part)[L].logits([answer])[0]) for part in ("all", "attention", "mlp")]
                   for k in range(1, L + 1)])  # [layer j, part]: removing layer j's whole write, its attention part, its MLP part
whole, attn, mlp = effect.T
best = whole.argsort()[::-1][:3]
print("layers", best, "whole", whole[best].round(2), "attn", attn[best].round(2), "mlp", mlp[best].round(2))
print("first-order output response along each basis", (gradient @ bases.T).round(decimals=3))
midpoint = (state - 0.5 * write)[at]
mid_gradient = midpoint.gradient(pair)
removed = state.ablate()[-1].logits(pair)
observed = trace[-1].logits(pair) - removed
print("candidate gap from the block write (start, midpoint, exact)",
      float(contrast[0] @ write.double()), float((mid_gradient[0] - mid_gradient[1]) @ write),
      float(observed[0] - observed[1]))

# 4. Measure the effect of removing attention sources.
j = int(attn.argmax())  # the layer whose attention wrote most of the answer
taken = [base - float(trace[j + 1].ablate(source=p)[L].logits([answer])[0]) for p in range(len(words))]
print(f"layer {j}'s attention, by source", [(words[p], round(v, 2)) for p, v in sorted(enumerate(taken), key=lambda x: -abs(x[1]))[:3]])

# 5. Steer the prediction.
moved = state.steer({answer: -4, rival: 4})
change = moved[L].logits(pair) - trace[L].logits(pair)
size = (moved[at].vector - state.vector).norm() / state.vector.norm()  # the move, relative to the state
print(moved, "change", change, "move", size)
print("model", names(moved[L].logits().topk(5).indices), "layer", at + 1, names(moved[at + 1].logits().topk(5).indices))
again = moved[at + 1].steer({answer: 2})  # a moved run can be steered again at a later layer
print("steered twice", names(again[L].logits().topk(5).indices))

# 6. Compare the logit lens and Jacobian lens.
methods = {
    "logit lens": LogitLens(model, tokenizer),
    "Jacobian lens": JacobianLens(model, tokenizer).fit(texts[:1000], size=32),  # more sequences fit the lens better
}
for title, lens in methods.items():
    top = lens.state(text)[:, -1].logits().softmax(-1).cpu().topk(3)
    print(title)
    for layer in trace.layers:
        print(layer, names(top.indices[layer]), top.values[layer].numpy().round(2))
