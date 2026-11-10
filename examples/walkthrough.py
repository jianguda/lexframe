"""Read, attribute and steer SmolLM3 predictions, then compare two lenses."""

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import lexframe as lf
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
reconstructed = state.compose(state.logits())
print("reconstructed state logits", state.project(reconstructed, pair))
write = state.vector - trace[at - 1].vector  # what layer at - 1 wrote at the last position
contributions = state.project(torch.stack([trace[at - 1].vector, write]), pair)
print("previous state and write contributions", contributions, "sum", contributions.sum(0))

# 3. Measure the effect of removing block and sublayer writes.
words = names(tokenizer.encode(text, add_special_tokens=False))
base = float(trace[L].logits([answer])[0])
effect = np.array([[base - float(trace[k].ablate(part)[L].logits([answer])[0]) for part in ("all", "attention", "mlp")]
                   for k in range(1, L + 1)])  # [layer j, part]: removing layer j's whole write, its attention part, its MLP part
whole, attn, mlp = effect.T
best = whole.argsort()[::-1][:3]
print("layers", best, "whole", whole[best].round(2), "attn", attn[best].round(2), "mlp", mlp[best].round(2))
g = state.gradient(pair)  # [label, hidden], the model's own output derivatives
print("first-order output response along each basis", (g @ bases.T).round(decimals=3))
print(f"what layer {at - 1}'s write gave the answer: first order {float(g[0] @ write):+.3f}, exact {whole[at - 1]:+.3f}")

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
