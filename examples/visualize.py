"""Plot layer readings, basis angles, attribution, steering and lens comparisons."""

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import lexframe as lf
from lexframe.baselines import JacobianLens, LogitLens

name = "HuggingFaceTB/SmolLM3-3B"
model = AutoModelForCausalLM.from_pretrained(name, device_map="cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(name)
texts = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]

frame = lf.Frame(model, tokenizer).calibrate(texts)

# tokens in any script: a CJK font, where one is installed, covers the characters the default font lacks
cjk = sorted({f.name for f in font_manager.fontManager.ttflist if "CJK" in f.name}, key=lambda n: "SC" not in n)
plt.rcParams["font.family"] = ["DejaVu Sans", *cjk[:1]]
# beige to orange, light enough for black text
sand = ListedColormap(plt.colormaps["YlOrBr"](np.linspace(0, 0.55, 256)))


def label(token: str, quote: bool = True, width: int = 12) -> str:
    """Format a token for a plot label."""
    text = repr(token)[1:-1]
    text = text[: width - 3] + "..." if len(text) > width else text
    text = text if quote or text.strip() else "_" * bool(text)  # a bare space would leave its cell blank
    return (f"'{text}'" if quote else text) if text else "#"


text = "The Eiffel Tower is located in the city of"
answer, rival = " Paris", " London"
answer_id, rival_id = (tokenizer.encode(w, add_special_tokens=False)[0] for w in (answer, rival))
top_k = 3  # how many of the logits' top tokens to follow at every layer
extra = [rival]  # further labels whose directions to follow

trace = frame.trace(text)
traces = [trace.at(p) for p in range(len(tokenizer.encode(text, add_special_tokens=False)))]  # every layer and position
carried = [item.logits().float().softmax(-1).topk(top_k) for item in traces]  # what each state carries by itself, [layer, top_k] per position
ids_of = lambda t: np.vectorize(lambda i: tokenizer.decode([int(i)]), otypes=[object])(t.cpu().numpy())  # noqa: E731
tokens = ids_of(torch.stack([item.indices for item in carried], dim=1))
probs = torch.stack([item.values for item in carried], dim=1).cpu().numpy()
last = trace  # every layer at the last position
logit0 = last.logits([answer, rival]).cpu().numpy()  # what each state carries of them: centred logits
base0 = float(trace[-1].logits([answer])[0])
attribution = np.array([[base0 - float(trace[k].ablate(part)[-1].logits([answer])[0]) for part in ("all", "attention", "mlp")]
                        for k in range(1, frame.num_layers + 1)])  # [layer, 3]: removing each layer's whole write, attention, MLP
contribution = attribution[:, 0]  # each layer's whole write: the change of the answer's logit when it is removed
tops = carried[-1].indices[:, 0].cpu().numpy() == answer_id
first = int(np.argmax(tops)) if tops.any() else -1  # the first layer where the answer tops the logits
layers = range(frame.num_layers + 1)

fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3, figsize=(18, 9), gridspec_kw={"width_ratios": [3, 1, 1]}, sharey=True, constrained_layout=True
)

# 1. Plot top tokens across layers and positions.
image = ax1.imshow(probs[..., 0], aspect="auto", origin="lower", cmap=sand, vmin=0, vmax=1, alpha=0.8)
for (layer, position), token in np.ndenumerate(tokens[..., 0]):
    ax1.text(position, layer, label(token, quote=False), ha="center", va="center", fontsize=6)
words = [label(tokenizer.decode([i]), quote=False) for i in tokenizer.encode(text, add_special_tokens=False)]
ax1.set_xticks(range(len(words)), words, rotation=45, ha="right")
ax1.set_ylabel("layer (0 is the embedding, the last is the output)")
ax1.set_title("top token of each layer's logits")
fig.colorbar(image, ax=ax1, label="probability", location="left")

# 2. Plot answer and rival readings.
ax2.plot(logit0[:, 0], layers, label=answer.strip())
ax2.plot(logit0[:, 1], layers, label=rival.strip())
if first >= 0:
    ax2.axhline(first, color="grey", linestyle=":", label=f"{answer.strip()} on top")
ax2.set_xlabel("centred logit")
ax2.set_title("answer and runner-up")
ax2.legend()

# 3. Plot block attribution.
ax3.barh([l + 1 for l in range(frame.num_layers)], contribution, color="tab:green")
ax3.set_xlabel("contribution to the logit")
ax3.set_title(f"who wrote {answer.strip()}")

fig.savefig("visualize.png", dpi=150)
print("saved visualize.png")

# 4. Follow label bases across layers.
near = tokens[:, -1]  # [layer, top_k]
start = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)[-1:])
target = near[-1, 0]
# labels come as text: one that does not encode back to a single token (a special token, a partial character) is not followed
single = lambda token: len(tokenizer.encode(token, add_special_tokens=False)) == 1
roles = {}
for token, role in [(start, "input"), (target, "output"), *((t, "extra") for t in extra)]:
    if single(token):
        roles.setdefault(token, role)
tracked = [t for t in dict.fromkeys([*roles, *near.reshape(-1)]) if single(t)]
names = [label(t) for t in tracked]
b = last.basis(tracked)  # [layer, label, hidden]: the bases
cos = torch.nn.functional.cosine_similarity(b, last.vector[:, None].float(), dim=-1).cpu().numpy()
logit0 = last.logits(tracked).cpu().numpy()

cell = lambda i, l: f"{names[i]} {logit0[l, i]:+.1f} {cos[l, i]:+.2f}"
print(f"layer: the top {top_k} of the logits | " + ", ".join(f"{r} {names[tracked.index(t)]}" for t, r in roles.items()))
print("       (each as token, logit, cosine with its basis)")
for l in layers:
    leading = "  ".join(cell(tracked.index(t), l) for t in near[l] if t in tracked)
    fixed = "  ".join(cell(i, l) for i in range(len(roles)))
    print(f"{l:>5}: {leading} | {fixed}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
style = {"input": dict(color="tab:blue", linestyle="--"), "output": dict(color="tab:red", linewidth=2.5)}
others = iter(plt.cm.tab10.colors[1:])
for i, token in enumerate(tracked):
    role = roles.get(token)
    if role is None:
        kw = dict(color="grey", linewidth=0.8, alpha=0.6)
    else:
        kw = dict(style.get(role) or dict(color=next(others)))
        kw["label"] = f"{role} {names[i]}"
    ax1.plot(layers, cos[:, i], **kw)
    ax2.plot(layers, logit0[:, i], **kw)
    if role is None:  # name each nearby direction where the state holds most of it
        l = int(logit0[:, i].argmax())
        ax2.annotate(names[i], (l, logit0[l, i]), fontsize=6, color="dimgrey")
ax1.plot([], [], color="grey", linewidth=0.8, label=f"in the top {top_k} at some layer")
ax1.set_ylabel("cosine of the state with the basis")
ax1.set_title("the state's angle to each basis")
ax2.set_ylabel("centred logit")
ax2.set_title("what the state carries of each token")
fig.legend(*ax1.get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8, frameon=False)
for ax in (ax1, ax2):
    ax.set_xlabel("layer")
    ax.xaxis.get_major_locator().set_params(integer=True)
fig.savefig("visualize_frame.png", dpi=150)
print("saved visualize_frame.png")

# 5. Compare sublayer attribution and steering effects.
attn, mlp = attribution[:, 1], attribution[:, 2]
at = max(int(first), frame.num_layers // 2)
state = trace[at]
o = state.gradient([answer, rival])  # [label, hidden], the model's own
base = trace[-1].logits([answer, rival])
sizes = np.linspace(0, 8, 17)
predicted, actual, top = [], [], []
for size in sizes:
    moved = state.steer({answer: -size, rival: size})
    predicted.append((o @ (moved[at].vector - state.vector)).float().cpu().numpy())
    out = moved[-1].logits()  # the model's output after the move
    actual.append((out[[answer_id, rival_id]] - base).float().cpu().numpy())
    top.append(int(out.argmax()))
predicted, actual = np.stack(predicted), np.stack(actual)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
written = np.arange(1, frame.num_layers + 1)  # layer l writes the state of layer l + 1
ax1.bar(written - 0.2, attn, width=0.4, label="attention")
ax1.bar(written + 0.2, mlp, width=0.4, label="MLP")
ax1.axhline(0, color="grey", linewidth=0.8)
ax1.set_xlabel("layer")
ax1.set_ylabel(f"contribution to the logit of {answer.strip()}")
ax1.set_title(f"attribution: who wrote {answer.strip()}")
ax1.legend()
for i, (token, color) in enumerate([(answer, "tab:red"), (rival, "tab:blue")]):
    ax2.plot(sizes, actual[:, i], color=color, label=f"{token.strip()}, model")
    ax2.plot(sizes, predicted[:, i], color=color, linestyle="--", label=f"{token.strip()}, gradient")
flips = [size for size, t in zip(sizes, top) if t != answer_id]
if flips:
    ax2.axvspan(flips[0], sizes[-1], color="grey", alpha=0.15, label=f"after first non-{answer.strip()} prediction")
ax2.set_xlabel(f"steer from {answer.strip()} toward {rival.strip()} at layer {at}")
ax2.set_ylabel("change in centred logit")
ax2.set_title("steering: what the gradient predicts and what the model does")
ax2.legend(fontsize=8)
fig.savefig("visualize_steering.png", dpi=150)
print("saved visualize_steering.png", "top token by steer", {size: tokenizer.decode([i]) for size, i in zip(sizes.round(1).tolist(), top)})

methods = {
    "logit lens": LogitLens(model, tokenizer),
    "Jacobian lens": JacobianLens(model, tokenizer).fit(texts[:1000], size=32),  # more sequences fit the lens better
    "LexFrame": frame,
}
L = frame.num_layers


def short_label(token: str, width: int = 6) -> str:
    """Format a short token label."""
    text = repr(token.lstrip(" ") or "_")[1:-1]
    return text if len(text) <= width else text[: width - 1] + "."


def logprobs_of(method, text, layers=slice(None)):
    """Read layer and position log-probabilities."""
    if isinstance(method, lf.Frame):
        count = len(tokenizer.encode(text, add_special_tokens=False)) if isinstance(text, str) else text.shape[-1]
        trace = method.trace(text)
        logits = torch.stack([trace.at(p)[layers].logits() for p in range(count)], dim=1)
    else:
        logits = method.state(text)[layers].logits()
    return logits.float().log_softmax(-1).cpu()


# 6. Compare top tokens across layers and positions.
rows = sorted(set(range(0, L + 1, 2)) | {L})
words = [short_label(tokenizer.decode([i])) for i in tokenizer.encode(text, add_special_tokens=False)]
fig, axes = plt.subplots(1, 3, figsize=(18, 8), sharey=True, layout="constrained")
for ax, (title, method) in zip(axes, methods.items()):
    if method is frame:
        p = torch.stack([item.values[rows, 0] for item in carried], dim=1).cpu()
        ids = torch.stack([item.indices[rows, 0] for item in carried], dim=1).cpu()
    else:
        p, ids = logprobs_of(method, text, rows).exp().max(-1)
    probs = p.numpy()
    image = ax.imshow(probs, aspect="auto", origin="lower", cmap=sand, vmin=0, vmax=1, alpha=0.8)
    for (row, position), i in np.ndenumerate(ids.numpy()):
        ax.text(position, row, short_label(tokenizer.decode([int(i)])), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(words)), words, rotation=45, ha="right")
    ax.set_title(title)
axes[0].set_yticks(range(len(rows)), rows)
axes[0].set_ylabel("layer (0 is the embedding, the last is the output)")
fig.colorbar(image, ax=axes, label="probability of the top token", shrink=0.6)
fig.savefig("baselines_tokens.png", dpi=150)
print("saved baselines_tokens.png")

# 7. Compare divergence from the output.
length, count = 64, 8  # tokens per sequence and sequences
seqs = [torch.tensor(i[:length]) for i in (tokenizer.encode(t, add_special_tokens=False) for t in texts[:1000])]
seqs = [s for s in seqs if len(s) == length][:count]

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for title, reader in methods.items():
    def kl(s):  # [layer]: the divergence of each layer's logits from the output, averaged over the positions
        lp = logprobs_of(reader, s)
        return (lp[L].exp() * (lp[L] - lp[:L])).sum(-1).mean(-1).numpy()

    divergence = np.mean([kl(s) for s in seqs], 0)  # the output itself has none
    ax.plot(range(L), np.where(divergence > 1e-8, divergence, np.nan), label=title)
ax.set_yscale("log")
ax.set_xlabel("layer")
ax.set_ylabel("divergence from the model's output (nats)")
ax.xaxis.get_major_locator().set_params(integer=True)
ax.legend(fontsize=8)
fig.savefig("baselines_divergence.png", dpi=150)
print("saved baselines_divergence.png")
