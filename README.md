<h1 align="center">LexFrame: Lexical Reference Frames</h1>

<p align="center">A toolkit for interpreting LM residual streams in their native semantics.</p>

<p align="center">
  <a href="https://pypi.org/project/lexframe/"><img src="https://img.shields.io/pypi/v/lexframe?cacheSeconds=3600" alt="PyPI"></a>
  <a href="https://github.com/jianguda/lexframe/actions/workflows/workflow.yml"><img src="https://img.shields.io/github/actions/workflow/status/jianguda/lexframe/workflow.yml?branch=main&label=CI" alt="CI"></a>
  <a href="https://arxiv.org/abs/2610.22169"><img src="https://img.shields.io/badge/arXiv-2610.22169-b31b1b" alt="arXiv"></a>
  <a href="https://jianguda.github.io/blogs/lexframe/"><img src="https://img.shields.io/badge/blog-lexframe-orange" alt="Blog"></a>
</p>

<p align="center"><img src="https://raw.githubusercontent.com/jianguda/lexframe/main/assets/overview.gif" width="720" alt="LexFrame overview"></p>

LexFrame reads every hidden state of a language model, at every layer and position, in the model's own vocabulary: its logits, its gradients, and the semantic bases that link them, for every label.
It is **model-native**: the state runs through the model's own remaining layers, calibrated once on unlabelled text, with nothing fitted to the output.
It is **context-aware**: it separates what the state carries by itself from what the context adds later, and steers or ablates the model's run with the full context, carrying every move forward to the output.

## Quickstart

```bash
pip install lexframe
```

```python
import lexframe as lf
frame = lf.Frame(model, tokenizer).calibrate(texts)  # calibration on unlabelled texts
text = "The Eiffel Tower is located in the city of"
trace = frame.trace(text)                            # last-token trace across layers
trace.logits().softmax(-1).topk(5)                   # five highest-scoring labels at each layer
state = trace[16]                                    # hidden state at layer 16
b = state.basis([" Paris", " London"])               # basis vectors for Paris and London
state.compose(state.logits())                        # state reconstruction from its logits
state.project(state.vector)                          # logit projection of the state vector
moved = state.steer({" Paris": -4, " London": 4})    # output logit shift from Paris toward London
moved[-1].logits().softmax(-1).topk(5)               # predictions after steering
trace[13].ablate()[-1].logits().softmax(-1).topk(5)  # predictions after ablating block 12's write
```

[docs/USAGE.md](https://github.com/jianguda/lexframe/blob/main/docs/USAGE.md) describes every command, from logits, gradients and semantic bases to composition, projection, steering and ablation, and [examples/walkthrough.py](https://github.com/jianguda/lexframe/blob/main/examples/walkthrough.py) puts them to work: where SmolLM3 decides that the Eiffel Tower is in Paris, who wrote that decision, and how to change it. [examples/visualize.py](https://github.com/jianguda/lexframe/blob/main/examples/visualize.py) plots every layer's logits, basis angles, attribution, steering effects and lens comparisons. Explore LexFrame directly with the [notebook](https://colab.research.google.com/github/jianguda/lexframe/blob/main/examples/quickstart.ipynb).

## Mechanism

LexFrame reads a hidden state through the model's remaining layers with calibrated attention. The centered log of the average output distribution gives its **geometric logits**. True gradients differentiate the actual output with the prefix fixed. The basis uses one output-derived inner product across layers to pair the state with its logits radially and preserve the true angular differential. The logits reconstruct the state through the basis, and projection reads them back. `steer` and `ablate` rerun the model with full context. Steering targets output-logit changes at fixed state norm while minimizing KL among other labels. [docs/MECHANISM.md](https://github.com/jianguda/lexframe/blob/main/docs/MECHANISM.md) gives the definitions and derivations.

<p align="center"><img src="https://raw.githubusercontent.com/jianguda/lexframe/main/assets/lenses-olmo.png" width="900" alt="The top token each method reads in OLMo3-7B"></p>
<p align="center"><sub>The top token each method reads at every second layer of OLMo3-7B, for "The Space Needle is located in the city of" after the document start, shaded by its probability (Jacobian lens fitted on 100 sequences). The model answers " Seattle" (0.42). At the last position, LexFrame reads " Seattle" from layer 20, the Jacobian lens from layer 22 and the logit lens from layer 24.</sub></p>

## Compatibility

LexFrame works with 🤗 Transformers causal text decoders that expose residual blocks, token mixers and a linear vocabulary head. These include `Llama`, `Qwen` (including hybrid `Qwen3.5` and `Qwen3-Next`), `Gemma` with a linear readout, `Mistral`, `DeepSeek`, `Phi`, `OLMo` and `MiniCPM`.

## Citation

```bibtex
@article{gu2026lexical,
  title={Lexical Reference Frames: Interpreting LM Residual Streams in Native Semantics},
  author={Gu, Jian and Zhang, Hongyu and Chen, Chunyang and Aleti, Aldeida},
  journal={arXiv preprint arXiv:2610.22169},
  year={2026}
}
```
