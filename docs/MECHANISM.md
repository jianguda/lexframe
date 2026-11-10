# Mechanism

LexFrame separates what a hidden state carries from what later context contributes. To read the state, it runs the model's
remaining layers with later attention writes replaced by calibrated conditional expectations and residual variation.
To measure sensitivity or intervene, it uses the model's actual context. These give three linked quantities: calibrated
`logits`, true output `gradient`, and a label `basis` that reconstructs the state from its logits and reads them back by projection.
`compose` combines basis vectors using label coefficients; `project` assigns additive logit readings to hidden vectors.
`steer`, `ablate`, `+` and `-` measure effects by running the model.

Fix a layer, position and native hidden state $x\in\mathbb R^d$, before final normalization. Let $c\in\mathbb R^V$ be its
calibrated reading and $z(h)$ the actual output after replacing that state by $h$, with the prefix and existing moves fixed.
All logits are centered over the vocabulary. Centering log-probabilities gives the same values as centering logits.

## Quantities

### `logits`

The state runs on its own column through the remaining layers. Norms, MLPs and residual connections run as in the model.
Other positions enter through attention, so each later attention write is replaced by

$$a_\ell=\bar a_\ell+G_\ell(u-\bar u_\ell)+o_\ell[\beta(t)]+\varepsilon_\ell,
\qquad \varepsilon_\ell\sim\mathcal N(0,\Sigma_\ell).$$

Here $u$ is the column's attention input, $G_\ell$ predicts its attention write, and $o_\ell[\beta(t)]$ is a position-dependent
residual mean. The independent innovations $\varepsilon_\ell$ represent residual variation. If $z_\varepsilon$ is the resulting
output, the reading is

$$p=\mathbb E_\varepsilon[\operatorname{softmax}(z_\varepsilon)],\qquad c=\operatorname{center}(\log p).$$

Thus `logits().softmax(-1)` gives $p$. The reading depends on the state and its position, with context statistics fixed by
calibration. At the final layer it is the model's own centered output. Position 0 uses exact self-attention, so its reading
reproduces the output when no later interventions remain to be applied. Fixed integration points make repeated readings deterministic.

### `gradient`

`gradient` returns selected rows of $J=Dz(x)$: derivatives of actual centered output logits through the
remaining model layers, with the prefix and existing moves fixed. Where this map is smooth, a small state change $\delta$ gives

$$z(x+\delta)-z(x)=J\delta+O(\|\delta\|^2).$$

These derivatives require no calibration. They generally differ from $Dc(x)$, the derivative of the calibrated reading,
because the latter replaces later context. Each selected position differentiates its own output.

### `basis`

**Reference geometry.** Let $A\in\mathbb R^{V\times d}$ be the centered output head, including output scaling, and $\Gamma$
the diagonal gain of final normalization ($I$ when no gain is present). All layers use the same positive-definite inner product

$$H=(A\Gamma)^\top(A\Gamma),\qquad \langle u,v\rangle_H=u^\top Hv.$$

It measures native channel changes by their image under the fixed output head and gain. The state remains before final
normalization; the true Jacobian $J$ includes the complete normalization derivative. Require full-column-rank $A$,
invertible $\Gamma$, and nonzero $x,c$.
The metric is shared across layers; each State has its own basis and reading map. Multiplying $H$ by a positive constant
does not change either map.

**Construction.** Write $S\in\mathbb R^{d\times V}$ for the basis and $L\in\mathbb R^{V\times d}$ for its linear reading.
Set $n=x^\top Hx$ and $C=c^\top c$. Reconstruction $Sc=x$ and projection $Lx=c$ fix the scale of the adjoint relation
to $L=(C/n)S^\top H$. Define the hidden and logit tangent projectors

$$Q=I-xx^\top H/n,\qquad R=I-cc^\top/C.$$

The reading map is uniquely determined by

$$Lx=c,\qquad L^\top c=(C/n)Hx,\qquad RLQ=RJQ.$$

The first two conditions fix the radial correspondence and set both radial–tangent cross terms to zero.
The third preserves the true differential between the tangent spaces. Together they give

$$\boxed{L=\frac{cx^\top H}{n}+RJQ,\qquad
S=\frac{xc^\top}{C}+\frac nC QH^{-1}J^\top R.}$$

Equivalently, $L$ uniquely minimizes $\|(L-J)H^{-1/2}\|_F^2$ subject to the first two conditions:
the constraints fix the radial and cross terms, while the remaining block is $RJQ$.

**Gradient relation.** For label coefficients $a$ with $a^\top c=0$ and hidden changes $\delta$ with $x^\top H\delta=0$,

$$\langle Sa,\delta\rangle_H=(n/C)a^\top J\delta.$$

The full gradient also contains radial and reading-amplitude responses:

$$J=L+(Jx-c)\frac{x^\top H}{n}+c\frac{c^\top JQ}{C}.$$

Consequently, `project(delta)` is generally not $J\delta$. The basis has rank $1+\operatorname{rank}(RJQ)$ and need not span
every hidden direction. For fixed nonzero $x$, the operator norm of $S$ must grow as $c$ approaches zero; $c=0$ cannot reconstruct $x$.

**Output endpoint.** For bias-free RMSNorm and no output-head bias, set $D=A\Gamma$ and
$r(x)=\sqrt{\|x\|_2^2/d+\epsilon}$. At the final native state,

$$c=Dx/r(x),\qquad J=D/r(x)-cx^\top/(d\,r(x)^2).$$

The tangent logit projection removes the normalization's rank-one term because $Rc=0$. Substituting into the basis gives

$$L=D/r(x),\qquad S=r(x)D^+=r(x)\Gamma^{-1}A^+,\qquad (\Gamma/r(x))S=A^+.$$

The pseudoinverse relation uses the normalization **value map** frozen at $x$, not its derivative.
At this endpoint, any $h$ with $\|h\|_2=\|x\|_2$ has the same normalization radius, so $Lh=z(h)$ even for finite changes.
LayerNorm and biased outputs retain the general construction and gradient relation, without this endpoint guarantee.

## Operations

### `compose` and `project`

At one fixed State, `basis` returns label vectors from $S$, `compose(a)` combines them as $Sa=\sum_v a_v b_v$,
and `project(h)` reads $Lh=(C/n)S^\top Hh$. These are three operations on the same basis.
In particular, `compose(state.logits())` reconstructs the native state and
`project(state.vector)` recovers its calibrated logits. If $x=\sum_i h_i$, linearity gives

$$c=Lx=\sum_i Lh_i.$$

This assigns additive logit contributions to hidden-vector components using the same reference. The component vectors
are read in the original state's frame; separately intervening on each component would change the model and its frame.
Reconstruction holds at the selected state, but does not imply $LS=I$, $SL=I$, or unit gain for individual labels.
In particular, arbitrary label coefficients need not survive `project(compose(a))`.

For computation, let $\rho=c^\top a/C$ and $\beta=x^\top Hh/n$. The same formulas reduce to

$$Sa=\rho x+(n/C)QH^{-1}J^\top(a-\rho c),\qquad
Lh=\beta c+RJ(h-\beta x).$$

The products with $J^\top$ and $J$ use backward and directional differentiation of the actual suffix. They avoid constructing
the full vocabulary basis. `basis` returns selected columns of the same $S$ as row vectors; its definition does not
change with the requested subset.

### Moves and the moved run

`state + delta` or `state - delta` changes the selected native vector and runs the model forward with full context.
States below the changed layer and earlier token outputs remain unchanged; later causal states can change.
A further move retains earlier moves as fixed additive offsets, including when
it is applied below them. Readings, gradients and bases then refer to this moved run.

### `steer`

For targeted labels $I$ and requested changes $w_i$, steering seeks to solve

$$\min_h\operatorname{KL}(q_0\Vert q(h))\quad\text{subject to}\quad
z_i(h)-z_i(x)=w_i\ (i\in I),\quad \|h\|_2=\|x\|_2.$$

Here $q$ is the output distribution restricted and renormalized over untargeted labels, and $q_0=q(x)$ before the move.
Its logit gradient is $q-q_0$ and its curvature is $\operatorname{diag}(q)-qq^\top$.
True derivatives pull these back to the hidden state. On the Euclidean tangent plane, a trust-region SQP step combines
a shortest step toward the remaining target changes with a step that reduces the local KL model while preserving the
linearized targets. The proposed state is returned to the sphere and checked by a full forward pass.

Acceptance prioritizes reaching the targets, then reducing KL while keeping them reached. Poor predictions shrink the
trust region or trigger fresh derivatives. Steering stops at the requested tolerance or when further progress is below
working precision; unreachable changes produce a warning. The objective concerns actual output changes, not projected contributions.

### `ablate`

At layer $k$, ablation removes block $k-1$'s whole write or one sublayer's contribution.
For source ablation, that token's attention contribution is subtracted and the block runs again, so its normalization,
scaling and MLP respond to the remaining attention write. The altered state then propagates like any move.
The final-logit difference measures the finite effect of removing the write.

## Calibration

Calibration uses token sequences drawn across unlabelled texts and leaves model weights unchanged.
The first pass fits each attention write's ridge regression on its input, including the input and output means. The ridge
is selected by a MacKay evidence fixed point initialized from two-fold cross-validation.

A second pass measures residuals: position-bucket means give $o_\ell$, and the pooled residual covariance is multiplied
by $n_{\rm obs}/(n_{\rm obs}-\gamma_\ell)$ to account for fitted parameters. Here $n_{\rm obs}$ is the observation count and
$\gamma_\ell$ the effective parameter count. Position 0 is excluded because its self-attention is exact.
Scrambled Sobol integration points sample the resulting innovations; the same fixed points serve all readings.
