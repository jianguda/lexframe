# Mechanism

LexFrame separates what a hidden state carries from what later context contributes. It reads the state through the
model's remaining layers with calibrated attention. Gradients and interventions use the actual context.
The semantic basis connects the calibrated reading to the model's response at that state.

Fix a layer, position and native hidden state $x\in\mathbb R^d$, before final normalization. Let $c\in\mathbb R^V$ be its
calibrated reading and $z(h)$ the actual output after replacing that state by $h$, with the prefix and existing moves fixed.
All logits are centered over the vocabulary. Centering log-probabilities gives the same values as centering logits.

## Quantities

### `logits`

The remaining layers process the selected position alone. Normalization, MLPs and residual connections follow the model.
Other positions enter through attention, so each later attention write is replaced by

$$a_\ell=\bar a_\ell+G_\ell(u-\bar u_\ell)+o_\ell[\beta(t)]+\varepsilon_\ell,
\qquad \varepsilon_\ell\sim\mathcal N(0,\Sigma_\ell).$$

Here $u$ is the attention input and the bars denote layer means. The slope $G_\ell$ predicts the change in the write,
$o_\ell[\beta(t)]$ is the mean residual for the position bucket, and the independent innovations $\varepsilon_\ell$
capture the remaining variation. For path logits $z_\varepsilon$, LexFrame averages probabilities before taking centered logs.

$$p=\mathbb E_\varepsilon[\operatorname{softmax}(z_\varepsilon)],\qquad c=\operatorname{center}(\log p).$$

Thus `logits().softmax(-1)` gives $p$. The reading depends on the state and its position, with context statistics fixed by
calibration. At the final layer it is the model's own centered output. Position 0 uses exact self-attention, so its reading
reproduces the output when no later interventions remain to be applied. Fixed integration points make repeated readings deterministic.

### `gradient`

`gradient` returns selected rows of $J=Dz(x)$, the derivative of the model's centered output logits
with the prefix and existing moves fixed. Where this map is smooth, a small state change $\delta$ gives

$$z(x+\delta)-z(x)=J\delta+O(\|\delta\|^2).$$

These derivatives require no calibration. They generally differ from $Dc(x)$ because the calibrated reading
replaces later attention writes. For the native distribution $p_0=\operatorname{softmax}(z(x))$,
the local KL curvature along $v$ is

$$v^\top J^\top(\operatorname{diag}(p_0)-p_0p_0^\top)Jv
=\operatorname{Var}_{a\sim p_0}[(Jv)_a].$$

### `basis`

**Reference geometry.** Let $A\in\mathbb R^{V\times d}$ be the centered output head, including output scaling, and $\Gamma$
the diagonal gain of final normalization ($I$ when no gain is present). The reference inner product is

$$H=(A\Gamma)^\top(A\Gamma),\qquad \langle u,v\rangle_H=u^\top Hv.$$

The metric measures a hidden displacement by its image under the fixed output head and gain.
The metric stays fixed across layers and contexts. Each state has its own reading map.
We assume full-column-rank $A$, invertible $\Gamma$ and nonzero $x,c$.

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

Equivalently, $L$ uniquely minimizes $\|(L-J)H^{-1/2}\|_F^2$ under the first two constraints.
Its rank and that of $S$ are both $1+\operatorname{rank}(RJQ)$.

**Gradient relation.** For label coefficients $a$ with $a^\top c=0$ and hidden changes $\delta$ with $x^\top H\delta=0$,

$$\langle Sa,\delta\rangle_H=(n/C)a^\top J\delta.$$

The full gradient also contains a radial correction and a change in reading amplitude.

$$J=L+(Jx-c)\frac{x^\top H}{n}+c\frac{c^\top JQ}{C}.$$

Thus `project(delta)` reads a component in the current frame, while $J\delta$ measures the output's
first-order response to a change in the state.

**Geometric gradient coordinates.** For the hidden covector $g=J^\top a$, the log-radius slope and angular response are

$$d_r=x^\top g,\qquad \eta=nJQH^{-1}g.$$

The basis reads $S^\top g=(c d_r+R\eta)/C$. The response $\eta$ retains the angular information before $R$.
For synthesis, set $H=TT^\top$, $u_H=T^\top x/\sqrt n$, $P=I-u_Hu_H^\top$, $U=\sqrt n\,JT^{-\top}P$ and
$b=\sqrt n\,PT^{-1}g$. Then $\eta=Ub$. The polar decomposition $U=(UU^\top)^{1/2}W$ gives the angular code $\gamma=Wb$ and the synthesis

$$g=T(u_H d_r+W^\top\gamma)/\sqrt n.$$

Here $W^\top W$ projects onto the row space of $U$, which contains $b$ because $g=J^\top a$.

**Output endpoint.** For bias-free RMSNorm and no output-head bias, set $D=A\Gamma$ and
$r(x)=\sqrt{\|x\|_2^2/d+\epsilon}$. At the final native state,

$$c=Dx/r(x),\qquad J=D/r(x)-cx^\top/(d\,r(x)^2).$$

The tangent logit projection removes the normalization's rank-one term because $Rc=0$. Substituting into the basis gives

$$L=D/r(x),\qquad S=r(x)D^+=r(x)\Gamma^{-1}A^+,\qquad (\Gamma/r(x))S=A^+.$$

The pseudoinverse uses the normalization scale at $x$. Differentiating the output along $x$ gives $Jx=\epsilon c/r(x)^2$.
Any $h$ with $\|h\|_2=\|x\|_2$ has the same normalization radius, so $Lh=z(h)$ even for finite moves.
LayerNorm and biased heads retain the general construction without this endpoint guarantee.

## Operations

### `compose` and `project`

At a fixed state, `basis` returns selected columns $b_v$ of $S$ as row vectors. `compose(a)` combines them as
$Sa=\sum_v a_v b_v$, and `project(h)` reads $Lh=(C/n)S^\top Hh$.
In particular, `compose(state.logits())` reconstructs the native state and
`project(state.vector)` recovers its calibrated logits. If $x=\sum_i h_i$, linearity gives

$$c=Lx=\sum_i Lh_i.$$

Each $h_i$ is read in the original state's frame. Intervening on a component changes the state and its frame.
Reconstruction at $x$ does not imply $LS=I$ or $SL=I$.

For computation, let $\rho=c^\top a/C$ and $\beta=x^\top Hh/n$. The same formulas reduce to

$$Sa=\rho x+(n/C)QH^{-1}J^\top(a-\rho c),\qquad
Lh=\beta c+RJ(h-\beta x).$$

Products with $J^\top$ and $J$ use reverse and directional differentiation of the actual suffix.
Both operations avoid constructing the full vocabulary basis.

A write $w$ splits into a radial component $\beta x$ and an angular component $Qw$. The radial coefficient
can also be read from the full vocabulary.

$$\beta=\frac{x^\top Hw}{n}=\frac{c^\top Lw}{C}.$$

The radial part contributes $\beta c$ to the reading and $\beta Jx$ to the true response.
A later block can turn this change in magnitude into a change in direction.

**Finite changes of direction.** For $y=x+w\ne 0$ and $x=ru$ with $r=\|x\|_H>0$, set $a=\langle u,w\rangle_H$ and
$b=\|w-au\|_H$. The new radius and turn from $x$ are exactly

$$r'=\sqrt{(r+a)^2+b^2},\qquad \theta=\operatorname{atan2}(b,r+a).$$

To follow a small radial change from layer $k$ to the final layer $N$, write
$x_{j+1}=F_j(x_j)$ and let $g_j$ be the gradient of the same final logit difference at each layer.
The chain rule gives $g_j=DF_j(x_j)^\top g_{j+1}$. Starting with $\lambda_k=\beta$, propagate
only the radial part of each response.

$$p_j=DF_j(x_j)[x_j],\qquad
\lambda_{j+1}=\lambda_j\frac{x_{j+1}^\top Hp_j}{\|x_{j+1}\|_H^2}.$$

Splitting $p_j$ with the tangent projector at $x_{j+1}$ and summing gives

$$\beta g_k^\top x_k
=\sum_{j=k}^{N-1}\lambda_j g_{j+1}^\top Q_{x_{j+1}}p_j
 +\lambda_N g_N^\top x_N.$$

Each term counts the first turn away from the radial direction at that block.
The gradient includes all later propagation. The last term is the radial response left at the output.

### Moves and the moved run

`state + delta` or `state - delta` changes the selected vector and runs the model forward with full context.
States below the changed layer and earlier token outputs stay fixed. Later positions can respond through attention.
A further move retains earlier moves as fixed additive offsets. Readings, gradients and bases refer to the moved run.

### `steer`

For targeted labels $I$ and requested changes $w_i$, steering seeks to solve

$$\min_h\operatorname{KL}(q_0\Vert q(h))\quad\text{subject to}\quad
z_i(h)-z_i(x)=w_i\ (i\in I),\quad \|h\|_2=\|x\|_2.$$

Here $q(h)$ is the output distribution renormalized over untargeted labels and $q_0=q(x)$.
The KL gradient in those logits is $q-q_0$ and its curvature is $\operatorname{diag}(q)-qq^\top$.
The model's derivatives pull both back to the state. On the Euclidean tangent plane, a trust-region
SQP step approaches the targets and reduces KL in the remaining directions. Each proposed state
is returned to the sphere and evaluated in the actual context.

### `ablate`

At layer $k$, ablation removes block $k-1$'s whole write or one sublayer's contribution.
For source ablation, the block runs again after subtracting one token's attention contribution,
so its MLP responds to the remaining write.

Removing a block write $w$ takes $x$ back to the previous boundary's state $y=x-w$.
The change in calibrated readings across the block splits exactly into two terms.

$$c_k(x)-c_{k-1}(y)
=\underbrace{c_k(x)-c_k(y)}_{\text{write at layer }k}
+\underbrace{c_k(y)-c_{k-1}(y)}_{\text{change of reference at }y}.$$

The first term compares two states at the same layer. The second reads the same state at two layers.
For a smooth final logit difference $m$, the effect of the write in the actual context is

$$m(x)-m(x-w)=\int_0^1\nabla m(x-tw)^\top w\,dt.$$

The midpoint estimate is $\nabla m(x-w/2)^\top w$.

## Calibration

Calibration uses token sequences drawn across unlabelled texts and leaves model weights unchanged.
Each layer fits $G_\ell$ by ridge regression from centered attention inputs to centered writes.
MacKay's evidence iteration selects the ridge. The slope is retained only if the evidence improves on
the mean write alone.

Position-bucket means of the residuals give $o_\ell$. The pooled residual covariance is multiplied by
$n_{\rm obs}/(n_{\rm obs}-\gamma_\ell)$ to account for the effective parameter count $\gamma_\ell$.
The observation count $n_{\rm obs}$ excludes position 0, where self-attention is exact.
The same scrambled Sobol points serve repeated readings.

Why average probabilities? Let $p_i$ be the native output distributions for different prefixes at a fixed
state and position, with mean $\bar p$. For any proposed reading $p$,

$$\mathbb E_i\,\mathrm{KL}(p_i\Vert p)
=\mathbb E_i\,\mathrm{KL}(p_i\Vert\bar p)+\mathrm{KL}(\bar p\Vert p).$$

The first term measures variation across prefixes. Calibration can improve only the second term.
