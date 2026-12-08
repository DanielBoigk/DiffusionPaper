#import "@preview/charged-ieee:0.1.4": ieee
#set page(numbering: "1")
#set par(first-line-indent: 0pt, hanging-indent: 0pt)
// The IEEE template inserts a dash after the abstract and index-term labels.
#show regex("\u{2014}"): [. #h(0.15em)]
#show: ieee.with(
  title: [Diffusion Models as Learned Relations: Root Finding and Implicit Differentiation],
  abstract: [
    #set text(weight: "regular")
We study queries on a joint diffusion model. A query fixes observed coordinates, penalizes deviations from noisy observations, and seeks a root of a residual field on the remaining coordinates. For the optimal noise predictor, the expected field is the gradient of a weighted average of negative log-densities. A positive definite Hessian on the free coordinates identifies a strict local minimum. One adjoint solve differentiates a regular solution branch with respect to the observations, query weights, and model parameters. We bound root displacement under small perturbations and use the bound to prove an approximation theorem for energy networks. Gaussian examples illustrate the effects of smoothing and conditioning. On MNIST, the same network classifies images by root finding and generates digits by reverse diffusion. With half an image observed, joint inference improves label accuracy over the initial draw but often erases the missing strokes.

  ],
/*  authors: (
    (
      name: "Some Name",
      // department: [Student],
      // organization: [some university],
      location: [some location],
      email: "someaddress@mail.com"
    ),
  ),*/
  index-terms: ("Adjoint methods", "Bayesian modeling", "Diffusion models", "Factor graphs", "Implicit function theorem", "Implicit learning", "Inverse problems", "Machine learning"),
  bibliography: bibliography("refs.bib"),
  figure-supplement: [Fig.],
)

#set math.equation(numbering: "(1)")

// Lightweight theorem, lemma, and proof environments with referenceable labels
#let theorem(body) = figure(
  kind: "theorem",
  supplement: [Theorem],
  align(left, block(width: 100%, inset: (y: 4pt), [
    *Theorem #context counter(figure.where(kind: "theorem")).display().* #emph(body)
  ])),
)

#let lemma(body) = figure(
  kind: "lemma",
  supplement: [Lemma],
  align(left, block(width: 100%, inset: (y: 4pt), [
    *Lemma #context counter(figure.where(kind: "lemma")).display().* #emph(body)
  ])),
)

#let definition(title, body) = figure(
  kind: "definition",
  supplement: [Definition],
  align(left, block(width: 100%, inset: (y: 4pt), [
    *Definition #context counter(figure.where(kind: "definition")).display() (#title).* #body
  ])),
)

#let proof(body) = block(width: 100%, inset: (y: 4pt), [
  _Proof._ #body #h(1fr) $square$
])

// ============================================================
// 1. Introduction
// ============================================================

= Introduction <sec:introduction>

== Explicit learning

An explicit model assigns an output $f_θ (x) ∈ Y$ to each input $x ∈ X$. Training selects
parameters $θ$ to minimize a loss $cal(L)(f_θ)$. For a differentiable model,
backpropagation computes how the loss changes with the parameters or the input.
Recovering an input from an output requires solving a separate inverse problem. 

#definition[Function and relation][
  Given sets $X, Y$, a relation is any subset $R ⊆ X × Y$. A function $f: X -> Y$ is a
  relation $f ⊆ X × Y$ with the additional axiom
  $ ∀ x ∈ X space ∃! y ∈ Y : (x, y) ∈ f . $
  The fibre of $R$ over $x$ is $R(x) = {y ∈ Y : (x, y) ∈ R}$; a function has exactly one point in each fibre.
] <def:relation>

A relation can have empty fibres or several answers for one input. For example, the
unit circle has two answers $y = ±sqrt(1-x^2)$ when $|x| < 1$, one when $|x| = 1$,
and none when $|x| > 1$.

== Implicit learning

An implicit model learns a residual field on a joint space. At inference time, a query
specifies the observed coordinates and asks for a root on the remaining coordinates.
On the circle, fixing $y$ and solving for $x$ uses the same relation as fixing $x$
and solving for $y$. For a smooth residual with an invertible Jacobian on the free
coordinates, the implicit function theorem gives the derivative of a local solution
branch @krantz2002implicit @bai2019deq.

== Contributions

We derive a diffusion residual and show when it is the gradient of a potential
(@thm:conservative). A vector of query weights specifies which coordinates to fix,
which observations to trust, and which outputs to infer (@sec:polarity).
The adjoint equation differentiates the answer with respect to these weights as well
as the network parameters (@sec:adjoint).

For sufficiently small residual perturbations of size $δ$ in $C^1$, corresponding
regular roots move by at most $2δ slash μ$, where $μ$ measures local conditioning.
This result yields an approximation theorem for learned relations (@sec:universal).
We also show how to combine residual fields (@sec:composition) and evaluate the
resulting queries on inverse problems and MNIST (@sec:experiment).

The exposition assumes calculus, linear algebra, and probability. @sec:background
introduces diffusion models, proximal operators, and adjoints. @tab:notation lists
the symbols used throughout.

We use variance-preserving diffusion schedules. The implementation and numerical checks
use Lenticulum.jl @lenticulum2026, a Julia @bezanson2017julia library. Its
#link("https://mathstruct.org/Lenticulum.jl/")[documentation] provides longer derivations,
worked examples, and the measurements in @sec:levels.

// ============================================================
// 2. Background for the reader
// ============================================================

= Background <sec:background>

== Gaussian diffusion and the score

Let $z$ have the data distribution. A variance-preserving diffusion corrupts $z$ according to
$ x_t = α_t z + σ_t ε, quad ε tilde cal(N)(0,I), quad α_t^2 + σ_t^2 = 1, $
where $ε$ is independent of $z$. Increasing the noise level gradually replaces signal with Gaussian noise. This kernel is the transition law of
$ dif x_t = -β(t) x_t dif t + sqrt(2β(t)) dif w_t, $
where $w_t$ is standard Brownian motion and $β(t) ≥ 0$. An initial identity covariance stays fixed under this process @song2021sde.

Write $p_t$ for the density of $x_t$. Its score is $∇_x log p_t (x)$. Under squared-error loss the optimal noise prediction is the conditional mean. For $σ_t > 0$, Tweedie's formula gives
$ bb(E)[ε mid(|) x_t = x] = -σ_t ∇_x log p_t (x). $
Noise prediction therefore estimates the score at each training level @efron2011tweedie @hyvarinen2005score @vincent2011dsm. Standard diffusion samplers use these estimates to reverse the noising process @sohldickstein2015deep @ho2020ddpm. Here we also use them to define a deterministic equation for inference.

== Noise predictors and energy networks

The paper uses two ways of parametrizing the network of a diffusion model.

#definition[Noise predictor][
  A noise predictor is a map $ε_θ : bb(R)^n × [0, 1] -> bb(R)^n$, $(x, t) |-> ε_θ (x, t)$,
  typically a neural network with parameters $θ$, trained so that
  $ε_θ (x, t) ≈ ε^*(x, t) = bb(E)[ε mid(|) x_t = x]$. Its score estimate is
  $s_θ (x, t) = -ε_θ (x, t) slash σ_t$.
] <def:noise-predictor>

A vector-valued predictor can have a nonsymmetric Jacobian. The optimal predictor has a symmetric Jacobian wherever the log-density is twice continuously differentiable. A scalar energy network imposes this symmetry by construction.

#definition[Energy network][
  An energy network is a scalar network $E_θ : bb(R)^n × [0, 1] -> bb(R)$ used through
  its gradient,
  $ ε_θ (x, t) = σ_t ∇_x E_θ (x, t), quad s_θ (x, t) = -∇_x E_θ (x, t) . $
] <def:energy>

At the optimum, $E_θ (dot.c,t)$ equals $-log p_t$ up to an additive constant. This is the usual energy parametrization of a density @lecun2006tutorial. Its noise Jacobian is $σ_t ∇_x^2 E_θ$. The resulting potential lets us compare roots by energy. A positive definite Hessian on the free coordinates is sufficient for a strict local minimum. Training a noise predictor of this form requires differentiating through the energy gradient @salimans2021ebm @du2023reduce.

== Variational diffusion posteriors (RED-Diff)

RED-Diff @mardani2024reddiff estimates a signal from a noisy measurement $y=f(z)+v$ using a pretrained diffusion prior. For Gaussian observation noise with covariance $σ_v^2 I$, the data term is $(||y-f(z)||^2) /(2σ_v^2)$. The prior update uses a weighted difference between predicted and injected noise. Evaluating this vector requires only the prediction. Differentiating a squared denoising error with respect to the candidate signal would also introduce the network Jacobian. We use the RED-Diff update directly as the field in @eq:residual.

== The implicit function theorem and the adjoint method

Suppose $r(p,y)$ is continuously differentiable and $r(p_0,y_0)=0$. If $∂_y r(p_0,y_0)$ is invertible, the implicit function theorem gives a unique local solution branch $y(p)$ through $y_0$ @krantz2002implicit. Differentiating its defining equation gives
$ (∂_y r) ∂_p y = -∂_p r. $
For a scalar loss, one solve with the transposed Jacobian gives all parameter derivatives (@sec:adjoint). Deep equilibrium models use the same construction at a fixed point @bai2019deq @kolter2020implicit. A vector-Jacobian product computes $J^⊤ v$ without forming $J$. Such products suffice for a matrix-free adjoint solve with GMRES @saad1986gmres.

== Proximal operators

The proximal operator of an energy $Φ$ with quadratic weight $P^2$ is given by
$ "prox"^(P^2)_Φ (z_0)
  = arg min_z (Φ(z) + 1 slash 2 ||P(z - z_0)||^2) , $
where $P = "diag"(ρ)$ is diagonal. The quadratic term penalizes movement away from $z_0$ in
coordinate $i$ with weight $ρ_i^2$. A zero weight leaves that coordinate unpenalized.
Proximal point methods iterate this minimization @rockafellar1976proximal @parikh2014proximal.
For a nonconvex energy, several global minimizers can exist. A local solver can also
reach a stationary point with higher energy.

== Linear-algebra and analysis conventions

Vectors are columns, $|v|$ (also written $||v||$) is the Euclidean norm, and for vectors $a, b$ of equal length
$a ⊙ b$ is the entrywise (Hadamard) product and $"diag"(a)$ the diagonal matrix with
diagonal $a$; $ρ^2$ means $ρ ⊙ ρ$. For a map $r(p, y)$, $∂_y r$ is its Jacobian
with respect to $y$, the matrix of partial derivatives $(∂ r_i slash ∂ y_j)_(i j)$; for a
scalar function, $∇$ is the gradient and $∇^2$ the Hessian. $C^k$ is the space of $k$ times
continuously differentiable functions. For a square real matrix $A$:

- $"sym" A = (A + A^⊤) slash 2$ is its symmetric part. Since $v^⊤ A v = v^⊤ ("sym" A) v$ for
  every $v$, only the symmetric part enters quadratic forms.
- $A ≻ 0$ (positive definite) means $v^⊤ A v > 0$ for all $v ≠ 0$, i.e. all eigenvalues of
  $"sym" A$ are positive. We write $λ_"min" ("sym" A)$ for the smallest of those
  eigenvalues.
- $||A|| = max_(|v| = 1) |A v|$ is the operator norm, and $σ_"min" (A) = min_(|v| = 1) |A v|$
  the smallest singular value; $A$ is invertible iff $σ_"min" (A) > 0$, and then
  $||A^(-1)|| = 1 slash σ_"min" (A)$.
- If $"sym" A ≻ 0$ then $|A v| |v| ≥ v^⊤ A v ≥ λ_"min" ("sym" A) |v|^2$, so
  $σ_"min" (A) ≥ λ_"min" ("sym" A) > 0$ and $A$ is invertible.
- Weyl's inequality @horn2012matrix: for symmetric $S, T$, every eigenvalue of $S + T$
  is within $||T||$ of the corresponding eigenvalue of $S$; in particular
  $|λ_"min" (S + T) - λ_"min" (S)| ≤ ||T||$.

Our stability criterion measures contraction toward a root in Euclidean distance. For a root $z^*$, write $e=z-z^*$ and let $J$ be the Jacobian on the free coordinates. Along the free-coordinate flow $dot(e)=-r_F$, the derivative of $|e|^2/2$ is $-e^⊤ J e + o(|e|^2)$. Thus $"sym" J ≻ 0$ gives local exponential attraction. For a general field, attraction can also occur under weaker conditions.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: (auto, 1fr, auto, auto, 1fr, auto),
    inset: (x: 4pt, y: 2.5pt),
    stroke: (x, y) => (top: if y <= 1 { 0.6pt } else { 0pt }, bottom: 0.6pt),
    align: (col, row) => (left + horizon),
    table.header([symbol], [meaning], [see], [symbol], [meaning], [see]),
    [$Z ⊆ bb(R)^n$, $z$], [joint space of all variables; a configuration], [@sec:relation],
    [$t ∈ [0, 1]$, $β(t)$], [diffusion time; noise rate of the SDE], [@sec:background],
    [$R_θ$], [learned relation: the stable roots], [@eq:relation],
    [$α_t$, $σ_t$], [signal and noise scale, $α_t^2 + σ_t^2 = 1$], [@sec:background],
    [$r$, $r_θ$, $r_F$], [residual field; its free block], [@eq:residual],
    [$h_t = σ_t slash α_t$], [smoothing scale in $z$-coordinates], [@sec:levels],
    [$X, Y, U$], [input, output, latent coordinates], [@sec:polarity],
    [$p_0$, $p_t$], [data density; noised marginal at time $t$], [@sec:relation],
    [$P_x, P_y, P_u$], [diagonal selection matrices], [@sec:polarity],
    [$ε$, $ε^*$, $ε_θ$], [standard Gaussian noise; optimal and learned noise predictor], [@def:noise-predictor],
    [$ρ ∈ [0, ∞]^n$], [query-weight vector (polarity of a query)], [@tab:precision],
    [$E_θ$], [energy network, $ε_θ = σ_t ∇_x E_θ$], [@def:energy],
    [$P = "diag"(ρ)$], [weighting of the anchor term], [@sec:polarity],
    [$(t_k, ε_k, w_k)$, $K$], [noise nodes: time, noise, weight; their number], [@sec:relation],
    [$F$, $C$, $m = |F|$], [free and clamped coordinates], [@sec:polarity],
    [$α_k$, $σ_k$, $λ_k$], [$α_(t_k)$, $σ_(t_k)$, $λ σ_k slash α_k$], [@sec:relation],
    [$z_0$], [anchor values for hard and soft observations], [@eq:residual],
    [$λ$, $λ_t$], [prior strength; field weight $λ σ_t slash α_t$], [@sec:relation],
    [$p = (z_(0,C), z_(0,F))$], [data of a query], [@def:query],
    [$g_θ$], [stop-gradient field], [@sec:relation],
    [$y = z_F$], [unknowns of a query], [@def:query],
    [$Φ$, $Φ_K$, $b$], [potential; fixed-node potential; node constant], [@thm:conservative],
    [$cal(E)$], [query energy $Φ + 1 slash 2 ||P(z - z_0)||^2$], [@sec:inference],
    [$U_θ$, $c_k$], [potential of an energy-network learner; its node weights], [@sec:universal],
    [$J$, $J_(F F)$, $J_(F C)$], [Jacobian of the residual and its blocks], [@eq:jacobian],
    [$Ψ$, $G$], [target energy; target field], [@sec:universal],
    [$ℓ$, $overline(z)$, $ν$], [downstream loss; its cotangent; adjoint variable], [@sec:adjoint],
    [$Q$, $cal(Y)$, $W$], [compact query set; answer window; neighbourhood of $Q × cal(Y)$], [@def:regular],
    [$"sym"$, $≻ 0$, $⊙$], [symmetric part; positive definite; entrywise product], [@sec:background],
    [$μ$], [conditioning of the target's answers], [@lem:persistence],
    [$λ_"min"$, $σ_"min"$, $||dot.c||$], [smallest eigenvalue; smallest singular value; operator norm], [@sec:background],
    [$δ$, $δ_0$, $τ$], [$C^1$ distance of residuals; its threshold; approximation accuracy], [@lem:persistence],
  ),
  caption: [Notation. The two-letter subscripts $F F$, $F C$ denote blocks of a matrix (rows, columns).],
) <tab:notation>

// ============================================================
// 3. Diffusion models as learned relations
// ============================================================

= The Diffusion Model as a Learned Relation <sec:relation>

== From functions to relations

Explicit learning fits $f_θ : X -> Y$. Implicit learning fits a relation on a single
joint space $Z = Z_1 × dots × Z_n$, in which inputs and outputs are not distinguished.

#definition[Relation presented by a residual][
  A residual is a map $r_θ : Z -> V$ into a vector space $V$. It presents the relation
  $ R_θ = {z ∈ Z : r_θ (z) = 0}, $
  its zero set. Here, the residual is a vector field, $V = bb(R)^n$.
] <def:residual>

For a vector-valued function, the residual $r(x,y)=y-f(x)$ presents its graph. The scalar residual $x^2+y^2-1$ presents the unit circle. Below we use vector fields on the joint state and select roots of their free-coordinate components (@sec:stable).

The query chooses the direction of inference. The same fitted field can therefore be used with different sets of observations. Each solution describes a configuration compatible with the query under the criterion in @def:stable.

== The forward process and the score

For the variance-preserving process of @sec:background, let $α_t = exp(-integral_0^t β(u) dif u)$ and $σ_t^2=1-α_t^2$. If the data have density $p_0$, the marginal satisfies
$ p_t (α_t z) = α_t^(-n) (p_0 * cal(N)(0, (σ_t slash α_t)^2 I))(z) : $
as a function of $z$, the density $p_t (α_t z)$ is, up to a constant factor, the data
density smoothed at scale $σ_t slash α_t$.

The optimal noise predictor is
$ ε^*(x, t) = bb(E)[ε mid(|) x_t = x] = -σ_t ∇_x log p_t (x) $
by Tweedie's formula @efron2011tweedie. Denoising score matching @vincent2011dsm @ho2020ddpm
fits a network $ε_θ$ to $ε^*$ by minimizing
$ cal(L)(θ) = bb(E)_(t, z, ε) [λ_t ||ε_θ (α_t z + σ_t ε, t) - ε||^2] , $
with a positive weighting $λ_t$. The minimizer is the conditional mean pointwise, so the
optimum $ε^*$ does not depend on this weighting. The weight that matters in this paper is
the one in the field below, where we follow RED-Diff @mardani2024reddiff and take
$λ_t = λ σ_t slash α_t$ throughout. The scalar $λ$ sets the strength of the induced prior:
for isotropic Gaussian data $cal(N)(0, v_0 I)$ the field is linear, $g(z) = κ z$ with $κ$
proportional to $λ$, so exactly one $λ$ (the one with $κ = 1 slash v_0$) makes inference
return the exact Gaussian posterior mean; for correlated Gaussian data no single $λ$ is
calibrated in every eigendirection.

== The residual field

Following RED-Diff @mardani2024reddiff, define the expected field by
$ g_θ (z) = bb(E)_(t, ε) [λ_t (ε_θ (α_t z + σ_t ε, t) - ε)] . $
For numerical inference we replace this expectation by a weighted sum over fixed nodes $(t_k, ε_k, w_k)$ with positive weights summing to one @shapiro2009lectures. Holding the nodes fixed gives the solver and its adjoint the same deterministic field. Let $C$ contain the coordinates fixed at their observed values and $F$ the remaining coordinates. Adding a quadratic observation penalty gives
$ r_F(z) &= g_(θ,F)(z) + ρ_F^2 ⊙ (z_F - z_(0,F)), \
  r_F(z) &= 0, quad z_C = z_(0,C) . $ <eq:residual>

Here, writing $α_k = α_(t_k)$, $σ_k = σ_(t_k)$,
$ g_θ (z) &= sum_k w_k λ_k (ε_θ (α_k z + σ_k ε_k, t_k) - ε_k), \
  λ_k &= λ_(t_k) = λ σ_k slash α_k . $

The weight $λ_t$ includes the scaling from the forward kernel.

== Query weights and observation precision <sec:polarity>

Split the coordinates of $z in bb(R)^n$ into inputs $X$, outputs $Y$ and latents $U$ with
diagonal selection matrices $P_x + P_y + P_u = "Id"$ (pairwise orthogonal), and weight them,
$P = ρ_x P_x + ρ_y P_y + ρ_u P_u$. In the implementation this is a weight vector
$ρ ∈ [0, ∞]^n$:

#figure(
  table(
    columns: (0.7fr, 1.1fr, 1.4fr),
    inset: 4pt,
    align: (col, row) => (if row == 0 { center } else { left }),
    [$ρ_i$], [coordinate $i$ is], [constraint],
    [$∞$], [a hard input], [$z_i = z_(0,i)$, imposed by projection],
    [large, finite], [a soft input (noisy evidence)], [penalty $1 slash 2 ρ_i^2 (z_i - z_(0,i))^2$],
    [small, $> 0$], [an output anchored at a previous value], [a proximal pull towards $z_(0,i)$],
    [$0$], [a free output or latent], [none],
  ),
  caption: [Coordinate weights and their roles in a query.]
) <tab:precision>

For $0<ρ_i<∞$, the soft penalty $1 slash 2 ρ_i^2 (z_i - z_(0,i))^2$ is, up to a
constant, the negative log-likelihood of observing $z_(0,i)$ with Gaussian noise of variance
$ρ_i^(-2)$, so $ρ_i^2$ is the precision (inverse variance) of the evidence about
coordinate $i$. $ρ_i = ∞$ is a noise-free observation, $ρ_i = 0$ no observation at all.

#definition[Query][
  A query is a pair $(ρ, z_0)$ of a weight vector $ρ ∈ [0, ∞]^n$ and an anchor
  $z_0 ∈ bb(R)^n$. It splits the coordinates into the clamped set $C = {i : ρ_i = ∞}$ and the
  free set $F = {i : ρ_i < ∞}$, $m = |F|$. Its data are $p = (z_(0,C), z_(0,F))$ and its
  unknowns are $y = z_F$; the clamped coordinates are fixed to $z_C = z_(0,C)$.
] <def:query>

A warm start changes the initial iterate. A positive output weight changes the residual itself by anchoring that coordinate at its previous value. Either choice can affect branch selection.

Classification fixes the image and frees the label @li2023diffclassifier. Conditional generation fixes the label and frees the image. A partial-image query can leave both the missing pixels and the label free. @sec:mnist compares root finding and reverse diffusion for these tasks.
// ============================================================
// 4. The conservative-field theorem
// ============================================================

= A Potential for the Optimal Noise Predictor <sec:conservative>

The expected noise mismatch has an explicit potential for the optimal predictor. With fixed nodes, a linear correction accounts for the empirical mean of the injected noise.

#theorem[
  The stop-gradient field is conservative. Let the time distribution be supported on a
  compact interval $[t_"min", t_"max"] ⊂ (0, 1)$ (so that $α_t$ and $σ_t$ are bounded away
  from $0$). Assume the log-density is integrable under the expectation below and its spatial gradient admits an integrable dominating function of $(t, ε)$ uniformly on compact sets of $z$. If $ε_θ = ε^*$ is the optimal noise predictor, then
  $ g(z) &= ∇_z Φ(z), \
    Φ(z) &= - bb(E)_(t, ε) [(λ_t σ_t slash α_t) log p_t (α_t z + σ_t ε)] , $
  and for fixed noise nodes the finite-sum field satisfies
  $ g(z) &= ∇_z Φ_K (z) - b, quad b = sum_k w_k λ_k ε_k, \
    Φ_K (z) &= - sum_k w_k (λ_k σ_k slash α_k) log p_(t_k) (α_k z + σ_k ε_k) , $
  where the constant vector $-b$ is the gradient of the linear function $-b^⊤ z$.
] <thm:conservative>

#proof[
  Tweedie's formula for the Gaussian perturbation kernel @efron2011tweedie gives
  $ε^*(x, t) = bb(E)[ε mid(|) x_t = x] = -σ_t ∇_x log p_t (x)$. For a fixed $ε$, the chain
  rule gives
  $ ∇_z log p_t (α_t z + σ_t ε) = α_t ∇ log p_t (α_t z + σ_t ε) . $
  Hence
  $ λ_t ε^*(α_t z + σ_t ε, t) \
    = -(λ_t σ_t slash α_t) ∇_z log p_t (α_t z + σ_t ε) . $
  Since $t ∈ [t_"min", t_"max"] ⊂ (0, 1)$, the weight $λ_t σ_t slash α_t = λ σ_t^2 slash α_t^2$
  is bounded, so averaging over nodes or integrating over $(t, ε)$ commutes with $∇_z$
  (given local uniform integrability of $∇_z log p_t (α_t z + σ_t ε)$, e.g. $p_0$ with
  bounded support or sub-Gaussian tails).
  The $-λ_t ε$ term does not depend on $z$; under the expectation it vanishes, since
  $λ_t$ depends only on $t$ and $bb(E)[ε] = 0$, and for fixed nodes it is the constant $-b$.
]

The identity is checked numerically for a Gaussian mixture, whose $ε^*$ is closed form:
field and $∇Φ$ agree to $3 × 10^(-12)$, and the Jacobian is symmetric to machine precision.

On the constraint $z_C=z_(0,C)$, the free-coordinate residual is the gradient of
$ cal(E)(z) = Φ(z) + 1 slash 2 ||ρ_F ⊙ (z_F-z_(0,F))||^2 . $
For fixed nodes, replace $Φ$ with $Φ_K-b^⊤ z$. Here $Φ_K$ is a weighted sum of negative log-densities. The weight of node $k$ is $w_k λ σ_k^2 slash α_k^2$. Setting the sum of these weights to one fixes the scale of the prior relative to the observation penalty. A learned predictor with a nonsymmetric field Jacobian has no local scalar potential at that point. Root finding still applies.

== Two sources of smoothing <sec:smooth>

$Φ$ is a weighted average of $-log p_t (α_t dot.c + σ_t ε_k)$ over $t$ and $ε_k$. Two
smoothings act on the data density:

- Smoothing in scale. Each $-log p_t (α_t dot.c)$ is the negative log of the data density
  convolved with a Gaussian of width $σ_t slash α_t$ (up to an additive constant). Large $t$
  contributes very flat terms, and the weight $λ σ_t^2 slash α_t^2$ grows with $t$, so
  these terms are emphasized, not suppressed.
- Smoothing in shift. For fixed $t$, $log p_t (α_t dot.c + σ_t ε_k)
  = log p_t (α_t (dot.c + σ_t ε_k slash α_t))$, so averaging over the nodes convolves
  $log p_t (α_t dot.c)$ once more, with the (weighted) distribution of the shifts
  $σ_t ε_k slash α_t$ in $z$-coordinates.

For the expected field, the second average is a Gaussian convolution of the log-density. Finite quadrature instead averages a finite set of shifted copies. The resulting potential can have different stationary points from the original data energy (@sec:levels).

== Noise level and ridge displacement <sec:levels>

The stable answers can move as the smoothing scale changes. To quantify the effect, consider a circle of radius $R$ blurred by isotropic Gaussian noise of standard deviation $s$. Write $h_t = σ_t slash α_t$. For $s,h_t ≪ R$, smoothing gives a log-density
$log p_t (α_t z) ≈ -(r - R)^2 slash (2(s^2 + h_t^2)) - 1 slash 2 log r + "const"$ in
the radius $r = |z|$, whose maximum is at
$ r^* ≈ R - (s^2 + h_t^2) / (2R) $
for a noise-free node ($ε_k = 0$). Nodes with noise average the logarithm over shifts of
variance $h_t^2$, which to second order adds $-(h_t^2 slash 2) space Δ_z log p_t (α_t z)$ to
the potential, and moves the ridge to
$ r^* ≈ R - (s^2 + 2 h_t^2) / (2R) . $
The leading displacement due to diffusion, measured from the zero-level ridge, doubles under shift averaging. On the unit circle with $s=0.05$ and $t=0.03$ ($h_t^2=0.012$), the measured
radii are $0.9927$ (noise-free; the formula gives $0.9927$) and $0.9863 ± 0.0005$ (with
noise; formula $0.9867$) @lenticulum2026.

At higher noise levels the small-noise expansion breaks down. In an example from the documentation @lenticulum2026, whose nodes differ from those of @tab:circle, inferring $y$ at $x = 0$ on the same circle,
node levels $t ≤ 0.05$ return the radius $0.980$, levels $t ≤ 0.2$ return $0.658$, and
levels spanning RED-Diff's full training range $t ≤ 1$ return $0$: the circle has been
smoothed until its density peaks at the centre, and the relation has collapsed to a point.
The inference schedule therefore controls a geometric bias. Low levels better preserve the ring in this example. The compact-time assumption in @thm:conservative permits differentiation under the stated integrability conditions. It gives no bound on this bias.

// ============================================================
// 5. Inference is root finding, and a proximal point
// ============================================================

= Inference <sec:inference>

== The constrained proximal objective

For the optimal predictor, a root of $r_F$ under the clamp is a stationary point of
$ min_(z_C = z_(0,C)) Φ(z) + 1 slash 2 ||ρ_F ⊙ (z_F - z_(0,F))||^2 , $
whose global minimizers form the constrained proximal set. A positive definite
free-coordinate Hessian identifies a strict local minimum (@sec:stable). Which
minimum the solver reaches depends on its initialization. This objective connects
score-based inference to proximal regularization @fang2025proxdm @renaud2024snore.

== Roots, stable roots, and the relation <sec:stable>

For conservative fields, the free-coordinate residual can also vanish at maxima and saddles. We select roots by the following local criterion.

#definition[Answer, stable answer][
  An answer to a query $(ρ, z_0)$ is a configuration $z$ with $r_F (z) = 0$ and
  $z_C = z_(0,C)$. It is stable if, in addition, $"sym"(∂_(z_F) r_F (z)) ≻ 0$. The learned
  relation, for this query, is the set of stable answers
  $ R_θ = { z : & r_F (z) = 0, space z_C = z_(0,C), \
                & "sym"(∂_(z_F) r_F) ≻ 0 } . $ <eq:relation>
] <def:stable>

By @sec:background, a stable answer is a point to which the descent flow $dot(z)_F = -r_F(z)$
is locally attracted; for an exact score or an energy network it is a strict local minimum
of the query energy $cal(E)$. The solver reports both flags, converged and stable.

A multimodal energy may have several stable roots. An anchor changes the query
energy and can favour a nearby branch. Initializing at a previous answer can track
that branch while the initial point stays in its basin of attraction.

== The solver

The solver holds $z_C = z_(0,C)$ fixed and seeks a zero of $r_F$. The implementation
uses a trust region @more1983trustregion @nocedal2006numopt. It takes a Newton step
when the free-block Jacobian passes the definiteness check and a descent step otherwise.
Evaluating the residual costs one network evaluation per noise node.

// ============================================================
// 6. Backpropagation through implicit inference
// ============================================================

= Backpropagation through Implicit Inference <sec:adjoint>

== Setup

From @sec:relation: free coordinates $F$ (finite weight), clamped coordinates $C$
(weight $∞$), and the residual on $F$
$ r_F (z; z_0, ρ, θ)
  = g_θ (z)_F + ρ_F^2 ⊙ (z_F - z_(0,F)), $
with fixed noise nodes (@sec:noise). Inference returns $z^*$ with $r_F (z^*) = 0$ and $z^*_C = z_(0,C)$.
Its Jacobian on the free block is
$ J_(F F) &= ∂_(z_F) r_F \
  &= [sum_k w_k λ_k α_k ∂_x ε_θ (x_k, t_k)]_(F F) + "diag"(ρ_F^2), \
  x_k &= α_k z^* + σ_k ε_k . $ <eq:jacobian>

A downstream loss $ℓ(z^*)$ (e.g. $ℓ = 1 slash 2 ||P_y z^* - y_"true"||^2$) has cotangent
$overline(z) = ∂ℓ slash ∂z^*$: the gradient of the loss with respect to the answer, the vector
that reverse-mode differentiation propagates backwards.

== The Lagrangian

Introduce a multiplier $ν ∈ bb(R)^m$ for the state equation $r_F(z)=0$. The associated Lagrangian is

$ cal(L)(z_F, ν; z_0, ρ, θ)
  &= ℓ(z) + ⟨ν, r_F (z; z_0, ρ, θ)⟩, \
  z &= (z_F, z_(0,C)) . $

State equation ($∂ cal(L) slash ∂ν = 0$): $r_F (z^*; z_0, ρ, θ) = 0$. This is the inference
problem; solve it first, with any locally convergent method.

Adjoint equation ($∂ cal(L) slash ∂z_F = 0$):
$ J_(F F)^⊤ ν = -overline(z)_F . $ <eq:adjoint>

For the optimal predictor and for energy networks, $J_(F F)$ is symmetric. A general noise predictor requires the transpose in @eq:adjoint. For small free blocks we can assemble the Jacobian using $|F|$ vector-Jacobian products. For larger blocks we can apply GMRES matrix-free @saad1986gmres. Each iteration requires one vector-Jacobian product per node.

Gradient: by the implicit function theorem,
$dif ℓ = overline(z)_C^⊤ dif z_(0,C) + ν^⊤ ∂_q r_F dif q$ along every input direction $q$
(the partial derivative taken at fixed $z_F = z^*_F$). Embedding $ν$ in $bb(R)^n$ with
zeros on $C$ in the first row of @tab:gradients (and keeping $ν ∈ bb(R)^m$ in the
remaining rows):

#figure(
  table(
    columns: (0.9fr, 1.3fr, 0.9fr),
    inset: 4pt,
    align: (col, row) => (if row == 0 { center } else { left }),
    [w.r.t.], [gradient], [needs],
    [network parameters $θ$], [$sum_k w_k λ_k (∂_θ ε_θ (x_k, t_k))^⊤ ν$], [one parameter-VJP per node],
    [hard-clamped inputs $z_(0,C)$], [$overline(z)_C + J_(F C)^⊤ ν$], [the off-diagonal Jacobian block],
    [soft targets / anchors $z_(0,F)$], [$-ρ_F^2 ⊙ ν$], [nothing extra],
    [weights $ρ_F$], [$2 ρ_F ⊙ (z^*_F - z_(0,F)) ⊙ ν$], [nothing extra],
  ),
  caption: [Everything is read off the adjoint $ν$.],
) <tab:gradients>

The last row of @tab:gradients gives the sensitivity of an outer loss to finite query weights @pedregosa2016hoag @grazzi2020iteration. It requires no additional linear solve. For the parametrization $ρ_i^2$, the derivative with respect to $ρ_i$ vanishes at zero.

== Numerical derivative checks

The adjoint gives the exact derivative of the map $(z_0, ρ, θ) -> z^*$ defined by the
deterministic residual along a regular branch, with a fixed set of clamped coordinates. On a circle example with the exact score, central differences of the full solve agreed with the adjoint to the reported precision for hard inputs, a mixture mean, a soft target and both query weights (solver tolerance $10^(-12)$). For a centred Gaussian prior with $Φ(y)=κ y^2/2$, the root is $y^*=ρ^2 y_0/(κ+ρ^2)$. Its derivative with respect to $y_0$ is $ρ^2/(κ+ρ^2)$, matching the numerical result to $10^(-6)$.

== The cost

The backward pass solves one adjoint system. A matrix-free solver evaluates a
Jacobian-vector or transposed Jacobian-vector product at each iteration. Once the
adjoint is available, the parameter gradient costs one vector-Jacobian product per
noise node. Memory use is independent of the number of forward iterations.

== Does the noise from inference have to be stored? <sec:noise>

For fixed quadrature, retain the root and enough information to reproduce the nodes. The backward pass evaluates the residual Jacobian at the root using the same nodes.

With fresh noise, a convergent stochastic solver may approach a root of the expected field. Under conditions that permit differentiation under the expectation, independent draws can estimate its Jacobian without bias. Inverting that estimate introduces bias in general: $bb(E)[hat(J)^(-1)] ≠ (bb(E)[hat(J)])^(-1)$. Increasing the sample size can reduce this error. Reusing fixed nodes gives the derivative of the finite-node problem.

== Differentiation and solver convergence

The adjoint differentiates a regular root. An unconverged iterate is instead the output of a finite sequence of solver steps. The implementation uses the following policy.

#figure(
  table(
    columns: (1fr, 1.8fr),
    inset: 4pt,
    align: (col, row) => (if row == 0 { center } else { left }),
    [situation], [what to do],
    [converged, stable], [the adjoint @eq:adjoint is exact],
    [converged, fails stability test], [restart to seek a stable answer. An invertible Jacobian still defines a differentiable branch],
    [not converged, residual small], [continue iterating from the current state (warm start), then backpropagate],
    [not converged, budget exhausted], [backpropagate through the unrolled last $k$ steps (exact for the truncated map), or use Jacobian-free backpropagation @fung2022jfb (replace $J_(F F)^(-1)$ by the identity) as an approximate gradient],
    [no root at all (input outside the relation)], [report the final residual norm as a measure of equation error. Geometric distance to the relation requires a separate estimate],
  ),
  caption: [Backpropagation policy by the solver's flags.],
) <tab:policy>

// ============================================================
// 7. What the learner can represent
// ============================================================

= Universal Approximation by Relations <sec:universal>

The previous sections define what inference computes for a given $θ$. This section says
what the family of learners can represent. Expressiveness only: whether training reaches
such parameters is a separate question, taken up in @sec:open.

== The objects

The learner has fixed nodes $(t_k, ε_k, w_k)$, $w_k > 0$, weight $λ > 0$, and (with
$α_k = α_(t_k)$, $σ_k = σ_(t_k)$ as in @sec:relation) the field
$ g_θ (z) &= sum_k w_k λ_k (ε_θ (α_k z + σ_k ε_k, t_k) - ε_k), \
  λ_k &= λ σ_k slash α_k . $

For an energy network (@def:energy), $ε_θ = σ_t ∇_x E_θ$, the chain rule
$∇_z E_θ (α_k z + σ_k ε_k) = α_k ∇_x E_θ (α_k z + σ_k ε_k)$ shows that the field is a
gradient, $g_θ = ∇ U_θ$, with
$ U_θ (z) &= sum_k c_k E_θ (α_k z + σ_k ε_k, t_k) - b^⊤ z, \
  c_k &= (w_k λ σ_k^2) slash α_k^2 > 0, quad
  b = sum_k w_k λ_k ε_k . $

A query (@def:query) clamps the coordinates $C$ at $z_C$ and anchors the free coordinates
$F$ (with $m = |F|$) at $z_(0,F)$ with weights $ρ_F ∈ [0, ∞)^m$. With its data
$p = (z_(0,C), z_(0,F))$ and unknowns $y = z_F$, its residual is
$ r_θ (p, y)
  = g_(θ,F) (z_C, y) + ρ_F^2 ⊙ (y - z_(0,F)) , $
and, as in @def:stable, an answer is a zero $y$ of $r_θ (p, dot.c)$, and it is stable
if $"sym" ∂_y r_θ (p, y) ≻ 0$; for an energy network that is a strict local minimum of
$U_θ (z_C, dot.c) + 1 slash 2 ||ρ_F ⊙ (y - z_(0,F))||^2$.

A target is any $C^1$ vector field $G : bb(R)^n -> bb(R)^n$, or for energy networks
$G = ∇Ψ$ with $Ψ in C^2$. The query turns it into a residual $r_G$ in the same way.

== Regularity

The persistence result needs the target's answers to be well separated and well
conditioned, and needs to know where to look for them.

#definition[Regular residual][
  Let $Q$ (a set of query data) and $cal(Y) ⊂ bb(R)^m$ (an answer window) be compact. A
  residual $r$, $C^1$ on an open set $N ⊃ Q × cal(Y)$, is regular on $(Q, cal(Y))$ if:
- (R1) at every zero $(p, y) in Q × cal(Y)$, $J = ∂_y r(p, y)$ is invertible and
    $λ_"min" ("sym" J) ≠ 0$;
- (R2) $r(p, y) ≠ 0$ for $p in Q$ and $y in ∂cal(Y)$ (no answer on the boundary of the window).
] <def:regular>

#definition[Branch point][
  A branch point of $r$ is a zero $(p, y)$ at which $∂_y r(p, y)$ is singular. There the
  implicit function theorem does not apply, and the number of answers can change as $p$
  moves. On the circle, $r = (x^2 + y^2 - 1) y$ with the query $x -> y$ has branch points
  at $x = ±1$, $y=0$. There the two nonzero branches $y=±sqrt(1-x^2)$ meet the branch $y=0$, which exists for all $x$.
] <def:branch>

(R1) says every answer is nondegenerate and is clearly stable ($λ_"min" > 0$) or clearly
unstable ($λ_"min" < 0$). Only the smallest eigenvalue of $"sym" J$ enters: the constant
$μ$ of @lem:persistence controls it and $σ_"min" (J)$, and nothing else is used. For a
gradient, $J$ is the Hessian block and (R1) says that every critical point in the fibre is
nondegenerate, i.e. the Hessian block has no zero eigenvalue (a Morse condition on the
fibres: a Morse function is one all of whose critical points have an invertible Hessian).
It excludes branch points (@def:branch); @sec:open
discusses what happens at them.

== Answers persist

#lemma[
  Persistence of answers. Let $r$ be regular on $(Q, cal(Y))$. There are a compact
  set $W ⊂ N$ containing a uniform fibrewise neighbourhood of $Q × cal(Y)$ and constants $μ > 0$, $δ_0 > 0$ such that for every
  $tilde(r) in C^1(N)$ with
  $ sup_W (|tilde(r) - r| + ||∂_y tilde(r) - ∂_y r||) ≤ δ ≤ δ_0 $
  and every $p in Q$, the zeros of $tilde(r)(p, dot.c)$ in $cal(Y)$ and those of $r(p, dot.c)$ in $cal(Y)$
  are in a bijection that moves no zero by more than $2δ slash μ$ and preserves stability.
  Moreover $tilde(r)$ is regular on $(Q, cal(Y))$ with constant $μ slash 2$.
] <lem:persistence>

For a nonempty zero set, $μ$ is the minimum over the zeros of $r$ in $Q × cal(Y)$ of
$min{σ_"min" (J), |λ_"min" ("sym" J)|}$, and $||dot.c||$ is the operator 2-norm.

#proof[
  If the target has no zeros in the compact window, $|r|$ has a positive minimum there. Any smaller uniform perturbation preserves the empty zero set, and any $μ > 0$ suffices. Otherwise,
  let $cal(Z) = {(p, y) in Q × cal(Y) : r(p, y) = 0}$; it is compact, and $μ > 0$ because
  $σ_"min"$ and $λ_"min" ∘ "sym"$ are continuous and positive in absolute value on $cal(Z)$ by
  (R1). By (R2), $d_0 = min_((p,y) in cal(Z)) "dist"(y, bb(R)^m ∖ cal(Y)) > 0$. Choose $r_0 ∈ (0, d_0)$
  so small that $W = {(p, y) : p in Q, "dist"(y, cal(Y)) ≤ r_0} ⊂ N$ and, by uniform continuity of
  $∂_y r$ on $W$, $||∂_y r(p, y) - ∂_y r(p, y_0)|| ≤ μ slash 4$ whenever $(p, y_0) in cal(Z)$ and
  $|y - y_0| ≤ r_0$. Let $c > 0$ be the constant of Step 4 and set
  $δ_0 = min{μ slash 4, μ r_0 slash 4, c slash 2}$.

  Step 1: one zero per ball. Fix $(p, y_0) in cal(Z)$, $J_0 = ∂_y r(p, y_0)$,
  $B = overline(B)(y_0, r_0) ⊂ cal(Y)$ (as $r_0 < d_0$), and let $δ ≤ δ_0$. For $y, y' in B$,
  $tilde(r)(p, y) - tilde(r)(p, y') = M(y - y')$ with
  $M = integral_0^1 ∂_y tilde(r)(p, y' + s(y - y')) dif s = J_0 + E$, $||E|| ≤ μ slash 4 + δ ≤ μ slash 2$.
  So $σ_"min" (M) ≥ μ slash 2 > 0$ and $tilde(r)(p, dot.c)$ has at most one zero in $B$. (With
  $tilde(r) = r$: distinct zeros of $r(p, dot.c)$ are more than $r_0$ apart.)

  Step 2: existence. $T(y) = y - J_0^(-1) tilde(r)(p, y)$ has
  $||∂T|| = ||J_0^(-1)(J_0 - ∂_y tilde(r))|| ≤ μ^(-1) dot.c μ slash 2 = 1 slash 2$ on $B$, and
  $|T(y_0) - y_0| = |J_0^(-1)(tilde(r) - r)(p, y_0)| ≤ δ slash μ$. With $η = 2δ slash μ ≤ r_0 slash 2$, $T$
  maps $overline(B)(y_0, η) ⊂ cal(Y)$ into itself ($η slash 2 + δ slash μ = η$) and contracts, so it has a
  fixed point $tilde(y) in cal(Y)$: $tilde(r)(p, tilde(y)) = 0$ and $|tilde(y) - y_0| ≤ 2δ slash μ$.

  Step 3: stability is kept. $∂_y tilde(r)(p, tilde(y)) = J_0 + E'$ with $||E'|| ≤ μ slash 2$.
  By Weyl's inequality @horn2012matrix (the eigenvalues of a symmetric matrix move by at
  most the operator norm of the perturbation, and $||"sym" E'|| ≤ ||E'||$)
  $|λ_"min" ("sym"(J_0 + E')) - λ_"min" ("sym" J_0)| ≤ μ slash 2 < |λ_"min" ("sym" J_0)|$: the sign
  is the same, and both $σ_"min"$ and $|λ_"min"|$ are at least $μ slash 2$.

  Step 4: no other zeros. The set of $(p, y) in Q × cal(Y)$ at distance $≥ r_0$ in $y$ from every
  zero of $r(p, dot.c)$ is closed (each zero continues to nearby $p'$ by the implicit function
  theorem, since $J_0$ is invertible and $y_0$ is interior to $cal(Y)$), hence compact, and
  $r ≠ 0$ on it, so $|r| ≥ c > 0$ there; then $|tilde(r)| ≥ c - δ ≥ c slash 2 > 0$. Every
  zero of $tilde(r)(p, dot.c)$ in $cal(Y)$ therefore lies within $r_0$ of a zero $y_0$ of
  $r(p, dot.c)$, where by Steps 1 and 2 it is the fixed point $tilde(y)$ found for $y_0$.
  The assignment $y_0 |-> tilde(y)$ is injective: two zeros of $r(p, dot.c)$ are more than
  $r_0$ apart, while $tilde(y)$ lies within $η ≤ r_0 slash 2$ of its $y_0$. This is the
  bijection. Since $∂cal(Y)$ is at distance at least $d_0 > r_0$ from every zero of $r$, it lies in
  the set above, so $tilde(r) ≠ 0$ on $∂cal(Y)$ (R2), and Step 3 gives (R1) with constant
  $μ slash 2$.
]

== The approximation statements

The network enters $U_θ$ only through the node sum, so the question is whether every
target energy is a $U_θ$. Suppose some node time $t_* = t_(k_*)$ differs from all other
node times (distinct times suffice; $K = 1$ is the simplest case). On a compact set $K_0$
containing all $z = (z_C, y)$ with $(p, y) in W$, set
$ E^*(u, t_*) = 1 / c_(k_*) [Ψ(z) + b^⊤ z]_(z = (u - σ_* ε_(k_*)) slash α_*) , $
let $E^*(dot.c, t_k) = 0$ at the other node times, and join the levels smoothly in $t$.
Then $U_(E^*) = Ψ$ on $K_0$: the network term reproduces the target exactly and cancels the
linear term $-b^⊤ z$. This construction requires one isolated node time.

One-hidden-layer networks whose activation is $C^k$ and not a polynomial are dense in
$C^k$ on compact sets, with all derivatives up to order $k$ (@pinkus1999mlp, Theorem 4.1;
see also @hornik1991approximation). Take $k = 2$ and approximate $E^*$ within $β$ in $C^2$
(using Euclidean and operator norms for gradients and Hessians) on the compact set of node
inputs $(α_k z + σ_k ε_k, t_k)$, $z in K_0$. Since $α_k ≤ 1$, the chain rule gives
$||U_θ - Ψ||_(C^2(K_0)) ≤ β sum_k c_k$, and the residuals differ by $∇_F U_θ - ∇_F Ψ$
(the precision term is the same), so their distance in the sense of @lem:persistence is at
most $2 β sum_k c_k$. Choosing $2 β sum_k c_k ≤ τ$ gives:

#theorem[
  Energy networks. Assume some node time differs from all others, let the energy network
  $E_θ (u, t)$ be a one-hidden-layer network in $(u, t)$ with a $C^2$ activation that is not
  a polynomial, and let $Ψ in C^2$ have answers regular on $(Q, cal(Y))$ with
  constant $μ$. For every $τ > 0$ there are parameters $θ$ (of sufficient width) with
  $ sup_W (|r_θ - r_Ψ| + ||∂_y r_θ - ∂_y r_Ψ||) ≤ τ, $
  and consequently, for $τ ≤ δ_0$ (@lem:persistence), the answers of the learner and of the
  target are in a stability-preserving bijection that moves no answer by more than
  $2τ slash μ$, uniformly in $p in Q$.
] <thm:energy>

#theorem[
  ε-networks. Under the same assumption on the node times, the same statement holds for
  a noise-prediction network $ε_θ (u, t)$ with a $C^1$ activation that is not a polynomial,
  against any target field $G in C^1$ with regular answers (gradient or not), with $r_θ$
  the residual built from $ε_θ$ and $r_G$ the residual built from $G$.
] <thm:field>

For the vector-field theorem, prescribe the predictor at the distinguished time by undoing the affine node map and setting its value to $(G(z)+b)/(w_(k_*) λ_(k_*))$. Set its value to zero at the remaining node times and interpolate smoothly in time. Componentwise $C^1$ approximation then controls the field and its free-coordinate Jacobian. Both theorems concern representation. Learning such parameters from samples is a separate question (@sec:open).

== Which targets are regular

The following examples give explicit conditioning constants or curvature tests.

+ Functions. For $y = f(x)$ with $f in C^2$ on a neighbourhood of a compact set $D$, take
  $Ψ(x, y) = 1 slash 2 |y - f(x)|^2$ and the query $x -> y$ with $ρ_y = 0$. Then
  $r = y - f(x)$, $J = I$ and $μ = 1$. With $cal(Y)$ a ball containing $f(D)$ in its interior,
  the learner's single answer approximates $f$ uniformly on $D$: universal approximation
  of functions is the special case of one branch.
+ Finitely many branches. For $d_y = 1$ and disjoint $C^2$ branches $f_1 < dots < f_q$ over $D$,
  take $Ψ = 1 slash 2 product_i (y - f_i (x))^2$. Its $y$-derivative is a polynomial of degree
  $2q - 1$ in $y$ with $2q - 1$ simple real roots: the minima $y = f_i (x)$, where
  $∂_y^2 Ψ = product_(j ≠ i) (f_i - f_j)^2 > 0$, and, by Rolle's theorem, one maximum between
  each pair. So (R1) holds, and (R2) holds for $cal(Y) = [-R, R]$ with $R$ large.
+ The circle away from its branch points. Take $Ψ = 1 slash 4 (x^2 + y^2 - 1)^2$, the query
  $x -> y$ with $ρ_y = 0$, and $|x| ≤ 1 - κ$ with $κ ∈ (0, 1)$. The residual $r = (x^2 + y^2 - 1) y$ has the
  stable answers $y = ± sqrt(1 - x^2)$ with $∂_y r = 2 y^2 ≥ 2 κ (2 - κ)$, and the unstable
  answer $y = 0$ with $∂_y r = x^2 - 1 ≤ -κ(2 - κ)$. Hence $μ = κ(2 - κ)$, and the guarantee
  $2δ slash μ$ degrades like $1 slash κ$ as the query approaches the branch points $x = ±1$.

// ============================================================
// 8. Composition
// ============================================================

= Composing Diffusion Factors <sec:composition>
Composing relations works under fiber product the resulting structure is a bipartite factor graph of variables and relations/factors.
Suppose $M$ factors act on the same state $z$ with compatible scales. Their combined residual is $r(z)=sum_j r_j (z)$. Every common zero is a zero of the sum. The sum may also vanish where nonzero fields cancel. If $r_j=∇U_j$, the pooled potential is $sum_j U_j$, and its exponential $exp(-sum_j U_j)$ is the product of the unnormalized densities $exp(-U_j)$. This is the product-of-experts construction @hinton2002poe @du2023reduce. Normalization constants independent of $z$ drop out of the gradient. The adjoint uses the pooled Jacobian $sum_j ∂r_j$.

Training on residual values at observed states alone admits the trivial solution $r_θ ≡ 0$. Such a field fits every observed zero but has no stable root under @def:stable. Contrastive objectives are one way to distinguish data configurations from alternatives @lecun2006tutorial.

// ============================================================
// 9. Experiments
// ============================================================

= Experiments <sec:experiment>

Gaussian priors and Gaussian mixtures give reference posteriors for linear
measurements with Gaussian noise. The posterior mixture parameters and mean have
closed forms. Its modes can be located numerically using the exact density. We use
these references to assess inference, derivatives, and root displacement in denoising,
inpainting, and deblurring. The MNIST experiments evaluate prediction and generation
without an analytic reference posterior.

The inverse problem. A signal $x ∈ bb(R)^d$ is drawn from the prior; a subset of its
coordinates is observed with Gaussian noise, $y = x_O + v$, $v tilde cal(N)(0, σ_v^2 I)$, and
the rest is missing. In the query language of @sec:polarity this is the query
$ρ_i = 1 slash σ_v$ on the observed coordinates, anchored at the observation, and $ρ_i = 0$
on the missing ones: no machinery beyond the query-weight vector is needed. For the Gaussian reference experiments we set $ε_k=0$. This removes shift averaging and preserves smoothing at each noise level. We use eight levels $t_k$ evenly spaced in $[0.002, t_"max"]$ and the density
calibration of $λ$ (the one with $sum_k w_k λ σ_k^2 slash α_k^2 = 1$, @thm:conservative),
under which $Φ$ is scaled in the same units as the negative log-likelihood. On a laptop
CPU the inpainting experiment with the exact predictor runs in about a minute, the one with
learned networks in about fifteen, and the deblurring experiment in about twenty, most of
it training; the MNIST experiment needs a GPU and about three hours. The scripts and their
output are in the paper's `experiments/` folder.

== Denoising with a Gaussian prior: the answer and its gradient

Take the prior $cal(N)(0, v_0 I)$ with $v_0 = 1$, $d = 2$, every coordinate observed, and
$σ_v = 0.5$. The noise-free node at level $t_k$ contributes $-log p_(t_k) (α_k z)
= |z|^2 #h(0em) slash (2(v_0 + h_k^2)) + "const"$, so the induced prior is Gaussian with precision
$ κ = λ sum_k w_k h_k^2 / (v_0 + h_k^2) = 0.98004 , $
slightly below $1 slash v_0$ because of the smoothing of @sec:levels, and the answer to the
query is the shrinkage $z^* = ρ^2 y slash (κ + ρ^2)$. Three checks:

+ Inference. Over twenty queries with $ρ ∈ {0.5, 1, 2, 5}$ the solver's answer agrees
  with the closed form to $1.7 × 10^(-16)$.
+ The adjoint. For the mean loss $1 slash 2 |z^* - x|^2$ over $400$ samples, the
  derivative with respect to a shared weight $ρ$, read off the adjoint
  (@tab:gradients), is $-0.1454706032$ at $ρ = 1.3$; a central finite difference of the
  full solve gives $-0.1454706033$.
+ Learning the observation weight. Gradient descent on $log ρ$ with this adjoint gradient, started
  at $ρ = 0.5$, converges to $ρ = 1.93081$ (@fig:inpainting b). The linear estimator
  $c y$ that minimizes the empirical squared error has
  $c = sum_i y_i^⊤ x_i slash sum_i y_i^⊤ y_i$, i.e. $ρ^2 = κ c slash (1 - c)$, which gives
  $1.93081$: the learned weight is the optimum to all printed digits. In the population
  limit the optimal shrinkage is $v_0 slash (v_0 + σ_v^2)$, the posterior mean, so the
  optimum is $ρ^2 = κ v_0 slash σ_v^2$, i.e. $ρ = 1.97994$: the inverse noise standard deviation
  $1 slash σ_v = 2$, corrected by the factor $sqrt(κ v_0)$ that compensates the smoothing.


For a two-cluster prior with centres $(±1,0)$ and width $0.3$, the fitted weight is $ρ=2.204$. The mean loss falls from $0.1169$ at $ρ=1/σ_v$ to $0.1164$. The exact posterior mean gives $0.1038$. The posterior mean minimizes expected squared error, whereas a stable root locates a local mode of the smoothed posterior. Adjusting the weight closes little of the observed gap.

#figure(
  placement: top,
  scope: "parent",
  image("fig_inpainting.svg", width: 100%),
  caption: [Noisy inpainting with an exact prior. (a) A circle prior; $x$ is observed with
  noise and $y$ is missing. The upper stable answer (solid, one marker per inference
  setting) against the largest inference level $t_"max"$, and the exact posterior mode
  (dashed). Small levels recover the mode; larger levels pull the answer towards the
  centre, and at $x = 0.9$ the two branches $y = ± 0.43$ merge into one answer $y = 0$ by
  $t_"max" = 0.2$. (b) Learning a shared weight $ρ$ by the adjoint for a Gaussian prior and
  $σ_v = 0.5$: the iterates converge to the empirical optimum $1.9308$ computed in closed
  form, not to the nominal $1 slash σ_v = 2$.],
) <fig:inpainting>

== Inpainting on a circle: several answers, and the price of smoothing

The second prior is the circle of @sec:levels: a mixture of $400$ components of width
$s = 0.05$ on the unit circle. The coordinate $x$ is observed with $σ_v = 0.05$
($ρ_x = 20$), and $y$ is missing ($ρ_y = 0$). For $|x| < 1$ the exact posterior has two
modes, $y ≈ ± sqrt(1 - x^2)$, and the relation should return both.

@tab:circle lists the stable answers found from $25$ starts (`implicit_roots`) against the
exact posterior modes. For every observation tested and every $t_"max" ≤ 0.1$, exactly two stable
answers are found, one per mode, and none spurious. The distance to the exact modes is
$< 0.002$ for $t_"max" = 0.01$ and grows with the level, as @sec:levels predicts. At
$x = 0.9$ and $t_"max" = 0.2$ the two branches have merged: the smoothing has erased the gap
between them, the posterior's branch structure is lost, and a single stable answer
$y = 0$ remains. This is a branch point (@def:branch) crossed by the smoothing rather than by
the query, and @lem:persistence does not apply across it.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    inset: 3.5pt,
    align: (col, row) => (if row == 0 { center } else { right }),
    stroke: (x, y) => (top: if y <= 1 { 0.6pt } else { 0pt }, bottom: 0.6pt),
    [$x$ observed], [$t_"max"$], [stable answers $y$], [distance to modes],
    [$0.0$], [$0.01$], [$± 0.9981$], [$0.0006$],
    [], [$0.05$], [$± 0.9910$], [$0.0077$],
    [], [$0.10$], [$± 0.9714$], [$0.0274$],
    [], [$0.20$], [$± 0.8592$], [$0.1395$],
    [$0.6$], [$0.01$], [$± 0.7976$], [$0.0008$],
    [], [$0.05$], [$± 0.7887$], [$0.0097$],
    [], [$0.10$], [$± 0.7639$], [$0.0345$],
    [], [$0.20$], [$± 0.6151$], [$0.1834$],
    [$0.9$], [$0.01$], [$± 0.4315$], [$0.0015$],
    [], [$0.05$], [$± 0.4148$], [$0.0182$],
    [], [$0.10$], [$± 0.3655$], [$0.0676$],
    [], [$0.20$], [$0$ (merged)], [n/a],
  ),
  caption: [Circle prior: stable answers against the exact posterior modes, which are
  $y = ± 0.9987$, $± 0.7984$ and $± 0.4330$ for $x = 0, 0.6, 0.9$.],
) <tab:circle>

The bias formula. For noise-free nodes at several levels, the argument of @sec:levels
gives a weighted version of the one-level prediction: each level contributes a ridge at
$R - (s^2 + h_k^2) slash (2R)$ with curvature $1 slash (s^2 + h_k^2)$ and weight
$overline(w)_k ∝ w_k h_k^2$, so the combined ridge is at
$ r^* ≈ R - 1 / (2R) dot.c (sum_k overline(w)_k) / (sum_k overline(w)_k slash (s^2 + h_k^2)) , $
a weighted harmonic mean of the smoothing variances $s^2 + h_k^2$. At $x = 0$ the predicted
and measured radii are $0.99811$ and $0.99811$ ($t_"max" = 0.01$), $0.99700$ and
$0.99699$ ($0.02$), $0.99114$ and $0.99100$ ($0.05$), $0.97282$ and $0.97137$ ($0.1$); the
exact posterior mode is at $0.99875$. The prediction is a second-order expansion in
$h_k slash R$ and degrades, as it should, as the levels grow.

Branch selection. Started exactly on the symmetry axis, $z = (0.6, 0)$, where the
field has no preferred side, a weak anchor $ρ_y = 0.3$ at $y_0 = +0.3$ returns the upper
answer $y = +0.7874$, and at $y_0 = -0.3$ the lower answer $y = -0.7874$; both converged and
stable. Without an anchor the solver also converges to a stable answer, but to whichever
branch its first negative-curvature step happens to choose ($y = -0.7887$ here). The anchor
costs a bias of $0.0013$ towards $y_0$ and buys a chosen branch: the role of a nonzero
$ρ_y$ claimed in @sec:polarity.

== Learned networks: how far do the answers move?

The optimal predictor defines a reference field for each quadrature. By @lem:persistence, if the
learned residual is within $δ$ of the target's in $C^1$, every answer persists, keeps its
stability, and moves by at most $2δ slash μ$. Here the target is the exact relation of the
circle (with $t_"max" = 0.05$), so all three quantities can be measured.

Setup. Two networks with two hidden layers of $128$ `swish` units learn the circle prior
by denoising score matching (@def:noise-predictor) from fresh samples of the mixture, on
levels $t ∈ [0.001, 0.06]$, with Adam and a cosine learning-rate schedule: an
$ε$-network ($18 thin 050$ parameters), which models the noise directly, and an energy network
(@def:energy, $17 thin 921$ parameters), whose prediction $σ_t ∇ E_θ$ is a gradient by
construction. Snapshots are taken after $250$, $1000$, $4000$ and $12 thin 000$ steps of batch
$512$. Each snapshot is used as a relation with the same nodes and $λ$ as the target and
asked the inpainting queries of @tab:circle ($x ∈ {0, 0.3, 0.6, 0.9}$ observed with
$σ_v = 0.05$, $y$ missing). For each exact answer $y_0$ we record $μ$ (as defined after
@lem:persistence, from the exact Jacobian), the $C^1$ distance
$δ = sup |tilde(r) - r| + sup ||∂ tilde(r) - ∂ r||$ over a disc of radius $0.05$ around $y_0$
(a local stand-in for the supremum over $W$), and how far the nearest learned answer lies.
We search from $25$ starts and record the distinct stable roots reached.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 11,
    inset: 3.2pt,
    align: (col, row) => (if row <= 1 { center } else { right }),
    stroke: (x, y) => (top: if y <= 2 { 0.6pt } else { 0pt }, bottom: 0.6pt),
    table.cell(rowspan: 2, align: horizon)[steps],
    table.cell(colspan: 5)[$ε$-network],
    table.cell(colspan: 5)[energy network],
    [excess loss], [moved, $x = 0.6$], [$2δ slash μ$], [moved, $x = 0.9$], [$2δ slash μ$],
    [excess loss], [moved, $x = 0.6$], [$2δ slash μ$], [moved, $x = 0.9$], [$2δ slash μ$],
    [$250$], [$0.0605$], [$0.0220$], [$1.46$], [one branch found], [$6.25$],
             [$0.0485$], [$0.0251$], [$1.06$], [$0.0244$], [$3.56$],
    [$1000$], [$0.0174$], [$0.0165$], [$0.579$], [$0.0809$], [$2.05$],
              [$0.0129$], [$0.0321$], [$0.280$], [$0.0246$], [$0.609$],
    [$4000$], [$0.0074$], [$0.0209$], [$0.190$], [$0.0660$], [$0.923$],
              [$0.0052$], [$0.0220$], [$0.150$], [$0.0950$], [$0.610$],
    [$12 thin 000$], [$0.0010$], [$0.0116$], [$0.155$], [$0.0137$], [$0.502$],
                [$0.0006$], [$0.0033$], [$0.0765$], [$0.0117$], [$0.298$],
  ),
  caption: [Learned networks on the circle ($t_"max" = 0.05$). Excess loss: held-out
  denoising loss per coordinate above the exact predictor's ($0.6667$, the Bayes optimum).
  Moved: distance of the farthest exact answer from its nearest learned answer.
  $2δ slash μ$ uses a local estimate of the field and Jacobian errors. The values of $μ$ are $33.5$ at $x=0.6$ and $8.76$ at $x=0.9$. Results for $x=0$ and $0.3$ are in `experiments/`.],
) <tab:learned>

Results (@tab:learned).

+ For the matched roots, the local estimate $2δ slash μ$ exceeds the observed displacement. At $12 thin 000$ steps the Jacobian error is four to eleven times the residual error. A sharper local prediction uses the residual error at the reference root, $|J_0^(-1)(tilde(r)-r)(p,y_0)|$. For the energy network at $x=0.6$, this gives $0.00331$ against an observed displacement of $0.00334$.
+ Near the branch point ($x=0.9$), $μ$ is roughly four to six times smaller than for the other queries. After $250$ steps, the search found only one stable answer for the noise network from $25$ starts. In the other cases it found both branches. A finite search can miss roots, and the local error estimate does not establish the uniform hypotheses of @lem:persistence.
+ Loss is not the controlling quantity. The held-out loss falls monotonically, but the
  displacement need not (for the $ε$-network at $x = 0.6$ it is larger after $4000$ steps
  than after $1000$): the loss is an average over the data and the levels, while the
  displacement depends on the field's error at one point, divided by the conditioning
  there. This is the content of @lem:persistence.
+ Energy against $ε$. The energy network's field is a gradient to machine precision
  (relative Jacobian asymmetry $< 3 × 10^(-16)$; the $ε$-network's is $0.5$–$9 %$), its loss is slightly lower at every budget, and after $12 thin 000$ steps its
  answers are within $0.012$ of the exact ones at all four queries (the $ε$-network's within
  $0.014$), closer at three of the four and two to three and a half times closer at
  $x = 0.3$ and $0.6$. It costs about $5.5$ times as much per training step
  ($572$ s against $103$ s for $12 thin 000$ steps on a laptop CPU), the price of the second
  derivative in its loss.

== Deblurring: the measurement as a second factor <sec:deblurring>

Inpainting observes coordinates; most inverse problems observe a linear function of them.
Here a signal $x ∈ bb(R)^(16)$ is drawn from a mixture of "bars": a template is the
indicator of $2$ to $5$ consecutive coordinates at any position ($54$ templates), and $x$ is
a template plus Gaussian noise of width $s = 0.1$. It is blurred by a Gaussian kernel of
width $2$ pixels (rows normalized, cut at the boundary; the blur matrix $A$ has condition
number $5.6 × 10^6$) and observed with noise, $y = A x + v$, $σ_v = 0.1$. No coordinate is
observed, so the query-weight vector cannot carry the evidence, and the query is $ρ = 0$ on
every coordinate. The likelihood enters instead as a second relation, the residual
$ r_"meas" (z) = A^⊤ (A z - y) slash σ_v^2 , $
the field of the energy $|A z - y|^2 slash (2 σ_v^2)$, pooled with the diffusion prior by
adding fields (@sec:composition). Both factors are gradients, so the pooled relation has an
energy, and stable answers are local modes of the smoothed posterior. For comparison, the original posterior is a mixture of $54$ Gaussians with a closed-form mean. We approximate its maximum a posteriori (MAP) estimate by starting expectation-maximization (EM) from the eight most probable components and retaining the mode of highest posterior density. We call this the reference MAP candidate. Over $200$ test signals we report
the error $1 slash 2 |hat(x) - x|^2$ and how often the template nearest to $hat(x)$ is the
true one ("bar recovered"). The relation is asked in two ways: one answer, by point
inference started at the Wiener (best linear) estimate; and lowest energy, the stable
answer of lowest pooled energy among those found from $13$ starts (the Wiener estimate and
$12$ random perturbations of it, of size $0.5$ per coordinate).

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 7,
    inset: 3.2pt,
    align: (col, row) => (if row == 0 { center } else if col == 0 { left } else { right }),
    stroke: (x, y) => (top: if y <= 1 { 0.6pt } else { 0pt }, bottom: 0.6pt),
    [estimate], [$t_"max"$], [error], [bar recovered], [distance to reference],
    [same bar as reference], [answers per query],
    [Wiener (best linear)], [], [$0.438$], [$57.0 %$], [], [], [],
    [exact posterior mean (MMSE)], [], [$0.181$], [$75.5 %$], [], [], [],
    [reference MAP candidate], [], [$0.205$], [$78.5 %$], [], [], [],
    [exact local mode from Wiener], [], [$0.310$], [$58.0 %$], [], [], [],
    [relation, one answer], [$0.01$], [$0.313$], [$57.0 %$], [$0.0094$], [], [$1$],
    [], [$0.03$], [$0.310$], [$57.0 %$], [$0.0446$], [], [$1$],
    [], [$0.05$], [$0.307$], [$57.5 %$], [$0.0863$], [], [$1$],
    [], [$0.10$], [$0.300$], [$60.0 %$], [$0.180$], [], [$1$],
    [relation, lowest energy], [$0.01$], [$0.219$], [$76.5 %$], [$0.0087$], [$95 %$], [$8.6$],
    [], [$0.03$], [$0.233$], [$74.0 %$], [$0.0408$], [$92 %$], [$8.5$],
    [], [$0.05$], [$0.246$], [$72.0 %$], [$0.0800$], [$90 %$], [$8.1$],
    [], [$0.10$], [$0.266$], [$68.0 %$], [$0.182$], [$86 %$], [$5.2$],
  ),
  caption: [Deblurring with the exact bar prior, $200$ test signals. Error: mean of
  $1 slash 2 |hat(x) - x|^2$. Distance to reference: median distance of the answer to the
  exact posterior mode reached by EM from the same (Wiener) start (one answer), or to the
  reference MAP candidate (lowest energy). Same bar as reference: the answer's nearest template is the reference candidate's.
  The one-answer solve returned a stable answer in every query.],
) <tab:deblur>

Results (@tab:deblur).

+ Point inference finds the local mode. From the Wiener start the answer is stable in
  every query and lies within $0.0094$ (median) of the exact posterior mode that EM reaches
  from the same start, at $t_"max" = 0.01$; the distance grows with $t_"max"$, as on the circle.
  But that mode is a poor estimate: it has a smaller error than the Wiener estimate
  ($0.31$ against $0.44$) but recovers the bar no more often ($58$ against $57 %$). The
  posterior is multimodal (blurred bars of neighbouring positions and lengths look alike),
  and the mode in whose basin the Wiener start lies has the wrong bar in $42 %$ of the
  queries, against $21.5 %$ for the reference candidate.
+ At $t_"max"=0.01$, ranking the stable answers by energy selects the reference MAP candidate's bar in $95 %$ of queries. The median distance to that candidate is $0.0087$. Bar recovery reaches $76.5 %$, compared with $78.5 %$ for the reference candidate.
+ As $t_"max"$ increases to $0.1$, the mean number of distinct answers found falls from $8.6$ to $5.2$. Bar recovery falls to $68 %$ for energy ranking and rises to $60 %$ for the single Wiener start.
+ The exact posterior mean has the lowest observed squared-error loss ($0.181$). The MAP candidate has a higher loss ($0.205$) but recovers more bars. These metrics reward different properties of an estimate.

A learned prior. An $ε$-network (three hidden layers of $256$ `swish` units, $141 thin 840$
parameters, $20 thin 000$ steps of batch $512$, nine to fifteen minutes on a laptop CPU) learns the bar
prior as the networks of @tab:learned learned the circle, and replaces the analytic predictor at $t_"max" = 0.03$; the
measurement factor is unchanged. For each query, $y_0$ is the exact-prior root reached from the Wiener estimate. The local conditioning factor is $μ=57.6$ to the reported precision. We estimate the local error $δ$ using the largest residual and Jacobian errors observed at $30$ random points in a ball around $y_0$. Its radius is $2δ(y_0)/μ$, where $δ(y_0)$ is the pointwise error estimate.

- Starting at $y_0$ gave a stable answer in all $200$ queries. All measured displacements were below the sampled estimate $2δ/μ$, including the $14 %$ of cases where $δ>μ/4$. The median first-order prediction and measured displacement were $0.0176$ and $0.0178$. These sampled errors do not certify a supremum over the window.
- But persistence is local. Started at the Wiener estimate, like the exact solve, the
  learned relation reaches a stable answer in $96 %$ of the queries, but one within
  $2δ slash μ$ of the exact answer in only $78 %$: in the others the small changes of the
  field move the boundary between basins, and the solver ends in a different mode. Over the
  stable answers the learned prior recovers the bar in $52.4 %$ of the queries, against
  $57.1 %$ for the exact prior. The lemma guarantees that every answer has a counterpart; it
  says nothing about which of them a given start reaches.

== MNIST in both directions <sec:mnist>

We trained one diffusion model on MNIST images and their labels @lecun1998mnist. Each query uses the same weights and specifies its observed coordinates through the query-weight vector (@sec:polarity). Everything below was run for this paper on one RTX 3080 GPU (10 GB) with
Lenticulum.jl @lenticulum2026; the driver, its logs and the trained weights ($3.5$ MB) are in `experiments/mnist`.

#figure(
  placement: top,
  image("fig_mnist_queries.svg", width: 100%),
  caption: [One network, three queries. Each row is a weight vector over the $794$
  coordinates of $z = (x, y)$: clamped coordinates ($ρ = ∞$, blue bars and unshaded pixels)
  and free ones ($ρ = 0$, orange). Left: the query; right: its answer. (a) The ten label
  coordinates of the root for a test image. (b) A draw of the clamped reverse diffusion for
  the label $3$. (c) The top $14$ rows of a test image clamped: the root of the joint solve
  gives the other half of the image and the label at once.],
) <fig:mnist-queries>

The joint state has $784$ image coordinates scaled to $[-1,1]$ and ten continuous label coordinates trained on one-hot codes. For classification we fix the image, solve for the label, and take its largest coordinate. For conditional draws we fix the label and run reverse diffusion on the image. For completion we fix the top half of the image and solve jointly for the missing pixels and the label (@fig:mnist-queries).

The model. One energy network (@def:energy) of $877$k parameters: three $3 × 3$
convolutions ($28 -> 14 -> 7$ pixels, $32 -> 64 -> 64$ channels) with the label and the time
features added as per-channel biases, and a dense head that returns the scalar energy. Added
to it is the exact energy of a diagonal Gaussian fitted to the data,
$E_"ref" (x, t) = sum_i (x_i - α_i μ_i)^2 slash (2(α_i^2 v_i + σ_i^2))$ (with $α_i, σ_i$ the
noise scales of coordinate $i$'s block), so that the network
learns only the residual. Image and label are two noise blocks with their own times, as in
UniDiffuser @bao2023unidiffuser. In half of the training examples the blocks are not noised jointly: one
block is held clean at $t_"min"$ and left out of the loss, which is the condition a query
creates. The label's ten coordinates are weighted by $100$ in the denoising loss. Training
takes $100$ epochs of $5$ s (batch $256$, AdamW, cosine decay). Classification uses the field at
four levels in $[0.05, 0.2]$ with two antithetic noise draws each, the best of four ranges on
the tuning subset of the official test set, images $9001$–$10 thin 000$ ($96.1 %$ against $63.2$, $96.0$ and $95.7 %$).

In earlier experiments, an MLP energy with a shared noise level classified $96.1 %$ of images correctly, but an independent classifier assigned only $7.5$–$25 %$ of generated images to the requested class @lenticulum2026. The image score decomposes as $∇_x log p(x,y)=∇_x log p(x)+∇_x log p(y|x)$. Good classification alone therefore gives little information about the accuracy of the conditional image score. The present design uses separate noise blocks, clean-block training and a Gaussian reference energy. Comparing clean and noised label clamps below tests the effect of the sampling convention with the network held fixed.

#figure(
  placement: top,
  table(
    columns: (1fr, auto, auto),
    inset: (x: 3pt, y: 2.4pt),
    align: (left, right, right),
    stroke: (x, y) => (top: if y == 0 { 0.6pt } else if y == 1 or y == 5 or y == 10 { 0.4pt } else { 0pt },
                       bottom: if y == 14 { 0.6pt } else { 0pt }),
    [image $->$ label, test images $1$–$9000$], [accuracy], [per query],
    [root, one start], [$95.4 %$], [$255$ ms],
    [diffusion classifier, same network], [$94.1 %$], [$8.2$ ms],
    [softmax MLP], [$97.5 %$], [],
    [class probabilities, test images $1$–$1000$], [NLL], [ECE],
    [root, Laplace weights], [$1.417$], [$0.053$],
    [root, code posterior, $τ$], [$0.387$], [$0.179$],
    [root, code posterior, $τ$ and $κ$], [$0.217$], [$0.014$],
    [softmax MLP], [$0.143$], [$0.018$],
    [label $->$ image, $20$ draws per class], [recognised], [judge $p$],
    [label held clean], [$59.0 %$], [$0.57$],
    [held, guidance $1$], [$81.0 %$], [$0.80$],
    [held, guidance $3$], [$52.0 %$], [$0.52$],
    [label noised (replacement)], [$8.5 %$], [$0.10$],
  ),
  caption: [MNIST with one network. The diffusion classifier is Bayes' rule over per-class
  denoising errors @li2023diffclassifier @clark2023zeroshot ($32$ draws $×$ $10$ classes).
  The softmax MLP has two hidden layers of $1024$ units. Probabilities: $τ$ and $κ$ fitted
  on test images $9001$–$10 thin 000$ and scored on $1$–$1000$, where the root readings have
  accuracy $93.5$–$93.7 %$ and the softmax MLP $97.1 %$. NLL denotes mean negative log-likelihood of the true label. ECE denotes expected calibration error, estimated with $15$ equal-width confidence bins. Recognised:
  the fraction of draws a softmax MLP trained on real digits ($97.3 %$ on the test set)
  assigns to the clamped label; chance is $10 %$. Judge $p$: the mean probability it assigns to the clamped label.],
) <tab:mnist>

Image $->$ label. Classification is a ten-dimensional root-finding problem: one solve with
a $10 × 10$ Jacobian block per query, read as the argmax of the root. It classifies
$95.4 %$ of test images $1$–$9000$ correctly (@tab:mnist), above the diffusion classifier of
@li2023diffclassifier @clark2023zeroshot with the same network ($94.1 %$) and below a softmax
MLP ($97.5 %$) on the same images. The solver ends
converged at a stable root in $94.7 %$ of the queries; those are right in $96.3 %$ of cases,
the rest in $80.3 %$, so the solver's own flag is informative.

- Starting from all ten class codes yielded one distinct stable root for $98.9 %$ of $2000$ queries after excluding failed starts. Several ambiguous images had roots between two codes (@fig:mnist-ambiguous). Other starts could reveal further roots.
- We converted the local Laplace approximation into class probabilities using a fitted temperature $τ$ and covariance scale $κ$. On the evaluation subset, the root-based probabilities gave ECE $0.014$ and NLL $0.217$. The softmax MLP gave ECE $0.018$ and NLL $0.143$ (@fig:mnist-reliability). The calibration estimate depends on the bins and the evaluation sample. The fitted covariance scale was $κ=0.53$. Whether noise averaging explains this value remains open.
- Root finding is not the cheaper classifier on a GPU: each iteration of the
  (trust-region) solver needs ten Hessian-vector products through the convolutions per
  noise level ($255$ ms per query in batches of $100$, against $8.2$ ms for the diffusion
  classifier's $320$ batched $ε$ evaluations). Ten starts cost $2.8$ s.

#figure(
  placement: top,
  image("fig_mnist_ambiguous.svg", width: 100%),
  caption: [The six test images whose roots are most evenly split between two codes, among
  the solves that ended converged at a stable root, and the ten label coordinates of each root
  (the true label in black).],
) <fig:mnist-ambiguous>

#figure(
  placement: top,
  image("fig_mnist_reliability.svg", width: 100%),
  caption: [Reliability on test images $1$–$1000$: accuracy against confidence, in bins of
  confidence with at least $10$ queries (the ECE of @tab:mnist uses $15$ equal bins and every
  query); the diagonal is perfect calibration. The root read
  through its Laplace Gaussian, with $τ$ and $κ$ fitted on other images, is about as
  calibrated as a softmax MLP.],
) <fig:mnist-reliability>

Label $->$ image. With the label held clean, the evaluation classifier assigned $59 %$ of draws to the requested class. Guidance of weight $1$ raised this fraction to $81 %$ (@fig:mnist-samples) @ho2022cfg. An earlier checkpoint reached $70 %$ under the same sampling procedure. The displayed samples include broken strokes and blotches, which class agreement alone cannot quantify. Noising and replacing the label at each step reduced agreement to $8.5 %$ on this run (chance $10 %$).

We also used a matrix-free trust-region solver to search for local minima of the
conditional image energy. From one sample per label, none of the ten solves met the
residual tolerance (median runtime $6.9$ s). Nine final iterates passed the curvature
test, with residuals between $2 × 10^(-4)$ and $4 × 10^(-3)$. Four iterates resembled
the requested digit, three contained single strokes, and three had no pixel above
mid-grey. Starting from a uniform mid-grey image gave six nearly empty outputs in ten
runs. These results illustrate the solver's sensitivity to initialization. They leave
the locations of the conditional modes unresolved.

#figure(
  placement: top,
  image("fig_mnist_samples.svg", width: 100%),
  caption: [Label $->$ image. Left: draws of the clamped reverse diffusion, one row per
  clamped label, guidance $1$. Right: final iterates of the root solver, initialized from another draw for each label.
  All ten residuals exceeded the convergence tolerance. The asterisk marks the iterate
  that failed the curvature test.],
) <fig:mnist-samples>

Joint completion and classification. Clamping the top $14$ rows of a test image leaves $392$ pixels and the label
free. The joint solve, started from a draw of the clamped sampler, ends converged at a stable
root for $88$ of $100$ test images (about $3.5$ s per query, draw included). The label of the final
iterate is right for $68$ of the $100$ ($61$ of the $88$ stable roots), against $40$ for the
label of the draw it started from (@fig:mnist-inpaint). The
top half of a digit is often ambiguous (a 7 and a 9, a 4 and a 9 share it), so this is a
classification from half the evidence, obtained without a classifier for half digits. The
image half of the answer is poor: the sampler fills the free pixels with speckle (probably because a
partially clamped block is a condition the training never held clean; we have not tested
this), and the final iterate often erases the lower strokes.

#figure(
  placement: top,
  image("fig_mnist_inpaint.svg", width: 100%),
  caption: [Half an image clamped, the other half and the label free, on test images
  $1$–$8$. Rows: the test image; the query (shaded pixels free); a draw of the clamped
  sampler; the root of the joint solve started there. The label of the root is shown below,
  orange where it is wrong.],
) <fig:mnist-inpaint>

== Experimental limitations

The noise range and the probability calibration parameters were selected on the final $1000$ images of the official MNIST test set. The reported evaluation subsets exclude those tuning images. The generation metric measures agreement with a classifier, and each class contributes only $20$ draws. It gives limited information about visual quality or within-class diversity.

The Gaussian examples compare observed displacements with estimates based on local residual errors. Near a
branch point, $μ$ becomes small and the bound weakens. Even when all roots persist,
their basins can change, so the same initialization can reach a different root.

The MNIST results distinguish support for a query from accuracy on that query.
The network saw clean labels during training and generated recognizable digits under
that condition. It never saw a clean half-image block. On this task, joint inference
improved label accuracy over the initial draw but often erased the missing strokes.

// ============================================================
// 10. Related work
// ============================================================

= Related Work <sec:related>

RED-Diff derives a diffusion-prior update for inverse problems @mardani2024reddiff. Related approaches include regularization by denoising @romano2017red, plug-and-play diffusion priors @graikos2022plugandplay, and diffusion posterior sampling @chung2023dps. Our construction uses the RED-Diff field on a joint state and differentiates a regular solution branch of a fixed query.

SNORE @renaud2024snore @renaud2025convergence gives an explicit stochastic regularizer for denoising-based restoration. At one noise level its potential averages the negative log of a Gaussian-smoothed density over a second Gaussian perturbation. In data coordinates this is the fixed-level expected potential of @thm:conservative up to scale and an additive constant. We combine levels, retain the linear correction for fixed nodes, and study how the roots change with the query. Proximal diffusion models provide another connection between learned priors and proximal operators @fang2025proxdm.

The adjoint is the standard implicit-layer derivative @bai2019deq @kolter2020implicit. Query-dependent free coordinates determine which Jacobian block enters the solve. For energy networks, pooling factors adds potentials as in energy-based learning @lecun2006tutorial.

Parametric lenses provide a vocabulary with regards to Category theory for a forward map and its derivative pullback @cruttwell2022gradient. Bayesian lenses and statistical games give related perspectives on inference @stclere2020optics @stclere2025autobayes. The results here use residual equations on Euclidean spaces.

// ============================================================
// 11. Open problems
// ============================================================

= Open Problems <sec:open>

== Representation and training

+ Which training losses control the local $C^1$ error of a learned residual? Denoising loss averages prediction error over samples and times. The persistence result requires uniform control of the field and its Jacobian near the query window.
+ How does conditioning vary across queries? A small $μ$ weakens the displacement bound even for a well-fitted field. The estimates here apply only within the chosen window.
+ How should inference track a branch near a singular Jacobian? The persistence theorem excludes these points. Statistical ridge estimation offers related tools @genovese2014ridge.

== Query design

+ Can query weights be trained jointly with the diffusion prior across several tasks? The Gaussian example learns one shared weight with the prior fixed.
+ How can a solver exploit sparsity when factors share only some coordinates? If $S_j$ selects the variables of factor $j$, the pooled residual is $sum_j S_j^⊤ r_j (S_j z)$. Its Jacobian is $sum_j S_j^⊤ (∂r_j)(S_j z) S_j$. Efficient solution of the resulting adjoint system is a computational question.
+ How many noise nodes are needed to approximate a root of the expected field? The fixed-node adjoint is exact for a regular root of the discretized problem. Its sampling error depends on both quadrature accuracy and local conditioning.

// ============================================================
// 12. Conclusion
// ============================================================

= Conclusion

A query specifies which coordinates of a joint diffusion model are observed and how
strongly to weight them. Root finding yields candidate answers, and one adjoint solve
differentiates a selected regular branch. For the optimal predictor, stable answers
locally minimize a smoothed prior energy plus the observation penalty. The persistence
bound relates their sensitivity to the conditioning of the free-coordinate Jacobian.
An open question is which training losses control this conditioning across queries.

= Acknowledgments

This work was created with assistance from four AI systems (Astra 6.2, Opus 5.5,
Neon, and Mistral Large 4).

