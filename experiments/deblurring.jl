# Deblurring with a prior whose answers are known exactly (experiment E).
#
# Signals x ∈ R^16 are drawn from a mixture of "bars" (a unit pulse of length 2-5 at any
# position, plus Gaussian width s). The measurement is a Gaussian blur plus noise,
# y = A x + v. No coordinate of x is observed: the query leaves every coordinate free
# (rho = 0), and the evidence enters as a second factor, the relation
#
#     g_meas(z) = A^T (A z - y) / sigma_v^2      (the field of the likelihood),
#
# pooled with the diffusion prior by adding fields (ProductRelation, Sec. "Composing Diffusion
# Factors"). The posterior is again a Gaussian mixture, so its modes, its MAP and its mean are
# exact references.
#
# Run: julia --project=. deblurring.jl     (from this folder; about 20 minutes on a laptop CPU)
#      julia --project=. deblurring.jl --learned-only   (reuses the cached network, if present)

include("inpainting.jl")          # sched, h2, levels_upto, learner (the exact prior relation)
import VariationalDiffusion: prior_field, prior_jacobian, implicit_energy, _has_energy, _dim, _params_cotangent
using Statistics

# ---------------------------------------------------------------- the measurement factor
struct Measurement{M,V,T} <: AbstractImplicitRelation
    A::M
    y::V
    σ::T
end
prior_field(m::Measurement, z, ps, st) = (m.A' * (m.A * z .- m.y) ./ m.σ^2, st)
prior_jacobian(m::Measurement, z, ps, st; coords = Colon()) = (m.A' * m.A ./ m.σ^2)[coords, coords]
implicit_energy(m::Measurement, z, ps, st) = (sum(abs2, m.A * z .- m.y) / (2m.σ^2), st)
_has_energy(::Measurement) = true
_dim(m::Measurement) = size(m.A, 2)
_params_cotangent(m::Measurement, z, λ, ps, st) = NamedTuple()

# ---------------------------------------------------------------- the problem
const D = 16
const S_BAR = 0.1
const BLUR = 2.0
const σV = 0.1
const BARS = reduce(hcat, [Float64.((1:D) .∈ Ref(i:(i + L - 1))) for L in 2:5 for i in 1:(D - L + 1)])
const K = size(BARS, 2)

# Gaussian blur, rows normalised (the kernel is cut at the boundary)
const A = let M = [exp(-(i - j)^2 / (2BLUR^2)) for i in 1:D, j in 1:D]
    M ./ sum(M; dims = 2)
end

function sample(rng, N)
    k = rand(rng, 1:K, N)
    X = BARS[:, k] .+ S_BAR .* randn(rng, D, N)
    Y = A * X .+ σV .* randn(rng, D, N)
    return X, Y, k
end

# ---------------------------------------------------------------- exact references
const P = Symmetric(I / S_BAR^2 + A' * A / σV^2)            # each component's posterior precision
const Pf = cholesky(P)
const Cy = Symmetric(σV^2 * I + S_BAR^2 * A * A')            # each component's evidence covariance
const Cyf = cholesky(Cy)

comp_means(y) = Pf \ (BARS ./ S_BAR^2 .+ A' * y ./ σV^2)    # D × K
function comp_logweights(y)
    R = y .- A * BARS
    lw = vec(-sum(R .* (Cyf \ R); dims = 1) ./ 2)
    return lw .- maximum(lw)
end
posterior_mean(y) = (w = exp.(comp_logweights(y)); comp_means(y) * (w ./ sum(w)))

function logpost(x, y)                                        # unnormalised log posterior density
    ℓ = [-sum(abs2, x .- BARS[:, k]) / (2S_BAR^2) for k in 1:K]
    mx = maximum(ℓ)
    return mx + log(sum(exp.(ℓ .- mx))) - sum(abs2, A * x .- y) / (2σV^2)
end

# a local mode by the EM (mean-shift) iteration x <- P^{-1}(m(x)/s^2 + A^T y / sigma_v^2)
function em_mode(x, y)
    b = A' * y ./ σV^2
    for _ in 1:5000
        ℓ = [-sum(abs2, x .- BARS[:, k]) / (2S_BAR^2) for k in 1:K]
        r = exp.(ℓ .- maximum(ℓ)); r ./= sum(r)
        xn = Pf \ (BARS * r ./ S_BAR^2 .+ b)
        norm(xn .- x) < 1e-12 && return xn
        x = xn
    end
    return x
end
# the MAP: the best mode among those reached from the component means
function map_estimate(y)
    M, lw = comp_means(y), comp_logweights(y)
    cand = [em_mode(M[:, k], y) for k in sortperm(lw; rev = true)[1:8]]
    return cand[argmax([logpost(c, y) for c in cand])]
end

# the best linear estimator (Wiener / LMMSE) for the prior's mean and covariance
const μ̄ = vec(mean(BARS; dims = 2))
const Σx = Symmetric(S_BAR^2 * I + cov(BARS; dims = 2, corrected = false))
const Wien = Σx * A' / Symmetric(A * Σx * A' + σV^2 * I)
wiener(y) = μ̄ .+ Wien * (y .- A * μ̄)

nearest_bar(x) = argmin([sum(abs2, x .- BARS[:, k]) for k in 1:K])
sqerr(x, x0) = sum(abs2, x .- x0) / 2

# ---------------------------------------------------------------- the relation
function posterior_relation(Lp, y)
    meas = Measurement(A, y, σV)
    return (m = ProductRelation(Lp.m, meas), ps = (Lp.ps, NamedTuple()), st = (Lp.st, NamedTuple()))
end
# point inference from the Wiener estimate, and the lowest-energy of several stable answers
function relation_answers(Lp, y; nstarts = 12, spread = 0.5)
    R = posterior_relation(Lp, y)
    z0, ρ = zeros(D), zeros(D)
    xw = wiener(y)
    one, _ = implicit_infer(R.m, z0, ρ, R.ps, R.st; z_init = xw)
    roots, _ = implicit_roots(R.m, z0, ρ, R.ps, R.st; starts = vcat([xw], [xw .+ spread .* randn(Xoshiro(k), D) for k in 1:nstarts]))
    best = isempty(roots) ? one : first(roots)                 # ordered by the query's energy
    return one, best, length(roots)
end

function main_deblur(; N = 200, tmaxs = (0.01, 0.03, 0.05, 0.1))
    println("="^100)
    @printf("E. Deblurring: d = %d, %d bar templates (s = %.2f), Gaussian blur width %.1f px, sigma_v = %.2f\n", D, K, S_BAR, BLUR, σV)
    @printf("   condition number of A: %.3g\n", cond(A))
    println("="^100)
    X, Y, kt = sample(Xoshiro(3), N)
    res = Dict{String,Any}()
    function report(name, Xh; extra = "")
        e = mean(sqerr(Xh[:, i], X[:, i]) for i in 1:N)
        acc = mean(nearest_bar(Xh[:, i]) == kt[i] for i in 1:N)
        @printf("%-44s  mean sq. error %.4f   bar recovered %5.1f %%  %s\n", name, e, 100acc, extra)
        res[name] = (; e, acc)
    end
    Xw = reduce(hcat, [wiener(Y[:, i]) for i in 1:N])
    Xm = reduce(hcat, [posterior_mean(Y[:, i]) for i in 1:N])
    Xmap = reduce(hcat, [map_estimate(Y[:, i]) for i in 1:N])
    report("Wiener (best linear)", Xw)
    report("exact posterior mean (MMSE)", Xm)
    report("exact MAP", Xmap)
    Xmode_w = reduce(hcat, [em_mode(Xw[:, i], Y[:, i]) for i in 1:N])
    report("exact local mode from the Wiener start", Xmode_w)
    println()
    for tmax in tmaxs
        Lp = learner(BARS, S_BAR, levels_upto(tmax))
        out = [relation_answers(Lp, Y[:, i]) for i in 1:N]
        X1 = reduce(hcat, [o[1].z for o in out]); Xb = reduce(hcat, [o[2].z for o in out])
        conv = mean(o[1].converged && o[1].stable for o in out)
        dmode = median(norm(X1[:, i] .- Xmode_w[:, i]) for i in 1:N)
        dmap = median(norm(Xb[:, i] .- Xmap[:, i]) for i in 1:N)
        samemap = mean(nearest_bar(Xb[:, i]) == nearest_bar(Xmap[:, i]) for i in 1:N)
        report(@sprintf("relation t_max=%.2f, one answer from Wiener", tmax), X1;
               extra = @sprintf("stable %3.0f %%, median dist. to exact local mode %.4f", 100conv, dmode))
        report(@sprintf("relation t_max=%.2f, lowest-energy answer", tmax), Xb;
               extra = @sprintf("same bar as MAP %3.0f %%, median dist. to MAP %.4f, answers/query %.1f", 100samemap, dmap, mean(o[3] for o in out)))
    end
    return res
end


# ---------------------------------------------------------------- a learned prior
using Lux, Optimisers, DifferentiationInterface, Zygote

const FQd = [0.5, 1.0, 2.0]
function embed_d(t)
    c = log.(sqrt.(-expm1.(-(0.1 .* t .+ 9.95 .* t .^ 2))))    # log sigma_t of VPSDE(), AD-friendly
    return vcat(c ./ 2, sin.(c .* FQd), cos.(c .* FQd))
end
input_d(z, t) = vcat(z, embed_d(t) .* ones(eltype(z), 1, size(z, 2)))
const WD = 256
bar_epsnet() = Chain(Dense(D + 7 => WD, swish), Dense(WD => WD, swish), Dense(WD => WD, swish), Dense(WD => D))
f64d(x::AbstractArray) = Float64.(x); f64d(x::NamedTuple) = map(f64d, x); f64d(x) = x

function train_bars(tmax; steps = 20000, B = 512, seed = 0)
    rng = Xoshiro(seed)
    net = bar_epsnet()
    ps, st = Lux.setup(rng, net)
    ps = f64d(ps)
    opt = Optimisers.setup(Optimisers.Adam(2e-3), ps)
    for k in 1:steps
        x0 = BARS[:, rand(rng, 1:K, B)] .+ S_BAR .* randn(rng, D, B)
        t = 0.001 .+ (tmax + 0.01 - 0.001) .* rand(rng, 1, B)
        ε = randn(rng, D, B)
        xt = alpha.(Ref(sched), t) .* x0 .+ sigma.(Ref(sched), t) .* ε
        g = only(Zygote.gradient(p -> sum(abs2, first(net(input_d(xt, t), p, st)) .- ε) / B, ps))
        Optimisers.adjust!(opt, 2e-3 * (0.05 + 0.95 * (1 + cos(π * k / steps)) / 2))
        opt, ps = Optimisers.update(opt, ps, g)
    end
    return NoisePredictor(net, sched; input = input_d, ad = AutoZygote()), ps, st
end

# the trained network is cached next to the script, so the analysis can be rerun without training
using Serialization
function trained_bars(tmax, steps)
    f = joinpath(@__DIR__, @sprintf("bars_epsnet_t%.2f_%d.jls", tmax, steps))
    isfile(f) && return (deserialize(f)..., 0.0)
    t = @elapsed (pred, ps, st) = train_bars(tmax; steps)
    serialize(f, (pred, ps, st))
    return pred, ps, st, t
end

function main_learned_deblur(; N = 200, tmax = 0.03, steps = 20000, nball = 30)
    println()
    println("="^100)
    @printf("E'. Deblurring with a learned prior (epsilon-network), t_max = %.2f\n", tmax)
    println("="^100)
    X, Y, kt = sample(Xoshiro(3), N)                           # the same test set
    pred, ps, st, t = trained_bars(tmax, steps)
    @printf("epsilon-network: %d parameters, %d steps, trained in %.0f s (0 = loaded from cache)\n",
            Lux.parameterlength(bar_epsnet()), steps, t)
    levels = levels_upto(tmax)
    Le = learner(BARS, S_BAR, levels)                          # the exact prior, the target
    Ll = (; m = ImplicitDiffusion(pred, noisefree_nodes(D; levels); λ = Le.λ), ps, st)
    z0, ρ = zeros(D), zeros(D)
    rng = Xoshiro(11)
    ball(r) = (u = randn(rng, D); r * rand(rng)^(1 / D) .* u ./ norm(u))
    rows = []
    for i in 1:N
        y = Y[:, i]; xw = wiener(y)
        Re, Rl = posterior_relation(Le, y), posterior_relation(Ll, y)
        se, _ = implicit_infer(Re.m, z0, ρ, Re.ps, Re.st; z_init = xw)
        sl, _ = implicit_infer(Rl.m, z0, ρ, Rl.ps, Rl.st; z_init = xw)          # the same start as the exact solve
        sp, _ = implicit_infer(Rl.m, z0, ρ, Rl.ps, Rl.st; z_init = se.z)        # started at the exact answer
        # persistence quantities around the exact answer
        J0 = prior_jacobian(Re.m, se.z, Re.ps, Re.st)
        μ = min(minimum(svdvals(J0)), abs(eigmin(Symmetric((J0 + J0') / 2))))
        Δr(z) = first(prior_field(Rl.m, z, Rl.ps, Rl.st)) .- first(prior_field(Re.m, z, Re.ps, Re.st))
        ΔJ(z) = prior_jacobian(Rl.m, z, Rl.ps, Rl.st) .- prior_jacobian(Re.m, z, Re.ps, Re.st)
        δ0 = norm(Δr(se.z)) + opnorm(ΔJ(se.z))
        # sup over a ball whose radius is the pointwise bound, the region the lemma's root must lie in
        rad = 2δ0 / μ
        pts = vcat([se.z], [se.z .+ ball(rad) for _ in 1:nball])
        δ = maximum(norm(Δr(z)) for z in pts) + maximum(opnorm(ΔJ(z)) for z in pts)
        Jl = prior_jacobian(Rl.m, sp.z, Rl.ps, Rl.st)
        push!(rows, (; ok = sl.converged && sl.stable, okp = sp.converged && sp.stable,
                      moved = norm(sl.z .- se.z), movedp = norm(sp.z .- se.z), fo = norm(J0 \ Δr(se.z)),
                      bound = 2δ / μ, δ, μ, err = sqerr(sl.z, X[:, i]), erre = sqerr(se.z, X[:, i]),
                      bar = nearest_bar(sl.z) == kt[i], bare = nearest_bar(se.z) == kt[i],
                      samebar = nearest_bar(sl.z) == nearest_bar(se.z), asym = opnorm(Jl - Jl') / opnorm(Jl)))
    end
    q(f, rs = rows) = quantile([f(r) for r in rs], [0.1, 0.5, 0.9])
    pr(name, f, rs = rows) = (v = q(f, rs); @printf("  %-40s 10%% %.3g   median %.3g   90%% %.3g\n", name, v...))
    println("(1) started at the exact answer: does the learned relation have an answer nearby, as the lemma says?")
    @printf("  converged to a stable answer: %.0f %%    δ ≤ μ/4: %.0f %%    moved ≤ 2δ/μ: %.0f %%\n",
            100mean(r.okp for r in rows), 100mean(r.δ <= r.μ / 4 for r in rows), 100mean(r.movedp <= r.bound for r in rows))
    pr("moved (learned vs exact answer)", r -> r.movedp)
    pr("first-order |J0^-1 Δr(y0)|", r -> r.fo)
    pr("moved / first-order", r -> r.movedp / r.fo)
    pr("bound 2δ/μ (δ: sup over the ball)", r -> r.bound)
    pr("bound / moved", r -> r.bound / r.movedp)
    pr("δ", r -> r.δ)
    pr("μ", r -> r.μ)
    pr("Jacobian asymmetry |J-J'|/|J|", r -> r.asym)
    println("(2) started at the Wiener estimate, like the exact solve: which answer does the solver reach?")
    good = filter(r -> r.ok, rows)
    @printf("  stable: %.0f %%    same bar as the exact answer: %.0f %%    within 2δ/μ of it: %.0f %%\n",
            100mean(r.ok for r in rows), 100mean(r.samebar for r in rows), 100mean(r.moved <= r.bound for r in rows))
    @printf("  over the %d stable answers: mean sq. error learned %.4f, exact prior %.4f; bar recovered learned %.1f %%, exact prior %.1f %%\n",
            length(good), mean(r.err for r in good), mean(r.erre for r in good), 100mean(r.bar for r in good), 100mean(r.bare for r in good))
    return rows
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    "--learned-only" in ARGS || main_deblur()
    main_learned_deblur()
end
