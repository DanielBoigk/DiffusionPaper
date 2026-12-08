# Learned networks against the exact relation (experiment D).
#
# The circle prior of experiment B, but the noise predictor is now *learned* from samples by
# denoising score matching: an epsilon-network (a direct model of the score, not a gradient)
# and an energy network (eps = sigma grad E, a gradient by construction). For each training
# budget we measure, on the inpainting queries of experiment B (x observed, y missing):
#
#   - the number of stable answers found from many starts (the exact relation has two);
#   - how far each answer moved from the exact relation's answer;
#   - the local C^1 distance delta of the residuals around each exact answer, the constant mu
#     of the persistence lemma there, and the lemma's bound 2 delta / mu;
#   - the asymmetry ||J - J^T|| / ||J|| of the learned field's Jacobian.
#
# Run: julia --project=. learned.jl     (from this folder; about 15 minutes on a laptop CPU)

include("inpainting.jl")          # sched, h2, levels_upto, learner (the exact relation)
using Lux, Optimisers, DifferentiationInterface, Zygote, ForwardDiff, Statistics

const Rc, sc, σxc = 1.0, 0.05, 0.05
const μcirc = let φ = range(0, 2π; length = 401)[1:400]
    vcat(Rc .* cos.(φ)', Rc .* sin.(φ)')
end
const TMAX = 0.05
const LEVELS = levels_upto(TMAX)

# time features: the network sees log sigma_t, which spreads the small levels inference uses
const FQ = [0.5, 1.0, 2.0]
function embed(t)
    c = log.(sqrt.(-expm1.(-(0.1 .* t .+ 9.95 .* t .^ 2))))    # log sigma_t of VPSDE(), AD-friendly
    return vcat(c ./ 2, sin.(c .* FQ), cos.(c .* FQ))
end
input(z, t) = vcat(z, embed(t) .* ones(eltype(z), 1, size(z, 2)))
const NIN = 2 + 1 + 2length(FQ)

# exact samples of the mixture prior, and training levels covering the inference levels
prior_samples(rng, B) = μcirc[:, rand(rng, 1:size(μcirc, 2), B)] .+ sc .* randn(rng, 2, B)
train_times(rng, B) = 0.001 .+ (TMAX + 0.01 - 0.001) .* rand(rng, 1, B)

f64(x::AbstractArray) = Float64.(x); f64(x::NamedTuple) = map(f64, x); f64(x) = x

const WIDTH = 128
epsnet() = Chain(Dense(NIN => WIDTH, swish), Dense(WIDTH => WIDTH, swish), Dense(WIDTH => 2))
enet() = Chain(Dense(NIN => WIDTH, swish), Dense(WIDTH => WIDTH, swish), Dense(WIDTH => 1))
const AD2 = DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote())

lr(k, steps) = 2e-3 * (0.05 + 0.95 * (1 + cos(π * k / steps)) / 2)        # cosine decay

# train with snapshots at the given budgets; one run per network kind
function train(kind, budgets; seed = 0, B = 512)
    rng = Xoshiro(seed)
    net = kind === :eps ? epsnet() : enet()
    ps, st = Lux.setup(rng, net)
    ps = f64(ps)
    pred = kind === :eps ? NoisePredictor(net, sched; input, ad = AutoZygote()) :
                           NoisePredictor(EnergyNetwork(net), sched; input, ad = AD2)
    steps = maximum(budgets)
    opt = Optimisers.setup(Optimisers.Adam(lr(0, steps)), ps)
    snaps = Dict{Int,Any}()
    for k in 1:steps
        x0, t, ε = prior_samples(rng, B), train_times(rng, B), randn(rng, 2, B)
        if kind === :eps
            xt = alpha.(Ref(sched), t) .* x0 .+ sigma.(Ref(sched), t) .* ε
            g = only(Zygote.gradient(p -> sum(abs2, first(net(input(xt, t), p, st)) .- ε) / B, ps))
        else
            _, g, st = denoising_gradient(pred, x0, t, ε, ps, st)
        end
        Optimisers.adjust!(opt, lr(k, steps))
        opt, ps = Optimisers.update(opt, ps, g)
        k in budgets && (snaps[k] = deepcopy(ps))
    end
    return pred, st, snaps
end

# held-out denoising loss per coordinate at the inference levels
function test_loss(pred, ps, st; n = 4000)
    rng = Xoshiro(99)
    x0, ε = prior_samples(rng, n), randn(rng, 2, n)
    tot = 0.0
    for t in LEVELS                     # one level at a time (the exact mixture takes a scalar t)
        xt = alpha(sched, t) .* x0 .+ sigma(sched, t) .* ε
        ε̂ = pred.model isa GaussianMixtureEps ?           # the exact mixture takes one point at a time
            reduce(hcat, [first(epsilon(pred, xt[:, j], t, ps, st)) for j in 1:n]) : first(epsilon(pred, xt, t, ps, st))
        tot += sum(abs2, ε̂ .- ε) / (2n)
    end
    return tot / length(LEVELS)
end

# the free-coordinate residual and its Jacobian (both coordinates are free: rho = (20, 0))
resid(m, z, z0, ρ, ps, st) = first(implicit_residual(m, z, z0, ρ, ps, st))
jac(m, z, ρ, ps, st) = prior_jacobian(m, z, ps, st) + Diagonal(ρ .^ 2)

# persistence quantities around one exact answer y0: mu (from the exact Jacobian), the local
# C^1 distance delta on a disc of radius `rad`, and the first-order displacement |J0^-1 (r~ - r)(y0)|
function persistence(E, Lm, y0, z0, ρ; rad = 0.05, npts = 60)
    J0 = jac(E.m, y0, ρ, E.ps, E.st)
    μ = min(minimum(svdvals(J0)), abs(eigmin(Symmetric((J0 + J0') / 2))))
    rng = Xoshiro(7)
    disc() = (φ = 2π * rand(rng); rad * sqrt(rand(rng)) .* [cos(φ), sin(φ)])
    pts = vcat([y0], [y0 .+ disc() for _ in 1:npts])
    δr = maximum(z -> norm(resid(Lm.m, z, z0, ρ, Lm.ps, Lm.st) .- resid(E.m, z, z0, ρ, E.ps, E.st)), pts)
    δJ = maximum(z -> opnorm(jac(Lm.m, z, ρ, Lm.ps, Lm.st) .- jac(E.m, z, ρ, E.ps, E.st)), pts)
    first_order = norm(J0 \ (resid(Lm.m, y0, z0, ρ, Lm.ps, Lm.st) .- resid(E.m, y0, z0, ρ, E.ps, E.st)))
    return (; μ, δ = δr + δJ, δr, δJ, first_order)
end

asym(J) = opnorm(J - J') / opnorm(J)

function main_learned(; budgets = (250, 1000, 4000, 12000), xs = (0.0, 0.3, 0.6, 0.9))
    E = learner(μcirc, sc, LEVELS)                          # the exact relation (the target)
    λ = E.λ
    exact = Dict(x => sort([r.z for r in first(implicit_roots(E.m, [x, 0.0], [1 / σxc, 0.0], E.ps, E.st;
                                                              nstarts = 24, spread = 1.0))]; by = q -> q[2]) for x in xs)
    println("="^100)
    println("D. Learned networks on the circle (t_max = $TMAX, eight noise-free levels, density lambda = $(round(λ; digits = 4)))")
    println("="^100)
    loss_exact = test_loss(E.m.predictor, E.ps, E.st)
    @printf("held-out denoising loss per coordinate of the exact predictor (the Bayes optimum): %.4f\n", loss_exact)
    println("'excess' is a network's held-out loss above it; δ = δ_value + δ_jac is measured on discs of radius 0.05")
    println("around the exact answers; μ is the persistence constant there; '1st order' is |J0^-1 (r~ - r)(y0)|")
    rows = []
    for kind in (:eps, :energy)
        t = @elapsed (pred, st, snaps) = train(kind, budgets)
        @printf("\n%s network, %d parameters, trained in %.0f s\n", kind, Lux.parameterlength(kind === :eps ? epsnet() : enet()), t)
        @printf("%-7s %-9s %-5s %-7s %-10s %-10s %-10s %-9s %-9s %-9s %-7s %-8s\n", "steps", "excess", "x", "#roots",
                "max moved", "1st order", "2δ/μ", "δ_value", "δ_jac", "μ", "δ≤μ/4", "asym")
        for b in budgets
            m = ImplicitDiffusion(pred, noisefree_nodes(2; levels = LEVELS); λ)
            Lm = (; m, ps = snaps[b], st)
            loss = test_loss(pred, snaps[b], st)
            for x in xs
                z0, ρ = [x, 0.0], [1 / σxc, 0.0]
                roots, _ = implicit_roots(m, z0, ρ, Lm.ps, Lm.st; nstarts = 24, spread = 1.0)
                rz = sort([r.z for r in roots]; by = q -> q[2])
                ex = exact[x]
                # match every exact answer to the nearest learned one
                moved = isempty(rz) ? NaN : maximum(minimum(norm(q .- y0) for q in rz) for y0 in ex)
                P = [persistence(E, Lm, y0, z0, ρ) for y0 in ex]
                μ, δ = minimum(p.μ for p in P), maximum(p.δ for p in P)
                δr, δJ = maximum(p.δr for p in P), maximum(p.δJ for p in P)
                fo = maximum(p.first_order for p in P)
                a = maximum(asym(prior_jacobian(m, q, Lm.ps, Lm.st)) for q in ex)
                @printf("%-7d %-9.4f %-5.1f %-7d %-10.2e %-10.2e %-10.2e %-9.3g %-9.3g %-9.3g %-7s %-8.1e\n",
                        b, loss - loss_exact, x, length(rz), moved, fo, 2δ / μ, δr, δJ, μ, δ <= μ / 4, a)
                push!(rows, (; kind, b, loss, excess = loss - loss_exact, x, nroots = length(rz), moved, fo, bound = 2δ / μ, δ, δr, δJ, μ, a,
                              ys = [q[2] for q in rz]))
            end
        end
    end
    return rows
end

abspath(PROGRAM_FILE) == (@__FILE__) && main_learned()
