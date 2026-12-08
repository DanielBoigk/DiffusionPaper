# Noisy inpainting with a prior whose answers are known exactly.
#
# The learned relation is replaced by the exact noise predictor of a Gaussian mixture
# (`GaussianMixtureEps`), so every quantity the paper makes a claim about has an exact
# reference: the posterior is again a Gaussian mixture.
#
#   A   Gaussian prior, all coordinates observed with noise (denoising). The answer is
#       rho^2 y / (kappa + rho^2); learning rho by the adjoint must reach rho*^2 = kappa v0 / sigma_v^2.
#   A'  the same learning loop with a two-cluster prior, compared with the exact posterior mean.
#   B   circle prior, x observed with noise, y missing: stable roots against the exact
#       posterior modes as the inference noise levels grow, and the radial bias of Sec. IV-B.
#   C   branch selection by a small anchor on y.
#
# Run: julia --project=. inpainting.jl        (from this folder)

using VariationalDiffusion, LuxCore, Random, LinearAlgebra, Printf

const sched = VPSDE()
h2(t) = sigma(sched, t)^2 / alpha(sched, t)^2
levels_upto(tmax) = range(0.002, tmax; length = 8)

# the implicit learner of an exact mixture prior, with noise-free nodes at the given levels and
# the density calibration of lambda (the prior term is then a proper negative log-density)
function learner(μ, s, levels; weights = nothing)
    pred = NoisePredictor(GaussianMixtureEps(sched, μ; s, weights), sched)
    nodes = noisefree_nodes(size(μ, 1); levels)
    λ = density_lambda(sched, nodes)
    m = ImplicitDiffusion(pred, nodes; λ)
    ps, st = LuxCore.setup(Xoshiro(0), pred)
    return (; m, ps, st, nodes, λ)
end

answer(L, z0, ρ; z_init = z0) = first(implicit_infer(L.m, z0, ρ, L.ps, L.st; z_init))

# ---------------------------------------------------------------- learning a precision
# mean loss 1/2 |z*(y) - x|^2 over a fixed data set and its gradient with respect to a scalar
# precision shared by all coordinates, from the adjoint (Table "Everything is read off the adjoint")
function loss_and_grad(L, X, Y, ρ)
    d, N = size(X)
    ρv = fill(ρ, d)
    loss, g = 0.0, 0.0
    for i in 1:N
        sol = answer(L, Y[:, i], ρv)
        sol.converged && sol.stable || error("query $i did not converge to a stable answer")
        e = sol.z .- X[:, i]
        loss += dot(e, e) / 2
        g += sum(implicit_pullback(L.m, sol, Y[:, i], ρv, e, L.ps, L.st).ρ)
    end
    return loss / N, g / N
end

# Adam on log rho
function learn_precision(L, X, Y; ρ0 = 0.5, steps = 400, lr = 0.05)
    θ, m1, m2 = log(ρ0), 0.0, 0.0
    trace = Float64[]
    for k in 1:steps
        ρ = exp(θ)
        _, g = loss_and_grad(L, X, Y, ρ)
        gθ = g * ρ
        m1 = 0.9m1 + 0.1gθ; m2 = 0.999m2 + 0.001gθ^2
        θ -= lr * 0.995^k * (m1 / (1 - 0.9^k)) / (sqrt(m2 / (1 - 0.999^k)) + 1e-12)
        push!(trace, exp(θ))
    end
    return exp(θ), trace
end

function main()
    println("="^78)
    println("A. Gaussian prior N(0, v0 I), denoising y = x + sigma_v xi")
    println("="^78)
    d, v0, σv, N = 2, 1.0, 0.5, 400
    LA = learner(zeros(d, 1), sqrt(v0), levels_upto(0.05))
    w = LA.nodes.w; ts = LA.nodes.t
    κ = LA.λ * sum(w[k] * h2(ts[k]) / (v0 + h2(ts[k])) for k in eachindex(ts))
    @printf("induced prior precision kappa = %.6f   (1/v0 = %.6f)\n", κ, 1 / v0)

    # A0: the answer is the closed-form shrinkage
    rng = Xoshiro(1)
    errA0 = 0.0
    for ρ in (0.5, 1.0, 2.0, 5.0), _ in 1:5
        y = randn(rng, d)
        errA0 = max(errA0, norm(answer(LA, y, fill(ρ, d)).z .- ρ^2 .* y ./ (κ + ρ^2)))
    end
    @printf("A0  max |z* - rho^2 y/(kappa+rho^2)| over 20 queries: %.2e\n", errA0)

    # A1: the adjoint gradient against a central finite difference of the full solve
    X = sqrt(v0) .* randn(rng, d, N); Y = X .+ σv .* randn(rng, d, N)
    _, gad = loss_and_grad(LA, X, Y, 1.3)
    fd = (first(loss_and_grad(LA, X, Y, 1.3 + 1e-5)) - first(loss_and_grad(LA, X, Y, 1.3 - 1e-5))) / 2e-5
    @printf("A1  dL/drho at rho = 1.3: adjoint %.10f, finite difference %.10f\n", gad, fd)

    # A2: learn rho; the empirical optimum has the closed form rho^2 = kappa c / (1 - c)
    ρlearn, traceA = learn_precision(LA, X, Y)
    c = sum(X .* Y) / sum(Y .* Y)
    ρemp = sqrt(κ * c / (1 - c))
    ρpop = sqrt(κ * v0) / σv
    @printf("A2  learned rho = %.5f   empirical optimum %.5f   population optimum %.5f   1/sigma_v = %.5f\n",
            ρlearn, ρemp, ρpop, 1 / σv)

    println()
    println("="^78)
    println("A'. Two-cluster prior, denoising; learned rho against the exact posterior mean")
    println("="^78)
    μc, sc = [-1.0 1.0; 0.0 0.0], 0.3
    LB = learner(μc, sc, levels_upto(0.05))
    rng = Xoshiro(2)
    lab = rand(rng, 1:2, N)
    X2 = μc[:, lab] .+ sc .* randn(rng, d, N); Y2 = X2 .+ σv .* randn(rng, d, N)
    function posterior_mean(y)          # exact: mixture prior times Gaussian likelihood
        v = sc^2 + σv^2
        logπ = [-sum(abs2, y .- μc[:, j]) / (2v) for j in 1:2]
        π = exp.(logπ .- maximum(logπ)); π ./= sum(π)
        return sum(π[j] .* (sc^2 .* y .+ σv^2 .* μc[:, j]) ./ v for j in 1:2)
    end
    mmse = sum(sum(abs2, posterior_mean(Y2[:, i]) .- X2[:, i]) / 2 for i in 1:N) / N
    ρB, _ = learn_precision(LB, X2, Y2)
    lossB, _ = loss_and_grad(LB, X2, Y2, ρB)
    loss_nominal, _ = loss_and_grad(LB, X2, Y2, 1 / σv)
    @printf("learned rho = %.5f   (1/sigma_v = %.5f)\n", ρB, 1 / σv)
    @printf("mean loss: learned rho %.5f   rho = 1/sigma_v %.5f   exact posterior mean (MMSE) %.5f\n",
            lossB, loss_nominal, mmse)

    println()
    println("="^78)
    println("B. Circle prior (R = 1, s = 0.05), x observed with sigma_v = 0.05, y missing")
    println("="^78)
    R, s, σx = 1.0, 0.05, 0.05
    φ = range(0, 2π; length = 401)[1:400]
    μring = vcat(R .* cos.(φ)', R .* sin.(φ)')

    # exact posterior modes: mean-shift (EM) iteration on the mixture times the likelihood
    function posterior_modes(xobs; starts = [[xobs, y] for y in (-1.2, -0.6, -0.2, 0.2, 0.6, 1.2)])
        modes = Vector{Float64}[]
        for z in starts
            z = copy(z)
            for _ in 1:20000
                ℓ = [-sum(abs2, z .- μring[:, j]) / (2s^2) for j in axes(μring, 2)]
                r = exp.(ℓ .- maximum(ℓ)); r ./= sum(r)
                m = μring * r
                znew = [(m[1] / s^2 + xobs / σx^2) / (1 / s^2 + 1 / σx^2), m[2]]
                norm(znew .- z) < 1e-13 && (z = znew; break)
                z = znew
            end
            any(q -> norm(q .- z) < 1e-6, modes) || push!(modes, z)
        end
        return sort(modes; by = q -> q[2])
    end

    # Sec. IV-B prediction of the root's radius at x = 0 for noise-free nodes with weights wbar_k:
    # r* = R - sum_k wbar_k / (2R sum_k wbar_k / (s^2 + h_k^2)), wbar_k proportional to w_k h_k^2
    function predicted_radius(nodes)
        wb = [nodes.w[k] * h2(t) for (k, t) in enumerate(nodes.t)]
        return R - sum(wb) / (2R * sum(wb[k] / (s^2 + h2(t)) for (k, t) in enumerate(nodes.t)))
    end

    @printf("%-6s %-7s %-6s %-26s %-26s %-9s\n", "x_obs", "t_max", "#roots", "stable roots y", "exact posterior modes y", "max dist")
    for xobs in (0.0, 0.6, 0.9), tmax in (0.01, 0.05, 0.1, 0.2)
        L = learner(μring, s, levels_upto(tmax))
        z0, ρ = [xobs, 0.0], [1 / σx, 0.0]
        roots, _ = implicit_roots(L.m, z0, ρ, L.ps, L.st; nstarts = 24, spread = 1.0)
        rz = sort([r.z for r in roots]; by = q -> q[2])
        ex = posterior_modes(xobs)
        dist = length(rz) == length(ex) ? maximum(norm(rz[i] .- ex[i]) for i in eachindex(ex)) : NaN
        @printf("%-6.2f %-7.2f %-6d %-26s %-26s %-9.4f\n", xobs, tmax, length(rz),
                join([@sprintf("%+.4f", q[2]) for q in rz], " "), join([@sprintf("%+.4f", q[2]) for q in ex], " "), dist)
    end

    println()
    println("radius of the root at x_obs = 0 against the Sec. IV-B prediction (noise-free nodes)")
    @printf("%-7s %-12s %-12s %-12s\n", "t_max", "root |y|", "predicted", "exact mode")
    exact0 = maximum(q[2] for q in posterior_modes(0.0))
    for tmax in (0.01, 0.02, 0.05, 0.1)
        L = learner(μring, s, levels_upto(tmax))
        y = abs(answer(L, [0.0, 0.5], [1 / σx, 0.0]).z[2])
        @printf("%-7.2f %-12.5f %-12.5f %-12.5f\n", tmax, y, predicted_radius(L.nodes), exact0)
    end

    println()
    println("="^78)
    println("C. Branch selection by an anchor on y (x_obs = 0.6, t_max = 0.05), started on the symmetry axis y = 0")
    println("="^78)
    L = learner(μring, s, levels_upto(0.05))
    for (y0, ρy) in ((0.3, 0.3), (-0.3, 0.3), (0.0, 0.0))
        sol = answer(L, [0.6, y0], [1 / σx, ρy]; z_init = [0.6, 0.0])
        @printf("anchor y0 = %+.1f, rho_y = %.1f  ->  y* = %+.5f   (converged %s, stable %s)\n",
                y0, ρy, sol.z[2], sol.converged, sol.stable)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
