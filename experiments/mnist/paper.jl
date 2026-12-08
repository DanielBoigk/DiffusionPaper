# MNIST in both directions, rerun for the paper (§ "MNIST in both directions").
#
# One energy network of the joint state z = (x, y), image x ∈ [-1, 1]^784 and one-hot label
# y ∈ ℝ^10, queried by the precision vector alone. The model is the final one of the notes
# (`MNIST in Both Directions.md` §9): a convolutional energy with an exact Gaussian reference
# energy, noise blocks for image and label, clean blocks in training. It is trained by the
# example's own `train.jl`:
#
#     cd $LENTICULUM/lib/VariationalDiffusion.jl/examples/mnist
#     MODEL=paper_convref KIND=conv BLOCKS=1 REF=1 LABEL_WEIGHT=100 CLEAN=0.5 HELD_LOSS=0 \
#         julia --project=<this folder> train.jl 100
#
# (the trained weights are in model/, with the Gaussian reference they were trained with; run.sh
# copies both to ~/.cache/lenticulum/mnist, where the example code reads them) and then
# queried here, one stage at a time (each writes results/<stage>.jld2; the log is stdout):
#
#     julia --project=. paper.jl tune|classify|baselines|calibrate|samples|modes|inpaint
#
# `run.sh` runs the whole chain. LENTICULUM (env) is the Lenticulum.jl checkout; the default is
# the layout of this folder's Project.toml. Needs a CUDA GPU (an RTX 3080 with 10 GB was used).

const LENTICULUM = get(ENV, "LENTICULUM", normpath(joinpath(@__DIR__, "..", "..", "..", "..", "Lenticulum.jl")))
const EXAMPLE = joinpath(LENTICULUM, "lib", "VariationalDiffusion.jl", "examples", "mnist")
const RESULTS = joinpath(@__DIR__, "results")
mkpath(RESULTS)

# the model of the notes' §9; common.jl reads these when it is included
for (k, v) in ("MODEL" => "paper_convref", "KIND" => "conv", "BLOCKS" => "1", "REF" => "1", "HELD" => "1")
    ENV[k] = get(ENV, k, v)
end
const STAGE = get(ARGS, 1, "")
empty!(ARGS); push!(ARGS, "none")           # classify.jl: define, do not run a stage
include(joinpath(EXAMPLE, "classify.jl"))   # common.jl, classify, classify_single, ece, model, LEVELSETS

const SMOKE = get(ENV, "SMOKE", "0") == "1"   # every stage on a few queries, to check it runs
small(n, s) = SMOKE ? s : n
const MID = range(0.05, 0.2; length = 4)    # the classification levels of the notes
const GEN = range(0.002, 0.05; length = 4)  # the generation levels of the notes
levels_from_env() = haskey(ENV, "LEVELS") ? eval(Meta.parse(ENV["LEVELS"])) : MID
say(fmt, args...) = (print(Printf.format(Printf.Format(fmt), args...)); flush(stdout))
save_result(name; kw...) = JLD2.save(joinpath(RESULTS, (SMOKE ? "smoke_" : "") * name * ".jld2"), Dict(string(k) => v for (k, v) in kw))

# --- image → label ---------------------------------------------------------------------------

# the field's levels, one start per query, on the tuning images 9001–10000
function stage_tune(; n = small(1000, 20))
    Z, y = joint(:test)
    X, lab = Z[IMAGE, 9001:(9000 + n)], y[9001:(9000 + n)]
    acc = Float64[]
    for (name, lv) in LEVELSETS
        m, ps, st = model(lv)
        t = @elapsed r = classify_single(m, ps, st, X)
        push!(acc, mean(argmaxclass(r.Y) .== lab))
        say("%-18s one start: accuracy %.4f, converged and stable %.3f, %.1f ms per query\n", name, acc[end], mean(r.ok), 1000t / n)
    end
    save_result("tune"; names = first.(LEVELSETS), accuracy = acc)
end

# one start per query on test images 1–9000: the root's label coordinates
function stage_classify(; n = small(9000, 50))
    Z, y = joint(:test)
    m, ps, st = model(levels_from_env())
    classify_single(m, ps, st, Z[IMAGE, 1:200])                          # compile
    t = @elapsed r = classify_single(m, ps, st, Z[IMAGE, 1:n])
    acc = mean(argmaxclass(r.Y) .== y[1:n])
    say("image → label, one start, test images 1–%d: accuracy %.4f, converged and stable %.4f (accuracy %.4f on those, %.4f on the rest), %.1f ms per query (chunks of %d)\n",
        n, acc, mean(r.ok), mean(argmaxclass(r.Y[:, r.ok]) .== y[1:n][r.ok]), mean(argmaxclass(r.Y[:, .!r.ok]) .== y[1:n][.!r.ok]),
        1000t / n, CHUNK)
    save_result("classify"; Y = r.Y, ok = r.ok, labels = y[1:n], ms_per_query = 1000t / n)
end

# a softmax MLP of the network's width (its probabilities kept for the reliability diagram), and the
# diffusion classifier of Li et al. (2023) with the same energy network
function stage_baselines(; n = small(9000, 200), epochs = small(10, 1), rng = Xoshiro(0))
    Ztr, ytr = joint(:train); Zte, yte = joint(:test)
    net = Chain(Dense(NX => WIDTH, swish), Dense(WIDTH => WIDTH, swish), Dense(WIDTH => NY))
    ps, st = Lux.setup(rng, net); ps = GDEV(ps)
    opt = Optimisers.setup(Optimisers.Adam(1e-3), ps)
    Xtr = Float32.(Ztr[IMAGE, :])
    for _ in 1:epochs, idx in Iterators.partition(randperm(rng, size(Xtr, 2)), 128)
        x, yy = GDEV(Xtr[:, idx]), GDEV(Float32.(codes()[:, ytr[idx] .+ 1] ./ C))
        g = only(Zygote.gradient(p -> (l = first(net(x, p, st)); -sum(yy .* (l .- log.(sum(exp.(l); dims = 1)))) / size(x, 2)), ps))
        opt, ps = Optimisers.update!(opt, ps, g)
    end
    l = Float64.(CDEV(first(net(GDEV(Float32.(Zte[IMAGE, 1:n])), ps, st))))
    P = exp.(l .- maximum(l; dims = 1)); P ./= sum(P; dims = 1)
    acc = mean(vec(map(argmax, eachcol(P))) .- 1 .== yte[1:n])
    say("softmax MLP (%d epochs): accuracy %.4f, ECE %.4f on test images 1–%d\n", epochs, acc, ece(P, yte[1:n]), n)
    # the diffusion classifier: per class the mean denoising error over K shared (t, ε) draws, with
    # the image block and the label block at the same time
    K = 32; r2 = Xoshiro(3)
    pe, ste = load_model(); pe = GDEV(pe)
    pred = predictor(network())
    ts = SCHED.tmin .+ (1 - SCHED.tmin) .* rand(r2, K)
    E = randn(r2, N, K)
    err = zeros(NY, n)
    t = @elapsed for c in Iterators.partition(1:n, 100), k in 1:NY
        Zc = vcat(Zte[IMAGE, c], repeat(codes()[:, k], 1, length(c)))
        for j in 1:K
            Xt = alpha(SCHED, ts[j]) .* Zc .+ sigma(SCHED, ts[j]) .* E[:, j]
            ε̂, _ = epsilon(pred, Xt, fill(ts[j], NBLOCKS, length(c)), pe, ste)
            err[k, c] .+= vec(sum(abs2, ε̂ .- E[:, j]; dims = 1)) ./ K
        end
    end
    dacc = mean(vec(map(argmin, eachcol(err))) .- 1 .== yte[1:n])
    say("diffusion classifier (K = %d draws × 10 classes, same network): accuracy %.4f, %.1f ms per query\n", K, dacc, 1000t / n)
    save_result("baselines"; softmax_P = P, softmax_accuracy = acc, diffusion_accuracy = dacc, diffusion_ms = 1000t / n,
                labels = yte[1:n])
end

# class probabilities from the roots: ten starts per query, the root's Laplace Gaussian read as
# evidence about the code (`categorical_answer`), τ and κ fitted on the tuning images
function stage_calibrate(; ntune = small(1000, 20), ntest = small(parse(Int, get(ENV, "NCAL", "1000")), 20))
    Z, y = joint(:test)
    m, ps, st = model(levels_from_env())
    function mixtures(X; chunk = max(CHUNK ÷ 10, 1))
        out = Any[]
        for c in Iterators.partition(axes(X, 2), chunk)
            # a chunk with a query that has no stable root is solved query by query; such a query
            # is recorded as `nothing` and read as uniform
            try
                ans, _ = implicit_classify(m, vcat(X[:, c], zeros(NY, length(c))), RHO, ps, st; label = LABEL, classes = codes(), maxiters = 50)
                append!(out, [a.mixture for a in ans])
            catch e
                e isa ArgumentError || rethrow()
                for b in c
                    try
                        ans, _ = implicit_classify(m, vcat(X[:, b:b], zeros(NY, 1)), RHO, ps, st; label = LABEL, classes = codes(), maxiters = 50)
                        push!(out, only(ans).mixture)
                    catch e2
                        e2 isa ArgumentError || rethrow()
                        push!(out, nothing)
                    end
                end
            end
        end
        return out
    end
    t = @elapsed tune_mix = mixtures(Z[IMAGE, 9001:(9000 + ntune)])
    test_mix = mixtures(Z[IMAGE, 1:ntest])
    say("no stable root: %d of the tuning queries, %d of the test queries\n", count(isnothing, tune_mix), count(isnothing, test_mix))
    keep = .!isnothing.(tune_mix)
    tune_y = y[9001:(9000 + ntune)][keep]; tune_mix = tune_mix[keep]
    nroots = [length(x.components) for x in vcat(tune_mix, test_mix) if x !== nothing]
    say("ten starts: %.0f ms per query; one root in %.4f of the %d queries\n", 1000t / ntune, mean(nroots .== 1), length(nroots))
    c1 = calibrate_temperature(tune_mix, codes(), tune_y .+ 1; scale_bounds = (1, 1))
    c2 = calibrate_temperature(tune_mix, codes(), tune_y .+ 1)
    say("fitted on the tuning images: τ alone %.4f; τ %.4f with κ %.4f\n", c1.temperature, c2.temperature, c2.cov_scale)
    lab = y[1:ntest]
    probs(kw) = reduce(hcat, [x === nothing ? fill(0.1, NY) :
                              (a = categorical_answer(x, codes(); kw...); a.belief === nothing ? fill(0.1, NY) : probabilities(a.belief))
                              for x in test_mix])
    readings = ["Laplace weights, hard assignment" => (;), "code posterior, τ alone" => (temperature = c1.temperature,),
                "code posterior, τ and κ" => (temperature = c2.temperature, cov_scale = c2.cov_scale)]
    Ps = Dict{String,Matrix{Float64}}()
    for (name, kw) in readings
        P = probs(kw); Ps[name] = P
        nll = -mean(log(max(P[l + 1, b], 1e-12)) for (b, l) in enumerate(lab))
        say("%-34s accuracy %.4f  NLL %.3f  ECE %.4f  mean max-probability %.3f\n", name,
            mean(vec(map(argmax, eachcol(P))) .- 1 .== lab), nll, ece(P, lab), mean(maximum(P; dims = 1)))
    end
    save_result("calibrate"; P = Ps, labels = lab, tau = c2.temperature, kappa = c2.cov_scale, tau_alone = c1.temperature,
                nroots = nroots, ms_per_query = 1000t / ntune)
end

# --- label → image -----------------------------------------------------------------------------

# a softmax MLP trained on the real images scores the generated ones (as `sample_eval.jl`)
function judge(; epochs = small(5, 1), rng = Xoshiro(0))
    Ztr, ytr = joint(:train)
    net = Chain(Dense(NX => WIDTH, swish), Dense(WIDTH => WIDTH, swish), Dense(WIDTH => NY))
    ps, st = Lux.setup(rng, net); ps = GDEV(ps)
    opt = Optimisers.setup(Optimisers.Adam(1e-3), ps)
    X = Float32.(Ztr[IMAGE, :])
    for _ in 1:epochs, idx in Iterators.partition(randperm(rng, size(X, 2)), 128)
        x, yy = GDEV(X[:, idx]), GDEV(Float32.(Matrix(1.0I, NY, NY)[:, ytr[idx] .+ 1]))
        g = only(Zygote.gradient(p -> (l = first(net(x, p, st)); -sum(yy .* (l .- log.(sum(exp.(l); dims = 1)))) / size(x, 2)), ps))
        opt, ps = Optimisers.update!(opt, ps, g)
    end
    return Z -> (l = Float64.(CDEV(first(net(GDEV(Float32.(clamp.(Z[IMAGE, :], -1, 1))), ps, st))));
                 P = exp.(l .- maximum(l; dims = 1)); P ./ sum(P; dims = 1))
end

function relation(levels; ρ = nothing, sampling = true)
    nodes = query_nodes(levels)
    ps, st = load_model()
    pred = predictor(network(); sampling)
    lv = ρ === nothing ? nothing : query_levels(pred, ρ)
    return ImplicitDiffusion(pred, nodes; λ = density_lambda(SCHED, nodes), batched = true, levels = lv), GDEV(ps), st
end

const RHO_GEN = [zeros(NX); fill(Inf, NY)]

# the label clamped, the image drawn by the reverse diffusion; four samplers, 20 draws per class
function stage_samples(; n = small(20, 2), steps = small(200, 20))
    softmax_of = judge()
    Z, y = joint(:test)
    real = mean(vec(map(argmax, eachcol(softmax_of(Z[:, 1:9000])))) .- 1 .== y[1:9000])
    say("the judge on real test images 1–9000: accuracy %.4f\n", real)
    m, ps, st = relation(GEN)
    configs = ["label held clean" => (clamp_level = SCHED.tmin,),
               "held, guidance 1" => (clamp_level = SCHED.tmin, guidance = 1.0),
               "held, guidance 3" => (clamp_level = SCHED.tmin, guidance = 3.0),
               "label replaced" => (;)]
    out = Dict{String,Any}()
    for (name, kw) in configs
        hits, conf, draws = 0, 0.0, Matrix{Float64}[]
        t = @elapsed for k in 0:9
            S, _ = implicit_sample(m, [zeros(NX); codes()[:, k + 1]], RHO_GEN, ps, st; n, steps, rng = Xoshiro(k), kw...)
            P = softmax_of(S)
            hits += count(==(k), vec(map(argmax, eachcol(P))) .- 1); conf += sum(P[k + 1, :])
            push!(draws, S)
        end
        say("%-18s recognised as the clamped label %.3f, mean judge probability %.3f (%.1f s per class of %d)\n",
            name, hits / 10n, conf / 10n, t / 10, n)
        out[name] = (draws = draws, recognised = hits / 10n, probability = conf / 10n)
    end
    save_result("samples"; results = out, judge_on_real = real)
end

# the label clamped, the 784 pixels solved: the mode reached from a draw and from a blank image
# (trust region, matrix-free)
function stage_modes(; maxiters = small(parse(Int, get(ENV, "MAXITERS", "200")), 3))
    softmax_of = judge()
    m, ps, st = relation(GEN; ρ = RHO_GEN)
    ms, _, _ = relation(GEN)
    rows = Any[]
    for start in ("sample", "blank"), k in 0:9
        z₀ = [zeros(NX); codes()[:, k + 1]]
        zi = start == "blank" ? z₀ :
             implicit_sample(ms, z₀, RHO_GEN, ps, st; n = 1, steps = 200, rng = Xoshiro(100 + k), clamp_level = SCHED.tmin, guidance = 1.0)[1][:, 1]
        t = @elapsed sol, _ = implicit_infer(m, z₀, RHO_GEN, ps, st; z_init = zi, linsolve = KrylovSolve(), maxiters, method = :trust_region)
        judged = argmax(softmax_of(reshape(sol.z, :, 1))[:, 1]) - 1
        say("mode from a %-6s label %d: converged %s, stable %s, %d iterations, residual %.1e, judged %d, moved %.3f RMS, %.1f s\n",
            start, k, sol.converged, sol.stable, sol.iters, sol.residual, judged, norm(sol.z[IMAGE] .- zi[IMAGE]) / sqrt(NX), t)
        push!(rows, (start = start, label = k, init = zi, mode = sol.z, converged = sol.converged, stable = sol.stable,
                     iters = sol.iters, residual = sol.residual, judged = judged, seconds = t))
    end
    for start in ("sample", "blank")
        r = filter(x -> x.start == start, rows)
        say("modes from a %s: converged and stable %d/10, judged as the label %d/10, median %.1f s\n", start,
            count(x -> x.converged && x.stable, r), count(x -> x.judged == x.label, r), median([x.seconds for x in r]))
    end
    save_result("modes"; rows = rows)
end

# --- both at once: half an image clamped, the other half and the label free ---------------------

# the top 14 rows clamped. A draw by the clamped sampler (RePaint's replacement), then the root of
# the joint solve started at the draw. Scored: the label of each against the true label, and the
# classification of the full image (one start) for comparison.
function stage_inpaint(; n = small(parse(Int, get(ENV, "NINPAINT", "100")), 10), steps = small(200, 20))
    Z, y = joint(:test)
    softmax_of = judge()
    m, ps, st = relation(MID)               # the field of the classifier, both blocks annealed
    ms, _, _ = relation(GEN)
    top = vec([r ≤ 14 for c in 1:28, r in 1:28])         # MLDatasets stores 28×28 as width × height
    ρ = [ifelse.(top, Inf, 0.0); zeros(NY)]
    rows = Any[]
    for b in 1:n
        z₀ = [ifelse.(top, Z[IMAGE, b], 0.0); zeros(NY)]
        ts = @elapsed S, _ = implicit_sample(ms, z₀, ρ, ps, st; n = 1, steps, rng = Xoshiro(b))
        ta = @elapsed sol, _ = implicit_infer(m, z₀, ρ, ps, st; z_init = S[:, 1], linsolve = KrylovSolve(), maxiters = 50,
                                              method = :trust_region)
        push!(rows, (index = b, label = y[b], draw = S[:, 1], answer = sol.z, draw_label = argmax(S[LABEL, 1]) - 1,
                     answer_label = argmax(sol.z[LABEL]) - 1, judged_draw = argmax(softmax_of(S)[:, 1]) - 1,
                     judged_answer = argmax(softmax_of(reshape(sol.z, :, 1))[:, 1]) - 1,
                     converged = sol.converged, stable = sol.stable, seconds_draw = ts, seconds_solve = ta))
        b % 10 == 0 && say("%d of %d inpainted\n", b, n)
    end
    f(g) = mean(g, rows)
    say("inpainting, top half clamped, test images 1–%d:\n", n)
    say("  label of the draw correct %.3f, the judge reads the completed draw as the true digit %.3f (%.1f s per draw)\n",
        f(r -> r.draw_label == r.label), f(r -> r.judged_draw == r.label), f(r -> r.seconds_draw))
    say("  label of the solved answer correct %.3f, judged %.3f, converged and stable %.3f (%.1f s per solve)\n",
        f(r -> r.answer_label == r.label), f(r -> r.judged_answer == r.label), f(r -> r.converged && r.stable), f(r -> r.seconds_solve))
    say("  label of the draw agrees with the judge on the completed draw %.3f\n", f(r -> r.draw_label == r.judged_draw))
    save_result("inpaint"; rows = rows)
end

STAGE == "tune" && stage_tune()
STAGE == "classify" && stage_classify()
STAGE == "baselines" && stage_baselines()
STAGE == "calibrate" && stage_calibrate()
STAGE == "samples" && stage_samples()
STAGE == "modes" && stage_modes()
STAGE == "inpaint" && stage_inpaint()
