# Figure for the experiments section: (a) the upper answer y on the circle against the inference
# levels t_max, with the exact posterior mode for reference; (b) learning the precision by the adjoint.
# Run: julia --project=. figure.jl   (writes ../fig_inpainting.svg)

include("inpainting.jl")       # learner, answer, learn_precision, h2, levels_upto
using CairoMakie

const R, s, σx = 1.0, 0.05, 0.05
const μring = let φ = range(0, 2π; length = 401)[1:400]
    vcat(R .* cos.(φ)', R .* sin.(φ)')
end

# exact posterior mode in the upper half plane (mean-shift iteration, as in inpainting.jl)
function upper_mode(xobs)
    z = [xobs, 0.6]
    for _ in 1:20000
        ℓ = [-sum(abs2, z .- μring[:, j]) / (2s^2) for j in axes(μring, 2)]
        r = exp.(ℓ .- maximum(ℓ)); r ./= sum(r)
        m = μring * r
        znew = [(m[1] / s^2 + xobs / σx^2) / (1 / s^2 + 1 / σx^2), m[2]]
        norm(znew .- z) < 1e-13 && return znew[2]
        z = znew
    end
    return z[2]
end

# largest stable answer y (the upper branch, or the single merged root)
function upper_root(xobs, tmax)
    L = learner(μring, s, levels_upto(tmax))
    roots, _ = implicit_roots(L.m, [xobs, 0.0], [1 / σx, 0.0], L.ps, L.st; nstarts = 24, spread = 1.0)
    return maximum(r.z[2] for r in roots)
end

tgrid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25]
xs = (0.0, 0.6, 0.9)
colors = ["#257de0", "#f47230", "#00b894"]     # categorical slots 1-3, validated (light)
markers = [:circle, :rect, :utriangle]
ink, ink2 = "#1f1f1f", "#6b6b6b"

# (b) data: precision learning on the Gaussian prior, as in experiment A
d, v0, σv, N = 2, 1.0, 0.5, 400
LA = learner(zeros(d, 1), sqrt(v0), levels_upto(0.05))
κ = LA.λ * sum(LA.nodes.w[k] * h2(t) / (v0 + h2(t)) for (k, t) in enumerate(LA.nodes.t))
rng = Xoshiro(1)
for _ in 1:20; randn(rng, d); end              # same draws as inpainting.jl after A0
X = sqrt(v0) .* randn(rng, d, N); Y = X .+ σv .* randn(rng, d, N)
c = sum(X .* Y) / sum(Y .* Y)
ρemp = sqrt(κ * c / (1 - c))
_, trace = learn_precision(LA, X, Y)

set_theme!(theme_latexfonts()); update_theme!(fontsize = 9, Axis = (
    xgridvisible = false, ygridcolor = "#e6e6e6", ygridwidth = 0.6,
    leftspinecolor = ink2, bottomspinecolor = ink2, topspinevisible = false, rightspinevisible = false,
    xtickcolor = ink2, ytickcolor = ink2, xticklabelcolor = ink, yticklabelcolor = ink,
    xlabelcolor = ink, ylabelcolor = ink, titlecolor = ink, titlealign = :left, titlefont = :regular))

fig = Figure(size = (504, 190), backgroundcolor = :white, figure_padding = (4, 14, 4, 4))

ax1 = Axis(fig[1, 1]; xlabel = L"largest inference level $t_{\max}$", ylabel = L"answer $y$ (upper branch)",
           title = L"(a) circle, $x$ observed with $\sigma_v = 0.05$", limits = (0, 0.31, -0.05, 1.08))
for (i, x) in enumerate(xs)
    ys = [upper_root(x, t) for t in tgrid]
    ym = upper_mode(x)
    hlines!(ax1, [ym]; color = colors[i], linestyle = :dash, linewidth = 1)
    lines!(ax1, tgrid, ys; color = colors[i], linewidth = 2)
    scatter!(ax1, tgrid, ys; color = colors[i], marker = markers[i], markersize = 7,
             strokecolor = :white, strokewidth = 1.2, label = "x = $x")
    dy = x == 0.6 ? 0.045 : 0.0                 # clear the green dashed line
    text!(ax1, tgrid[end] + 0.006, ys[end] + dy; text = "x = $x", color = ink, fontsize = 8, align = (:left, :center))
end
lines!(ax1, [NaN], [NaN]; color = ink2, linestyle = :dash, linewidth = 1, label = "exact posterior mode")
axislegend(ax1; position = :lb, framevisible = false, labelsize = 7.5, rowgap = -2, patchsize = (14, 8),
           padding = (2, 2, 0, 0), merge = true)

ax2 = Axis(fig[1, 2]; xlabel = "gradient step", ylabel = L"precision $\rho$",
           title = L"(b) learning $\rho$ by the adjoint (Gaussian prior)", limits = (0, length(trace) * 1.02, 0.3, 2.25))
hlines!(ax2, [1 / σv]; color = ink2, linestyle = :dot, linewidth = 1)
hlines!(ax2, [ρemp]; color = ink2, linestyle = :dash, linewidth = 1)
lines!(ax2, 0:length(trace), [0.5; trace]; color = colors[1], linewidth = 2)
text!(ax2, length(trace), 1 / σv; text = L"1/\sigma_v = 2", color = ink, fontsize = 8, align = (:right, :bottom))
text!(ax2, length(trace), ρemp; text = "optimum $(round(ρemp; digits = 4))", color = ink, fontsize = 8, align = (:right, :top))
text!(ax2, 10, 0.55; text = L"learned $\rho$", color = ink, fontsize = 8, align = (:left, :bottom))

colgap!(fig.layout, 18)
save(joinpath(@__DIR__, "..", "fig_inpainting.svg"), fig)
save(joinpath(@__DIR__, "..", "fig_inpainting.png"), fig; px_per_unit = 3)
println("saved")
