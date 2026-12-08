# Figures of the MNIST section, from results/*.jld2 (written by paper.jl). Two-column layout:
# column figures are 252 pt wide, the full-width one 516 pt; text 8 pt, as the IEEE template.
#
#     julia --project=. figures.jl          (writes ../../fig_mnist_*.svg)
#
# Digits are drawn dark on white (the data are white on black).

using CairoMakie, JLD2, MLDatasets, Statistics, Printf, LinearAlgebra

const RESULTS = get(ENV, "RESULTS", joinpath(@__DIR__, "results"))
const PAPER = get(ENV, "FIGDIR", normpath(joinpath(@__DIR__, "..", "..")))
const NX, NY = 784, 10
const IMAGE, LABEL = 1:NX, (NX + 1):(NX + NY)
# the first three slots of a CVD-validated categorical palette, in order
const BLUE, ORANGE, AQUA = colorant"#257de0", colorant"#f47230", colorant"#00b894"
const INK, INK2, GRID = colorant"#191919", colorant"#666666", colorant"#d9d9d9"
const COL, FULL = 252, 516

set_theme!(Theme(fontsize = 8, font = "TeX Gyre Heros Makie", figure_padding = 2,
                 Axis = (xgridcolor = GRID, ygridcolor = GRID, xgridwidth = 0.5, ygridwidth = 0.5,
                         spinewidth = 0.6, xtickwidth = 0.6, ytickwidth = 0.6, xticksize = 2.5, yticksize = 2.5,
                         titlefont = :regular, titlesize = 8, xlabelsize = 8, ylabelsize = 8,
                         xticklabelsize = 7, yticklabelsize = 7, topspinevisible = false, rightspinevisible = false),
                 Legend = (framevisible = false, labelsize = 7, patchsize = (10, 6), rowgap = 0, padding = (2, 2, 2, 2))))

load(name) = JLD2.load(joinpath(RESULTS, name * ".jld2"))
testset() = (d = MNIST(:test); (2 .* reshape(Float64.(d.features), NX, :) .- 1, d.targets))

# a 28 × 28 image as a heatmap matrix (x = column, y = up), intensity in [0, 1]
pix(x) = reshape(clamp.((x[IMAGE] .+ 1) ./ 2, 0, 1), 28, 28)[:, end:-1:1]
const TOP = [r ≤ 14 for c in 1:28, r in 1:28][:, end:-1:1]          # the clamped top half, as pix

function digit!(ax, x; mask = nothing, tint = ORANGE)
    hidedecorations!(ax); hidespines!(ax)
    heatmap!(ax, pix(x); colormap = :binary, colorrange = (0, 1))
    if mask !== nothing                                     # the free pixels, shaded
        heatmap!(ax, map(m -> m ? NaN : 1.0, mask); colormap = [RGBAf(tint.r, tint.g, tint.b, 0.35)], nan_color = :transparent)
    end
    ax.aspect = DataAspect()
    return ax
end

function thumbs!(g, X; rowlabels = nothing, collabels = nothing, gap = 1)
    for i in axes(X, 1), j in axes(X, 2)
        digit!(Axis(g[i, j]), X[i, j])
    end
    rowlabels === nothing || for (i, l) in enumerate(rowlabels)
        Label(g[i, 0], l; fontsize = 7, color = INK2, tellheight = false, padding = (0, 2, 0, 0))
    end
    collabels === nothing || for (j, l) in enumerate(collabels)
        Label(g[0, j], l; fontsize = 7, color = INK2, tellwidth = false, padding = (0, 0, 1, 0))
    end
    rowgap!(g, gap); colgap!(g, gap)
end

# the ten label coordinates as bars; the clamped/one-hot ones in blue, free ones in orange
function labelbars!(ax, y; color = ORANGE, highlight = nothing)
    ax.xticks = (0:9, string.(0:9)); ax.yticks = [0, 1]
    ax.xgridvisible = false; ax.ygridvisible = false
    cols = [highlight !== nothing && k == highlight ? INK : color for k in 0:9]
    barplot!(ax, 0:9, y; color = cols, gap = 0.25)
    ylims!(ax, -0.15, 1.1); xlims!(ax, -0.7, 9.7)
    return ax
end

# several digits as one image: a mosaic with 2-pixel white gaps, drawn in one axis (layout-proof)
function mosaic(X; gap = 2)                     # X: matrix of 794- (or 784-) vectors, rows × columns
    R, Cc = size(X)
    M = fill(0.0, Cc * 28 + (Cc - 1) * gap, R * 28 + (R - 1) * gap)
    for i in 1:R, j in 1:Cc
        x0, y0 = (j - 1) * (28 + gap), (R - i) * (28 + gap)
        M[(x0 + 1):(x0 + 28), (y0 + 1):(y0 + 28)] .= pix(X[i, j])
    end
    return M
end
function mosaic!(ax, X; gap = 2, masks = nothing)
    hidedecorations!(ax); hidespines!(ax)
    M = mosaic(X; gap)
    heatmap!(ax, M; colormap = :binary, colorrange = (0, 1))
    R, Cc = size(X)
    if masks !== nothing                         # free pixels shaded orange
        S = fill(NaN, size(M))
        for i in 1:R, j in 1:Cc
            masks[i, j] === nothing && continue
            x0, y0 = (j - 1) * (28 + gap), (R - i) * (28 + gap)
            S[(x0 + 1):(x0 + 28), (y0 + 1):(y0 + 28)] .= map(m -> m ? NaN : 1.0, masks[i, j])
        end
        heatmap!(ax, S; colormap = [RGBAf(ORANGE.r, ORANGE.g, ORANGE.b, 0.35)], nan_color = :transparent)
    end
    ax.aspect = DataAspect()
    limits!(ax, 0.5, size(M, 1) + 0.5, 0.5, size(M, 2) + 0.5)
    return ax
end
# the centre of mosaic cell (i, j) in axis coordinates
cell(i, j, R; gap = 2) = ((j - 1) * (28 + gap) + 14.5, (R - i) * (28 + gap) + 14.5)

# --- Fig. 1: one relation, three queries ----------------------------------------------------------

function fig_queries()
    X, lab = testset()
    cl = load("classify"); inp = load("inpaint")["rows"]; sm = load("samples")["results"]["held, guidance 1"]
    b = inp[findfirst(r -> r.answer_label == r.label && r.converged && r.stable && r.label ∉ (1, 7), inp)]
    ex = findfirst(i -> cl["labels"][i] == 7 && cl["ok"][i], eachindex(cl["labels"]))
    k = 3
    onehot = [i == k + 1 ? 1.0 : 0.0 for i in 1:NY]
    half = [ifelse.(vec(TOP[:, end:-1:1]), X[IMAGE, b.index], -1.0); zeros(NY)]
    rows = [
        ("(a) classify: the image clamped, the label free", X[:, ex], nothing, nothing, X[:, ex], cl["Y"][:, ex], ORANGE),
        ("(b) generate: the label clamped, the image free", fill(-1.0, NX), falses(28, 28), onehot, sm.draws[k + 1][:, 1], onehot, BLUE),
        ("(c) inpaint and classify: the top half clamped", half, TOP, nothing, b.answer, b.answer[LABEL], ORANGE),
    ]
    fig = Figure(size = (COL, 205))
    for (i, (title, xin, mask, yin, xout, yout, ocol)) in enumerate(rows)
        g = fig[i, 1] = GridLayout()
        Label(g[0, 1:5], title; halign = :left, tellwidth = false, padding = (0, 0, 0, 0))
        mosaic!(Axis(g[1, 1]), reshape([xin], 1, 1); masks = mask === nothing ? nothing : reshape([mask], 1, 1))
        ain = labelbars!(Axis(g[1, 2]), yin === nothing ? zeros(NY) : yin; color = BLUE)
        yin === nothing && text!(ain, 4.5, 0.45; text = "free", align = (:center, :center), color = ORANGE, fontsize = 7)
        hideydecorations!(ain)
        Label(g[1, 3], "→"; fontsize = 12, color = INK2)
        mosaic!(Axis(g[1, 4]), reshape([xout], 1, 1))
        aout = labelbars!(Axis(g[1, 5]), clamp.(yout, -0.1, 1.05); color = ocol)
        hideydecorations!(aout)
        colsize!(g, 1, Fixed(38)); colsize!(g, 2, Fixed(62)); colsize!(g, 3, Fixed(14))
        colsize!(g, 4, Fixed(38)); colsize!(g, 5, Fixed(62)); rowsize!(g, 1, Fixed(38))
        colgap!(g, 4); rowgap!(g, 1)
    end
    Legend(fig[4, 1], [PolyElement(color = BLUE), PolyElement(color = RGBAf(ORANGE.r, ORANGE.g, ORANGE.b, 0.35)), PolyElement(color = ORANGE)],
           ["clamped, ρ = ∞", "free pixels, ρ = 0", "free label, its answer"]; orientation = :horizontal, tellwidth = false)
    rowgap!(fig.layout, 4)
    save(joinpath(PAPER, "fig_mnist_queries.svg"), fig)
end

# --- Fig. 2: label → image, samples and modes ----------------------------------------------------

function fig_samples(; n = 8)
    d = load("samples")["results"]["held, guidance 1"].draws
    md = sort(filter(r -> r.start == "sample", load("modes")["rows"]); by = r -> r.label)
    fig = Figure(size = (COL, 236))
    a1 = mosaic!(Axis(fig[1, 1]; title = "draws"), [d[k + 1][:, j] for k in 0:9, j in 1:n])
    for k in 0:9
        text!(a1, -3, cell(k + 1, 1, 10)[2]; text = string(k), align = (:right, :center), color = INK2, fontsize = 7)
    end
    a2 = mosaic!(Axis(fig[1, 2]; title = "a mode"), reshape([r.mode for r in md], :, 1))
    for (i, r) in enumerate(md)
        r.stable || text!(a2, 27, cell(i, 1, 10)[2] + 13; text = "*", align = (:right, :top), color = ORANGE, fontsize = 10, font = :bold)
    end
    xlims!(a1, -12, nothing)
    colsize!(fig.layout, 2, Auto(1 / n * 1.6)); colgap!(fig.layout, 6)
    save(joinpath(PAPER, "fig_mnist_samples.svg"), fig)
end

# --- Fig. 3: inpainting and classifying at once --------------------------------------------------

function fig_inpaint(; n = 8)
    X, _ = testset()
    rows = load("inpaint")["rows"][1:n]
    halfimg(r) = [ifelse.(vec(TOP[:, end:-1:1]), X[IMAGE, r.index], -1.0); zeros(NY)]
    G = [X[:, r.index] for r in rows]
    Q = [halfimg(r) for r in rows]
    D = [r.draw for r in rows]
    A = [r.answer for r in rows]
    M = permutedims(hcat(G, Q, D, A))                         # 4 × n
    masks = permutedims(hcat(fill(nothing, n), fill(TOP, n), fill(nothing, n), fill(nothing, n)))
    fig = Figure(size = (COL, 138))
    ax = mosaic!(Axis(fig[1, 1]), M; masks)
    for (i, l) in enumerate(["test image", "query", "a draw", "answer"])
        text!(ax, -3, cell(i, 1, 4)[2]; text = l, align = (:right, :center), color = INK2, fontsize = 7)
    end
    text!(ax, -3, -9; text = "its label", align = (:right, :center), color = INK2, fontsize = 7)
    for (j, r) in enumerate(rows)
        ok = r.answer_label == r.label
        text!(ax, cell(1, j, 4)[1], -9; text = string(r.answer_label), align = (:center, :center),
              color = ok ? INK : ORANGE, font = ok ? :regular : :bold, fontsize = 8)
    end
    limits!(ax, -46, size(mosaic(M), 1) + 0.5, -16, size(mosaic(M), 2) + 0.5)
    save(joinpath(PAPER, "fig_mnist_inpaint.svg"), fig)
end

# --- Fig. 4: the ambiguous digits: where their roots lie -----------------------------------------

function fig_ambiguous(; k = 6)
    X, _ = testset()
    cl = load("classify"); Y, lab = cl["Y"], cl["labels"]
    second(v) = sort(v; rev = true)[2]
    # among the solves that ended converged at a stable root
    gap = [cl["ok"][b] ? maximum(Y[:, b]) - second(Y[:, b]) : Inf for b in axes(Y, 2)]
    idx = sortperm(gap)[1:k]
    fig = Figure(size = (COL, 96))
    for (j, b) in enumerate(idx)
        g = fig[1, j] = GridLayout()
        digit!(Axis(g[1, 1]), X[:, b])
        ax = labelbars!(Axis(g[2, 1]), clamp.(Y[:, b], -0.1, 1.05); highlight = lab[b])
        ax.xticks = (0:9, [i % 3 == 0 ? string(i) : "" for i in 0:9])
        j == 1 || hideydecorations!(ax; grid = false)
        rowsize!(g, 2, Fixed(28)); rowgap!(g, 2)
    end
    colgap!(fig.layout, 3)
    save(joinpath(PAPER, "fig_mnist_ambiguous.svg"), fig)
    return idx
end

# --- Fig. 5: reliability ----------------------------------------------------------------------

# bins of confidence, finer where the answers are (near 1); a bin with fewer than 10 queries is left out
function reliability(P, lab; edges = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1])
    conf = vec(maximum(P; dims = 1)); hit = (vec(map(argmax, eachcol(P))) .- 1) .== lab
    xs, ys, ns = Float64[], Float64[], Int[]
    for i in 1:(length(edges) - 1)
        sel = (conf .> edges[i]) .& (conf .≤ edges[i + 1])
        count(sel) ≥ 10 || continue
        push!(xs, mean(conf[sel])); push!(ys, mean(hit[sel])); push!(ns, count(sel))
    end
    return xs, ys, ns
end

function fig_reliability()
    c = load("calibrate"); bl = load("baselines")
    lab = c["labels"]; n = length(lab)
    series = [("root, Laplace weights", c["P"]["Laplace weights, hard assignment"], lab, ORANGE, :rect),
              ("root, code posterior (τ, κ)", c["P"]["code posterior, τ and κ"], lab, BLUE, :circle),
              ("softmax MLP", bl["softmax_P"][:, 1:n], bl["labels"][1:n], AQUA, :utriangle)]
    fig = Figure(size = (COL, 150))
    ax = Axis(fig[1, 1]; xlabel = "confidence (largest class probability)", ylabel = "accuracy",
              limits = (0, 1.02, 0, 1.02), xticks = 0:0.2:1, yticks = 0:0.2:1, aspect = 1)
    lines!(ax, [0, 1], [0, 1]; color = INK2, linestyle = :dash, linewidth = 0.8)
    for (name, P, l, col, mk) in series
        xs, ys, _ = reliability(P, l)
        scatterlines!(ax, xs, ys; color = col, linewidth = 1.5, marker = mk, markersize = 6,
                      strokecolor = :white, strokewidth = 0.8, label = name)
    end
    Legend(fig[1, 2], ax; tellheight = false, valign = :center)
    colgap!(fig.layout, 4)
    save(joinpath(PAPER, "fig_mnist_reliability.svg"), fig)
end

for f in (fig_queries, fig_samples, fig_inpaint, fig_ambiguous, fig_reliability)
    try
        f(); println("wrote ", f)
    catch e
        println("skipped ", f, ": ", sprint(showerror, e)[1:min(end, 300)])
    end
end
