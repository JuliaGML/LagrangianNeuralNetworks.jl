#!/usr/bin/env julia
# Generate dark- and light-mode README animations for LagrangianNeuralNetworks.jl:
# LagrangianNeuralNetwork trained with LNNLoss on the nonlinear pendulum and
# rolled out with DiscreteLagrangian + variational_rollout.
#
# Usage:
#   julia --project=scripts scripts/readme_animations.jl --results-dir results
#   julia --project=scripts scripts/readme_animations.jl --results-dir results --keyframes-only

using CairoMakie
using GeometricMachineLearning: Adam, Batch, CPU, DataLoader, NeuralNetwork,
                                TrainingOptimizer, train!
using LagrangianNeuralNetworks
using Random

const IMG2WEBP = something(Sys.which("img2webp"), "/opt/homebrew/bin/img2webp")

struct ThemeSpec
    name::String
    bg::String
    panel::String
    border::String
    grid::String
    text::String
    subtext::String
    geo::String
    std::String
    ref::String
end

const DARK_THEME = ThemeSpec(
    "dark",
    "#0D1117",
    "#131922",
    "#2A3546",
    "#1E293B",
    "#E6EDF3",
    "#94A2B6",
    "#38BDF8",
    "#FB923C",
    "#E6EDF3"
)

const LIGHT_THEME = ThemeSpec(
    "light",
    "#FFFFFF",
    "#F8FAFC",
    "#D8E0E9",
    "#E5EBF2",
    "#0F172A",
    "#54647B",
    "#0284C7",
    "#EA580C",
    "#334155"
)

function parse_args(args)
    results_dir = ""
    keyframes_only = false
    i = 1
    while i <= length(args)
        if args[i] == "--results-dir"
            i < length(args) || error("Missing value for --results-dir.")
            results_dir = String(args[i + 1])
            i += 2
        elseif startswith(args[i], "--results-dir=")
            results_dir = String(split(args[i], "="; limit = 2)[2])
            i += 1
        elseif args[i] == "--keyframes-only"
            keyframes_only = true
            i += 1
        else
            error("Unknown argument: $(args[i])")
        end
    end
    isempty(results_dir) &&
        error("Pass --results-dir <dir> to specify a non-empty output directory.")
    return (; results_dir, keyframes_only)
end

function style_axis!(ax, th::ThemeSpec)
    ax.backgroundcolor = th.panel
    ax.xgridcolor = th.grid
    ax.ygridcolor = th.grid
    ax.xgridwidth = 0.8
    ax.ygridwidth = 0.8
    ax.topspinecolor = th.border
    ax.bottomspinecolor = th.border
    ax.leftspinecolor = th.border
    ax.rightspinecolor = th.border
    ax.topspinevisible = true
    ax.rightspinevisible = true
    ax.xtickcolor = th.border
    ax.ytickcolor = th.border
    ax.xticklabelcolor = th.subtext
    ax.yticklabelcolor = th.subtext
    ax.xlabelcolor = th.text
    ax.ylabelcolor = th.text
    ax.titlecolor = th.text
    ax.titlesize = 13.5
    ax.xlabelsize = 12
    ax.ylabelsize = 12
    ax.xticklabelsize = 10.5
    ax.yticklabelsize = 10.5
    return ax
end

function build_header!(
        fig, th::ThemeSpec, title_str, subtitle_str, leg_entries, labels, counter_obs)
    header = fig[1, 1:2] = GridLayout()

    left = header[1, 1] = GridLayout()
    Label(
        left[1, 1], title_str;
        color = th.text, fontsize = 18.5, font = :bold, halign = :left, tellwidth = false
    )
    Label(
        left[2, 1], subtitle_str;
        color = th.subtext, fontsize = 11.5, halign = :left, tellwidth = false
    )
    rowgap!(left, 2)

    right = header[1, 2] = GridLayout()
    Legend(
        right[1, 1], leg_entries, labels;
        orientation = :horizontal, framevisible = false,
        labelcolor = th.text, labelsize = 11.5,
        patchsize = (20, 10), colgap = 12, halign = :right, tellwidth = false
    )
    Label(
        right[2, 1], counter_obs;
        color = th.subtext, fontsize = 11.5, halign = :right, tellwidth = false
    )
    rowgap!(right, 2)
    colsize!(header, 1, Relative(0.56))
    colsize!(header, 2, Relative(0.44))
    return header
end

function encode_webp(frames::Vector{String}, outpath::String, fps::Int)
    ms = round(Int, 1000 / fps)
    cmd_args = String["-loop", "0"]
    for (idx, f) in enumerate(frames)
        d = idx == length(frames) ? 1200 : ms
        push!(cmd_args, "-d", string(d), "-mixed", "-q", "82", "-m", "4", f)
    end
    push!(cmd_args, "-o", outpath)
    run(`$IMG2WEBP $cmd_args`)
    return outpath
end

E_pendulum(q, q̇) = 0.5 * q̇^2 + (1.0 - cos(q))

function rk4_pendulum(q0, q̇0, Δt, nsteps)
    q = zeros(nsteps + 1)
    q̇ = zeros(nsteps + 1)
    q[1] = q0
    q̇[1] = q̇0
    f(s) = (s[2], -sin(s[1]))
    for k in 1:nsteps
        s = (q[k], q̇[k])
        k1 = f(s)
        k2 = f((s[1] + 0.5 * Δt * k1[1], s[2] + 0.5 * Δt * k1[2]))
        k3 = f((s[1] + 0.5 * Δt * k2[1], s[2] + 0.5 * Δt * k2[2]))
        k4 = f((s[1] + Δt * k3[1], s[2] + Δt * k3[2]))
        q[k + 1] = s[1] + (Δt / 6) * (k1[1] + 2k2[1] + 2k3[1] + k4[1])
        q̇[k + 1] = s[2] + (Δt / 6) * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
    end
    return q, q̇
end

function compute_lnn_data()
    # 13x13 grid of (q, q̇) in [-1.5, 1.5]^2 with exact pendulum acceleration q̈ = -sin(q)
    grid = range(-1.5, 1.5; length = 13)
    input = reduce(hcat, [[q, q̇] for q in grid for q̇ in grid])
    output = -sin.(input[1:1, :])

    # Compact network compiles symbolic Euler-Lagrange pullback quickly. Build the symbolic
    # loss before seeding so symbolic construction cannot shift the training RNG stream.
    arch = LagrangianNeuralNetwork(2; width = 4, nhidden = 1)
    loss = LNNLoss(arch)

    Random.seed!(42)
    nn = NeuralNetwork(arch, CPU(), Float64)
    dl = DataLoader(input, output; suppress_info = true)
    opt = TrainingOptimizer(nn.params; algorithm = Adam(), linesearch = 1.5e-2)
    nepochs = 280
    loss_hist = train!(
        nn, opt, dl, Batch(16), nepochs; loss = loss, show_progress = false)

    rel_acc_err = acceleration_error(nn, input, output)

    # Variational midpoint rollout of the learned Lagrangian
    Δt = 0.08
    nsteps = 300
    t_end = nsteps * Δt
    ts = ((1:nsteps) .- 0.5) .* Δt
    q_true, q̇_true = rk4_pendulum(1.15, 0.0, Δt, nsteps)

    dlag = DiscreteLagrangian(nn, Δt)
    Q_roll = variational_rollout(dlag, [q_true[1]], [q_true[2]], nsteps)
    q_nodes = vec(Q_roll)
    # Midpoint states match the midpoint rule used by DiscreteLagrangian(nn, Δt)
    q_lnn = [0.5 * (q_nodes[k] + q_nodes[k + 1]) for k in 1:nsteps]
    q̇_lnn = [(q_nodes[k + 1] - q_nodes[k]) / Δt for k in 1:nsteps]

    # Gauge-invariant learned energy E_θ(q, q̇) along the rollout
    E_nn = energy(nn)
    E_phys_0 = E_pendulum(q_true[1], q̇_true[1])
    err_phys = [max(abs(E_pendulum(q_lnn[k], q̇_lnn[k]) - E_phys_0) / E_phys_0, 1e-6)
                for k in 1:nsteps]

    E_nn_vals = [E_nn([q_lnn[k]], [q̇_lnn[k]]) for k in 1:nsteps]
    E_nn_scale = max(abs(E_nn_vals[1] - E_nn([0.0], [0.0])), 1e-6)
    err_learned = [max(abs(E_nn_vals[k] - E_nn_vals[1]) / E_nn_scale, 1e-6)
                   for k in 1:nsteps]

    # Learned energy contour field (shifted so E_θ(0, 0) = 0)
    qg = collect(range(-1.55, 1.55; length = 55))
    q̇g = collect(range(-1.55, 1.55; length = 55))
    E0_nn = E_nn([0.0], [0.0])
    E_grid = [E_nn([q], [q̇]) - E0_nn for q in qg, q̇ in q̇g]

    return (;
        ts, t_end, q_true, q̇_true, q_lnn, q̇_lnn,
        err_phys, err_learned, rel_acc_err,
        loss_hist = collect(Float64, loss_hist),
        qg, q̇g, E_grid, nepochs, Δt
    )
end

function render_lnn(data, th::ThemeSpec, outdir::String; keyframes_only::Bool)
    n_total = length(data.ts)
    frame_indices = unique(round.(Int, range(1, n_total; length = 180)))
    n_frames = length(frame_indices)

    k_obs = Observable(1)
    counter_obs = @lift("t = $(round(data.ts[frame_indices[$k_obs]]; digits = 1)) / $(round(Int, data.t_end))  •  acc err = $(round(100 * data.rel_acc_err; digits = 2))%")

    fig = Figure(size = (960, 490), backgroundcolor = th.bg, figure_padding = (
        18, 22, 16, 16))
    leg_entries = [
        [LineElement(color = (th.ref, 0.72), linewidth = 1.8, linestyle = :dash)],
        [LineElement(color = th.geo, linewidth = 3.0)],
        [LineElement(color = th.std, linewidth = 2.4)]
    ]
    build_header!(
        fig, th,
        "Lagrangian Neural Network & Variational Rollout",
        "LagrangianNeuralNetwork (LNNLoss) → DiscreteLagrangian • variational_rollout (Δt = $(data.Δt))",
        leg_entries,
        ["Exact pendulum", "LNN (ΔEθ)", "Physical ΔE"],
        counter_obs
    )

    body = fig[2, 1:2] = GridLayout()
    colgap!(body, 22)
    rowgap!(fig.layout, 10)

    # Left panel: Learned energy level sets + phase portrait
    ax_phase = Axis(
        body[1, 1];
        title = "Learned Energy Contours Eθ(q, q̇) & Rollout",
        xlabel = "Angle q",
        ylabel = "Angular velocity q̇",
        aspect = DataAspect()
    )
    style_axis!(ax_phase, th)
    xlims!(ax_phase, -1.55, 1.55)
    ylims!(ax_phase, -1.55, 1.55)

    contour!(
        ax_phase, data.qg, data.q̇g, data.E_grid;
        levels = 12,
        color = (th.geo, th.name == "dark" ? 0.25 : 0.22),
        linewidth = 1.0
    )

    lines!(
        ax_phase, data.q_true, data.q̇_true;
        color = (th.ref, 0.65), linestyle = :dash, linewidth = 1.7
    )
    lines!(
        ax_phase,
        @lift(data.q_lnn[1:frame_indices[$k_obs]]),
        @lift(data.q̇_lnn[1:frame_indices[$k_obs]]);
        color = th.geo, linewidth = 2.5
    )
    scatter!(
        ax_phase,
        @lift([data.q_lnn[frame_indices[$k_obs]]]),
        @lift([data.q̇_lnn[frame_indices[$k_obs]]]);
        color = th.geo, markersize = 10, strokecolor = th.bg, strokewidth = 1.2
    )

    # Right column: Energy conservation (top) + LNNLoss curve (bottom)
    right_col = body[1, 2] = GridLayout()
    rowgap!(right_col, 16)

    ax_err = Axis(
        right_col[1, 1];
        title = "Relative Energy Error Along Variational Rollout",
        xlabel = "Time t",
        ylabel = "|ΔE| / E₀",
        yscale = log10
    )
    style_axis!(ax_err, th)
    xlims!(ax_err, 0.0, data.t_end)
    emax = max(maximum(data.err_phys), maximum(data.err_learned), 0.05)
    ylims!(ax_err, 1e-6, 10.0^ceil(log10(emax) + 0.4))

    lines!(
        ax_err,
        @lift(data.ts[1:frame_indices[$k_obs]]),
        @lift(data.err_phys[1:frame_indices[$k_obs]]);
        color = th.std, linewidth = 2.0
    )
    lines!(
        ax_err,
        @lift(data.ts[1:frame_indices[$k_obs]]),
        @lift(data.err_learned[1:frame_indices[$k_obs]]);
        color = th.geo, linewidth = 2.4
    )
    scatter!(
        ax_err,
        @lift([data.ts[frame_indices[$k_obs]]]),
        @lift([data.err_phys[frame_indices[$k_obs]]]);
        color = th.std, markersize = 7, strokecolor = th.bg, strokewidth = 1.1
    )
    scatter!(
        ax_err,
        @lift([data.ts[frame_indices[$k_obs]]]),
        @lift([data.err_learned[frame_indices[$k_obs]]]);
        color = th.geo, markersize = 7.5, strokecolor = th.bg, strokewidth = 1.1
    )

    ax_loss = Axis(
        right_col[2, 1];
        title = "LNNLoss Training Convergence",
        xlabel = "Epoch",
        ylabel = "LNNLoss",
        yscale = log10
    )
    style_axis!(ax_loss, th)
    eps_x = collect(1:data.nepochs)
    lines!(ax_loss, eps_x, max.(data.loss_hist, 1e-8); color = th.geo, linewidth = 2.1)
    xlims!(ax_loss, 1, data.nepochs)

    colsize!(body, 1, Relative(0.49))
    colsize!(body, 2, Relative(0.51))
    rowsize!(right_col, 1, Relative(0.60))
    rowsize!(right_col, 2, Relative(0.40))

    mkpath(outdir)
    if keyframes_only
        k_obs[] = n_frames
        out = joinpath(outdir, "lnn_pendulum_$(th.name)_keyframe.png")
        save(out, fig; px_per_unit = 1.5)
        return out
    end

    out = joinpath(outdir, "lnn_pendulum_$(th.name).webp")
    mktempdir() do frame_dir
        frame_paths = String[]
        for k in 1:n_frames
            k_obs[] = k
            fp = joinpath(frame_dir, "frame_$(lpad(k, 4, '0')).png")
            save(fp, fig; px_per_unit = 1.25)
            push!(frame_paths, fp)
        end
        encode_webp(frame_paths, out, 22)
    end
    return out
end

function main(args = ARGS)
    opts = parse_args(args)
    if !opts.keyframes_only && !isfile(IMG2WEBP)
        error(
            "img2webp not found on PATH (or at $IMG2WEBP); install webp or pass --keyframes-only."
        )
    end
    data = compute_lnn_data()
    for th in (DARK_THEME, LIGHT_THEME)
        out = render_lnn(data, th, opts.results_dir; keyframes_only = opts.keyframes_only)
        println("Wrote ", out, " (", round(filesize(out) / 1024; digits = 1), " KiB)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
