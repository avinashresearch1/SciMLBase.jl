using Makie: Makie
using SciMLBase: SciMLBase, DiffEqArray, ODEFunction, ODEProblem, RODEFunction, RODEProblem
using SymbolicIndexingInterface: SymbolicIndexingInterface, ParameterTimeseriesCollection,
    ParameterTimeseriesIndex, SymbolCache
using Test: @test, @testset

if Base.find_package("CairoMakie") !== nothing
    import CairoMakie
end

struct MakieDiscreteFixture{S, D}
    symbols::S
    discretes::D
end

SymbolicIndexingInterface.symbolic_container(sys::MakieDiscreteFixture) = sys.symbols
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::MakieDiscreteFixture, params, update::Pair
    )
    return copy(last(update))
end
function SciMLBase.create_parameter_timeseries_collection(sys::MakieDiscreteFixture, params, tspan)
    return ParameterTimeseriesCollection((sys.discretes,), copy(params))
end

@testset "Makie discrete timeseries" begin
    times = [1.0, 4.0, 16.0]
    samples = [[2.0, 20.0], [5.0, 60.0], [7.0, 70.0]]
    symbols = SymbolCache(
        [:x], [:q, :r], :t; timeseries_parameters = Dict(
            :q => ParameterTimeseriesIndex(1, 1), :r => ParameterTimeseriesIndex(1, 2)
        )
    )
    function make_solution(times, sample_times, samples; span = (first(times), last(times)))
        sys = MakieDiscreteFixture(symbols, DiffEqArray(samples, sample_times))
        prob = ODEProblem(ODEFunction((u, p, t) -> [1.0]; sys), [2.0 + first(span)], span, [2.0, 20.0])
        return SciMLBase.build_solution(prob, nothing, times, [[2.0 + t] for t in times])
    end
    sol = make_solution(times, times, samples)
    save_points = [Makie.Point2f(t, first(sample)) for (t, sample) in zip(times, samples)]
    step_points = Makie.Point2f.([(1, 2), (4, 2), (4, 5), (16, 5), (16, 7)])

    @testset "Discrete and empty selections" begin
        specs = Makie.convert_arguments(Makie.Lines, sol; idxs = :q)
        @test length(specs) == 2
        @test only(specs[1].args) == step_points
        @test only(specs[2].args) == save_points
        specs = Makie.convert_arguments(Makie.Lines, sol; idxs = (:t, :q), scatter_discretes = false)
        @test only(only(specs).args) == step_points
        @test only(only(Makie.convert_arguments(Makie.Scatter, sol; idxs = :q)).args) == save_points
        @test isempty(Makie.convert_arguments(Makie.Lines, sol; idxs = Int[]))
    end

    @testset "Mixed selections render" begin
        fig = Makie.Figure()
        mixed = Makie.lines!(Makie.Axis(fig[1, 2]), sol; idxs = [:x, :q])
        discrete = Makie.lines!(Makie.Axis(fig[1, 1]), sol; idxs = :q)
        @test length(discrete.plots) == 2
        @test length(mixed.plots) == 3
        @test mixed.plots[2] isa Makie.Lines
        @test mixed.plots[3] isa Makie.Scatter
        @test mixed.plots[1][1][] == Makie.Point2f.([(1, 3), (4, 6), (16, 18)])
        @test mixed.plots[2][1][] == step_points
        @test mixed.plots[3][1][] == save_points
        if isdefined(@__MODULE__, :CairoMakie)
            @test !isempty(CairoMakie.colorbuffer(fig))
        end
    end

    @testset "Discrete saves without state saves" begin
        no_state = make_solution(Float64[], times, samples; span = (1.0, 16.0))
        specs = Makie.convert_arguments(Makie.Lines, no_state; idxs = :q)
        @test only(specs[1].args) == step_points
        @test only(specs[2].args) == save_points
        specs = Makie.convert_arguments(Makie.Scatter, no_state; idxs = :q)
        @test only(only(specs).args) == save_points
    end

    @testset "Partial solution frame" begin
        partial = SciMLBase.solution_new_tslocation(make_solution(times, times[1:1], samples[1:1]), 2)
        specs = Makie.convert_arguments(Makie.Lines, partial; idxs = [:x, :q])
        @test only(specs[1].args) == Makie.Point2f.([(1, 3), (4, 6)])
        @test only(specs[2].args) == Makie.Point2f.([(1, 2), (4, 2)])
        @test only(specs[3].args) == [Makie.Point2f(1, 2)]
        partial = SciMLBase.solution_new_tslocation(sol, 2)
        specs = Makie.convert_arguments(Makie.Lines, partial; idxs = [:x, :q])
        @test only(specs[3].args) == save_points[1:2]
    end

    @testset "Same-clock phase plots use discrete saves" begin
        sparse = make_solution(times[[1, 3]], times, samples)
        points = Makie.Point2f.([(2, 20), (5, 60), (7, 70)])
        specs = Makie.convert_arguments(Makie.Scatter, sparse; idxs = (:q, :r))
        @test only(only(specs).args) == points
        specs = Makie.convert_arguments(Makie.Scatter, sparse; idxs = (:q, :r), denseplot = false, plotdensity = 3)
        @test only(only(specs).args) == points
        specs = Makie.convert_arguments(Makie.Scatter, sparse; idxs = (:q, :r), plotat = [1.0, 16.0])
        @test only(only(specs).args) == points[[1, 3]]
        specs = Makie.convert_arguments(Makie.Lines, sparse; idxs = (:q, :r))
        @test only(only(specs).args) == points
        fig = Makie.Figure()
        phase = Makie.scatterlines!(Makie.Axis(fig[1, 1]), sparse; idxs = (:q, :r))
        series = only(phase.plots)
        @test series isa Makie.ScatterLines
        @test series[1][] == points

        no_state = make_solution(Float64[], times, samples; span = (1.0, 16.0))
        points3d = Makie.Point3f.([(1, 2, 20), (4, 5, 60), (16, 7, 70)])
        for discrete_sol in (sparse, no_state)
            @test begin
                specs = Makie.convert_arguments(Makie.Scatter, discrete_sol; idxs = (0, :q, :r))
                only(only(specs).args) == points3d
            end
            @test begin
                specs = Makie.convert_arguments(Makie.Scatter, discrete_sol; idxs = (:q, :r), plotat = [5.0])
                only(only(specs).args) == [Makie.Point2f(5, 60)]
            end
        end
    end

    @testset "Discrete transforms preserve 3D coordinates" begin
        idxs = ((t, q) -> (t, q, 2q), 0, :q)
        specs = Makie.convert_arguments(Makie.ScatterLines, sol; idxs)
        @test length(specs) == 2
        @test only(specs[1].args) == Makie.Point3f.([(1, 2, 4), (4, 5, 10), (16, 7, 14)])
        @test only(specs[2].args) == Makie.Point3f.([(1, 2, 4), (4, 2, 4), (4, 5, 10), (16, 5, 10), (16, 7, 14)])
    end

    @testset "Discrete windows" begin
        for (window, vertices, markers) in (
                ((5.0, 6.0), [(5, 5), (6, 5)], Tuple{Int, Int}[]),
                ((3.0, 5.0), [(3, 2), (4, 2), (4, 5), (5, 5)], [(4, 5)]),
            )
            specs = Makie.convert_arguments(Makie.Lines, sol; idxs = :q, tspan = window)
            @test length(specs) == 1 + !isempty(markers)
            @test only(specs[1].args) == Makie.Point2f.(vertices)
            if !isempty(markers)
                @test only(specs[2].args) == Makie.Point2f.(markers)
            end
        end

        one_save = make_solution(times, times[1:1], samples[1:1])
        specs = Makie.convert_arguments(Makie.Lines, one_save; idxs = :q, tspan = (5.0, 6.0))
        @test only(only(specs).args) == Makie.Point2f.([(5, 2), (6, 2)])
        @test isempty(Makie.convert_arguments(Makie.Scatter, one_save; idxs = :q, tspan = (5.0, 6.0)))
        for tspan in (nothing, (1.0, 16.0))
            specs = Makie.convert_arguments(Makie.Lines, one_save; idxs = :q, tspan, scatter_discretes = false)
            @test only(only(specs).args) == Makie.Point2f.([(1, 2), (16, 2)])
        end

        backwards = make_solution(reverse(times), reverse(times), reverse(samples))
        specs = Makie.convert_arguments(Makie.Lines, backwards; idxs = :q, tspan = (3.0, 5.0))
        @test only(specs[1].args) == Makie.Point2f.([(5, 7), (4, 7), (4, 5), (3, 5)])
        @test only(specs[2].args) == [Makie.Point2f(4, 5)]

        tied_saves = make_solution(reverse(times), [16.0, 16.0], samples[1:2])
        specs = Makie.convert_arguments(Makie.Lines, tied_saves; idxs = :q, tspan = (5.0, 6.0))
        @test only(only(specs).args) == Makie.Point2f.([(6, 5), (5, 5)])
        @test tied_saves(8.5; idxs = :q) == 5.0

        final_state = make_solution([1.0], [16.0], samples[3:3]; span = (16.0, 1.0))
        specs = Makie.convert_arguments(Makie.Lines, final_state; idxs = :q, tspan = (5.0, 6.0))
        @test only(only(specs).args) == Makie.Point2f.([(6, 7), (5, 7)])
    end

    @testset "Phase selections use the shared sampler" begin
        expected = Makie.Point3f.([(1, 2, 3), (8.5, 5, 10.5), (16, 7, 18)])
        specs = Makie.convert_arguments(Makie.Lines, sol; idxs = (0, :q, :x), denseplot = true, plotdensity = 3)
        @test only(only(specs).args) == expected

        backwards = make_solution(reverse(times), reverse(times), reverse(samples))
        @test backwards(8.5; idxs = :q) == 7.0
        @test backwards(8.5; idxs = [:q, :x]) == [7.0, 10.5]
        expected = Makie.Point3f.([(16, 7, 18), (8.5, 7, 10.5), (1, 2, 3)])
        specs = Makie.convert_arguments(Makie.Lines, backwards; idxs = (0, :q, :x), denseplot = true, plotdensity = 3)
        @test only(only(specs).args) == expected
    end

    @testset "Backward RODE discrete interpolation" begin
        for (sample_times, values, expected) in (
                ([16.0], samples[3:3], 7.0),
                ([16.0, 16.0], samples[1:2], 5.0),
            )
            sys = MakieDiscreteFixture(symbols, DiffEqArray(values, sample_times))
            f = RODEFunction((u, p, t, W) -> [1.0]; sys)
            prob = RODEProblem(f, [18.0], (16.0, 1.0), [2.0, 20.0])
            backward_rode = SciMLBase.build_solution(prob, nothing, [16.0, 1.0], [[18.0], [3.0]])
            @test backward_rode(8.5; idxs = :q) == expected
            @test backward_rode([8.5]; idxs = :q).u == [expected]
        end
    end
end

@testset "Makie analytic scatter renders in 2D and 3D" begin
    times = [1.0, 4.0, 16.0]
    analytic = (u0, p, t) -> [2.0 + t, 5.0 - 2t]
    prob = ODEProblem(ODEFunction((u, p, t) -> [1.0, -2.0]; analytic), [3.0, 3.0], (1.0, 16.0))
    sol = SciMLBase.build_solution(prob, nothing, times, [[2.0 + t, 6.0 - 2t] for t in times])
    fig = Makie.Figure()

    @testset "2D" begin
        plot = Makie.scatter!(Makie.Axis(fig[1, 1]), sol; idxs = 2, plot_analytic = true)
        @test length(plot.plots) == 2
        @test all(series -> series isa Makie.Scatter, plot.plots)
        @test plot.plots[1][1][] == Makie.Point2f.([(1, 4), (4, -2), (16, -26)])
        @test plot.plots[2][1][] == Makie.Point2f.([(1, 3), (4, -3), (16, -27)])
    end

    @testset "3D" begin
        scene = Makie.LScene(fig[1, 2]; show_axis = false)
        plot = Makie.scatter!(scene, sol; idxs = (0, 1, 2), plot_analytic = true)
        @test length(plot.plots) == 2
        @test all(series -> series isa Makie.Scatter, plot.plots)
        @test plot.plots[1][1][] == Makie.Point3f.([(1, 3, 4), (4, 6, -2), (16, 18, -26)])
        @test plot.plots[2][1][] == Makie.Point3f.([(1, 3, 3), (4, 6, -3), (16, 18, -27)])
    end
    if isdefined(@__MODULE__, :CairoMakie)
        @test !isempty(CairoMakie.colorbuffer(fig))
    end
end
