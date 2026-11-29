using Test, SciMLBase

@testset "Convert NonlinearFunction to ODEFunction" begin
    f! = NonlinearFunction((du, u, p) -> du[1] = u[1] - p[1] + p[2])
    f = NonlinearFunction((u, p) -> u .- p[1] .+ p[2])

    _f! = ODEFunction(f!)
    _f = ODEFunction(f)

    @test _f! isa ODEFunction && isinplace(_f!)
    @test _f isa ODEFunction && !isinplace(_f)
end

@testset "Convert ODEFunction to NonlinearFunction" begin
    f! = ODEFunction((du, u, p, t) -> du[1] = u[1] - p[1] + p[2])
    f = ODEFunction((u, p, t) -> u .- p[1] .+ p[2])

    _f! = NonlinearFunction(f!)
    _f = NonlinearFunction(f)

    @test _f! isa NonlinearFunction && isinplace(_f!)
    @test _f isa NonlinearFunction && !isinplace(_f)
end

@testset "Convert ODEProblem to NonlinearProblem" begin
    function lorenz!(du, u, p, t)
        du[1] = 10.0(u[2] - u[1])
        du[2] = u[1] * (28.0 - u[3]) - u[2]
        du[3] = u[1] * u[2] - (8 / 3) * u[3]
    end
    u0 = [1.0; 0.0; 0.0]
    tspan = (0.0, 100.0)
    prob = ODEProblem(lorenz!, u0, tspan)
    nlprob = NonlinearProblem(prob)
end

@testset "Steady-state conversion preserves the parameter Jacobian" begin
    state_gain(t) = t == Inf ? 1.0 : 3.0
    parameter_gain(t) = t == Inf ? 1.0 : 2.0
    field(u, p, t) = state_gain(t) .* u .- parameter_gain(t) .* p
    field!(du, u, p, t) = (du .= field(u, p, t))
    analytic(u, p, t) = (parameter_gain(t) / state_gain(t)) .* p
    jac(u, p, t) = [state_gain(t);;]
    jac!(J, u, p, t) = (J[1, 1] = state_gain(t); J)
    paramjac(u, p, t = 0.0) = [-parameter_gain(t);;]
    paramjac!(J, u, p, t) = (J[1, 1] = -parameter_gain(t); J)
    u0 = [2.0]
    p = [2.0]
    tspan = (0.0, 1.0)

    f = ODEFunction{false}(field; analytic, jac, paramjac)
    f_inplace = ODEFunction{true}(field!; analytic, jac = jac!, paramjac = paramjac!)
    f_without_callbacks = ODEFunction{false}(field)
    f_inplace_without_callbacks = ODEFunction{true}(field!)
    rebuild = NonlinearFunction{false, SciMLBase.FullSpecialize}

    for (path, convert) in (
            ("direct", f -> NonlinearProblem(f, u0, p)),
            ("wrapped", f -> NonlinearProblem(ODEProblem(f, u0, tspan, p))),
        )
        @testset "$path" begin
            nl = convert(f).f
            @test nl(u0, p) == [0.0]
            @test nl([3.0], p) == [1.0]
            @test nl.analytic(u0, p) == [2.0]
            @test nl.jac(u0, p) == [1.0;;]
            @test nl.paramjac(u0, p) == [-1.0;;]
            @test ODEFunction(nl).paramjac(u0, p, first(tspan)) == [-1.0;;]

            rebuilt = rebuild(nl)
            @test rebuilt(u0, p) == [0.0]
            @test rebuilt.analytic(u0, p) == [2.0]
            @test rebuilt.jac(u0, p) == [1.0;;]
            @test rebuilt.paramjac(u0, p) == [-1.0;;]

            nl_inplace = convert(f_inplace).f
            du = similar(u0)
            nl_inplace(du, u0, p)
            @test du == [0.0]
            @test nl_inplace.analytic(u0, p) == [2.0]
            J = zeros(1, 1)
            @test nl_inplace.jac(J, u0, p) === nothing
            @test J == [1.0;;]
            J .= 0.0
            @test nl_inplace.paramjac(J, u0, p) === J
            @test J == [-1.0;;]
            J .= 0.0
            @test ODEFunction(nl_inplace).paramjac(J, u0, p, first(tspan)) === J
            @test J == [-1.0;;]

            nl_without_callbacks = convert(f_without_callbacks).f
            @test nl_without_callbacks(u0, p) == [0.0]
            @test nl_without_callbacks.analytic === nothing
            @test !SciMLBase.has_jac(nl_without_callbacks)
            @test !SciMLBase.has_paramjac(nl_without_callbacks)
            @test !SciMLBase.has_paramjac(ODEFunction(nl_without_callbacks))

            rebuilt_without_callbacks = rebuild(nl_without_callbacks)
            @test rebuilt_without_callbacks.analytic === nothing
            @test rebuilt_without_callbacks.jac === nothing
            @test rebuilt_without_callbacks.paramjac === nothing

            nl_inplace_without_callbacks = convert(f_inplace_without_callbacks).f
            nl_inplace_without_callbacks(du, [3.0], p)
            @test du == [1.0]
            @test nl_inplace_without_callbacks.analytic === nothing
            @test !SciMLBase.has_jac(nl_inplace_without_callbacks)
            @test !SciMLBase.has_paramjac(nl_inplace_without_callbacks)
            @test !SciMLBase.has_paramjac(ODEFunction(nl_inplace_without_callbacks))
        end
    end
end

@testset "Convert ODEProblem with kwargs to NonlinearProblem" begin
    function lorenz!(du, u, p, t)
        du[1] = p[1] * (u[2] - u[1])
        du[2] = u[1] * (p[2] - u[3]) - u[2]
        du[3] = u[1] * u[2] - p[3] * u[3]
    end
    u0 = [1.0; 0.0; 0.0]
    tspan = (0.0, 100.0)
    p = [10.0, 28.0, 8 / 3]
    prob = ODEProblem(lorenz!, u0, tspan, p; a = 1.0, b = 2.0)
    nlprob = NonlinearProblem(prob)
    @test nlprob.kwargs[:a] == prob.kwargs[:a]
    @test nlprob.kwargs[:b] == prob.kwargs[:b]
end

@testset "unwrapped_f preserves non-nothing fields for AutoSpecialize" begin
    analytic_fn = (u0, p, t) -> u0 .* exp(-t)
    jvp_fn = (Jv, u, p, t, v) -> nothing

    # AutoSpecialize with analytic + jvp should not error
    f = ODEFunction{true, SciMLBase.AutoSpecialize}(
        (du, u, p, t) -> (du .= -u);
        analytic = analytic_fn,
        jvp = jvp_fn
    )
    uf = SciMLBase.unwrapped_f(f)
    @test uf.analytic === analytic_fn
    @test uf.jvp === jvp_fn

    # AutoSpecialize with only analytic
    f2 = ODEFunction{true, SciMLBase.AutoSpecialize}(
        (du, u, p, t) -> (du .= -u);
        analytic = analytic_fn
    )
    uf2 = SciMLBase.unwrapped_f(f2)
    @test uf2.analytic === analytic_fn
    @test uf2.jvp === nothing

    # AutoSpecialize with no extra fields
    f3 = ODEFunction{true, SciMLBase.AutoSpecialize}(
        (du, u, p, t) -> (du .= -u)
    )
    uf3 = SciMLBase.unwrapped_f(f3)
    @test uf3.analytic === nothing
    @test uf3.jvp === nothing
end

@testset "Convert ODEProblem with kwargs to SteadyStateProblem" begin
    function lorenz!(du, u, p, t)
        du[1] = p[1] * (u[2] - u[1])
        du[2] = u[1] * (p[2] - u[3]) - u[2]
        du[3] = u[1] * u[2] - p[3] * u[3]
    end
    u0 = [1.0; 0.0; 0.0]
    tspan = (0.0, 100.0)
    p = [10.0, 28.0, 8 / 3]
    prob = ODEProblem(lorenz!, u0, tspan, p; a = 1.0, b = 2.0)
    sprob = SteadyStateProblem(prob)
    @test sprob.kwargs[:a] == prob.kwargs[:a]
    @test sprob.kwargs[:b] == prob.kwargs[:b]
end
