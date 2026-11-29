using CommonSolve: step!
using Test, SciMLBase
import SymbolicIndexingInterface

struct DummySolution
    retcode::SciMLBase.ReturnCode.T
end

SciMLBase.solution_new_retcode(::DummySolution, code) = DummySolution(code)

mutable struct DummyIntegrator{Alg, IIP, U, T, Opts} <: SciMLBase.DEIntegrator{Alg, IIP, U, T}
    uprev::U
    tprev::T
    u::U
    t::T
    dt::T
    tdir::Any
    opts::Opts
    iter::Int
    p::Nothing
    sol::DummySolution
    discontinuity::Bool
    step_failed::Bool
    postamble_calls::Int

    function DummyIntegrator()
        opts = (;
            maxiters = 10, force_dtmin = false, adaptive = true, dtmin = 0.5,
            tstops = Float64[], unstable_check = Returns(false),
        )
        return new{Bool, Bool, Vector{Float64}, Float64, typeof(opts)}(
            [0.0], 0, [0.0], 0, 1, 1, opts, 0, nothing,
            DummySolution(ReturnCode.Default), false, false, 0
        )
    end
end

function SciMLBase.add_tstop!(integrator::DummyIntegrator, t)
    integrator.tdir * (t - integrator.t) < 0 &&
        error("Tried to add a tstop that is behind the current time. This is strictly forbidden")
    return push!(integrator.opts.tstops, t)
end

function SciMLBase.step!(integrator::DummyIntegrator)
    t_next = integrator.t + integrator.dt
    tstops = integrator.opts.tstops
    if !isempty(tstops) && first(tstops) < t_next
        t_next = first(tstops)
    end
    integrator.uprev .= integrator.u
    integrator.u[1] += 2 * (t_next - integrator.t)
    integrator.tprev = integrator.t
    return integrator.t = t_next
end

function step_dt!(integrator, args...)
    t = integrator.t
    step!(integrator, args...)
    return integrator.t - t
end

function SciMLBase.done(integrator::DummyIntegrator)
    return integrator.t > 10
end

function SciMLBase.set_t!(integrator::DummyIntegrator, t)
    integrator.t = t
    return nothing
end

function SciMLBase.set_u!(integrator::DummyIntegrator, u)
    integrator.u .= u
    return nothing
end

function SciMLBase.derivative_discontinuity!(integrator::DummyIntegrator, discontinuity)
    integrator.discontinuity = discontinuity
    return nothing
end

SciMLBase.last_step_failed(integrator::DummyIntegrator) = integrator.step_failed
function SciMLBase.postamble!(integrator::DummyIntegrator)
    integrator.postamble_calls += 1
    return nothing
end

integrator = DummyIntegrator()
@test step_dt!(integrator, 1.5) == 2
@test step_dt!(integrator, 1.5, true) == 1.5
@test_throws ErrorException step!(integrator, -1)

SciMLBase.set_ut!(integrator, [3.0], 2.0)
@test integrator.u == [3.0]
@test integrator.t == 2.0

integrator.discontinuity = false
SymbolicIndexingInterface.finalize_parameters_hook!(integrator, :p)
@test integrator.discontinuity

@testset "Integrator error checks" begin
    @testset "Success updates the return code without finalizing" begin
        integrator = DummyIntegrator()
        @test integrator.sol.retcode == ReturnCode.Default
        @test check_error(integrator) == ReturnCode.Success
        @test integrator.sol.retcode == ReturnCode.Default
        @test SciMLBase.check_error!(integrator) == ReturnCode.Success
        @test integrator.sol.retcode == ReturnCode.Success
        @test integrator.postamble_calls == 0
    end

    @testset "Iteration limit" begin
        integrator = DummyIntegrator()
        integrator.iter = integrator.opts.maxiters + 1
        @test check_error(integrator) == ReturnCode.MaxIters
        @test integrator.sol.retcode == ReturnCode.Default

        integrator.sol = DummySolution(ReturnCode.MaxIters)
        integrator.dt = NaN
        @test check_error(integrator) == ReturnCode.MaxIters
        @test integrator.sol.retcode == ReturnCode.MaxIters
    end

    @testset "NaN step size" begin
        integrator = DummyIntegrator()
        integrator.dt = NaN
        @test check_error(integrator) == ReturnCode.DtNaN
        @test integrator.sol.retcode == ReturnCode.Default
    end

    @testset "Accepted minimum-size step to a stop" begin
        integrator = DummyIntegrator()
        integrator.dt = integrator.opts.dtmin
        SciMLBase.add_tstop!(integrator, integrator.t + integrator.dt)
        @test check_error(integrator) == ReturnCode.Success
    end

    @testset "Failed step updates the return code and finalizes once" begin
        integrator = DummyIntegrator()
        integrator.step_failed = true
        @test SciMLBase.check_error!(integrator) == ReturnCode.ConvergenceFailure
        @test integrator.sol.retcode == ReturnCode.ConvergenceFailure
        @test integrator.postamble_calls == 1
    end

    let
        integrator = DummyIntegrator()
        @test 0 == @allocated SciMLBase.check_error!(integrator)
    end
end
