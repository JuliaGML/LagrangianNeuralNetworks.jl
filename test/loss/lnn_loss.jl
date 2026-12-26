using LagrangianNeuralNetworks
using LagrangianNeuralNetworks: _euler_lagrange_acceleration, lagrangian_acceleration
using GeometricMachineLearning: CPU
using AbstractNeuralNetworks: NeuralNetwork, params
using Test
import Random

include("../helpers/eltypes.jl")

@doc raw"""
The Euler–Lagrange solve must give the pendulum's acceleration from the pendulum's Lagrangian.

For ``L(q, \dot{q}) = \tfrac{m}{2}\dot{q}^2 + \cos q`` the gradient with respect to the input
``(q, \dot{q})`` is ``(-\sin q, m\dot{q})`` and the Hessian is ``\mathrm{diag}(-\cos q, m)``, so the
Euler–Lagrange equation ``m\ddot{q} = -\sin q`` gives ``\ddot{q} = -\sin q / m``. A network cannot
represent this Lagrangian exactly, so the closed-form derivatives go to the solve directly.

``m = 1`` alone does not see a mass block that is not inverted; ``m = 2`` does. A flipped sign of
``\nabla_qL`` fails at both.
"""
function pendulum_lagrangian_derivatives(q::T, q̇::T, m::T) where {T <: Real}
    g = [-sin(q), m * q̇]
    H = [-cos(q) zero(T); zero(T) m]
    g, H
end

@testset "pendulum: q̈ = -sin q / m ($T, m = $m)" for T in REAL_ELTYPES, m in (1, 2)

    for q in range(-T(3), T(3); length = 7), q̇ in (-one(T), T(0.5), T(2))

        g, H = pendulum_lagrangian_derivatives(q, q̇, T(m))
        acceleration = _euler_lagrange_acceleration(H, g, [q̇])
        @test eltype(acceleration) === T
        @test abs(only(acceleration) - (-sin(q) / m)) ≤ 10 * eps(T)
    end
end

@testset "LNNLoss rejects an input of the wrong row count" begin
    Random.seed!(23)
    arch = LagrangianNeuralNetwork(2; width = 4, nhidden = 1)
    loss = LNNLoss(arch)
    reg_loss = RegularisedLoss(loss, 1 => VelocityHessianRegulariser(arch))
    for T in REAL_ELTYPES
        ps = params(NeuralNetwork(arch, CPU(), T))
        @test_throws r"^DimensionMismatch: the input has 3 rows, and the network takes 2" loss(
            ps, ones(T, 3, 4), ones(T, 1, 4))
        @test_throws r"^DimensionMismatch: the input has 3 rows, and the network takes 2" loss(
            ps, ones(T, 3), ones(T, 1))
        @test_throws r"^DimensionMismatch: the input has 3 rows, and the network takes 2" loss(
            ps, ones(T, 3, 2, 4), ones(T, 1, 2, 4))
        @test_throws r"^DimensionMismatch: the input has 3 rows, and the network takes 2" reg_loss(
            ps, ones(T, 3, 4), ones(T, 1, 4))
    end
end

@testset "LNNLoss rejects an odd input dimension" begin
    for d in (1, 3)
        arch = LagrangianNeuralNetwork(d; width = 4, nhidden = 1)
        msg = Regex("^ArgumentError: lagrangian_acceleration: the architecture takes $d inputs, and the input \\[q; q̇\\] has an even number of rows")
        @test_throws msg lagrangian_acceleration(arch)
        @test_throws msg LNNLoss(arch)
    end
end

@testset "LNNLoss requires a LagrangianArchitecture" begin
    @test_throws r"^MethodError: no method matching (?:LagrangianNeuralNetworks\.)?LNNLoss" LNNLoss(DiscreteLagrangianNetwork(
        1; width = 4))
    @test_throws r"^MethodError: no method matching (?:LagrangianNeuralNetworks\.)?LNNLoss" LNNLoss(identity)
    @test_throws r"^MethodError: no method matching (?:LagrangianNeuralNetworks\.)?LNNLoss" LNNLoss{typeof(identity)}(identity)
end
