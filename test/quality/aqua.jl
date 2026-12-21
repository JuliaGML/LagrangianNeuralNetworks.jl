using Aqua
using LagrangianNeuralNetworks
using Test

# `Aqua.test_all` opens a `@testset` per check and none around them, so on its own the first failing
# check would end the file; the `@testset` here is that parent.
@testset "Aqua" begin
    Aqua.test_all(LagrangianNeuralNetworks)
end
