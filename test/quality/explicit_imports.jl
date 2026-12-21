using ExplicitImports
using LagrangianNeuralNetworks

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :AbstractExplicitLayer,  # AbstractNeuralNetworks
    :Architecture,           # AbstractNeuralNetworks
    :Initializer,            # AbstractNeuralNetworks
    :dim,                    # AbstractNeuralNetworks
    :derivative             # SymbolicNeuralNetworks
)
const NON_PUBLIC_QUALIFIED = (
    :dim,                    # AbstractNeuralNetworks
    :Jacobian               # SymbolicNeuralNetworks
)

test_explicit_imports(LagrangianNeuralNetworks;
    all_explicit_imports_are_public = (; ignore = NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED))
