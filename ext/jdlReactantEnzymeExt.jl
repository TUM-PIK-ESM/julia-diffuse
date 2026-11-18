module jdlReactantEnzymeExt

using jdl
using Reactant
using Enzyme

function reactant_enzyme_gradient(f::F, x) where {F}
    rx = Reactant.to_rarray(x)
    g = a -> Enzyme.gradient(Reverse, Const(f), a)[1]
    compiled = Reactant.@compile g(rx)
    return Array(compiled(rx))
end

end