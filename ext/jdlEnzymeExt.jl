module jdlEnzymeExt

using jdl
using Enzyme

enzyme_gradient(f::F, x) where {F} = Enzyme.gradient(Reverse, Const(f), x)[1]

end