module jdlLuxExt

using jdl
using Lux

# D75, D84: test mode once at construction; state held constant.
function jdl.LuxNetwork(model::Lux.AbstractLuxLayer, st)
    st_test = Lux.testmode(st)
    return LuxNetwork{typeof(model), typeof(st_test)}(model, st_test)
end

# The network contract f(x, t, c, θ) (D4a, D75); the returned state is discarded.
(n::LuxNetwork{<:Lux.AbstractLuxLayer})(x, t, c, θ) = first(n.model((x, t, c), θ, n.st))

end