# OrdinaryDiffEqTuar

Solves ordinary differential equations in [Tuar](https://github.com/EvoArt/Tuar). It has the one method most problems need, Tsitouras's 5th order Runge-Kutta method with adaptive steps, behind the same interface as [OrdinaryDiffEq.jl](https://github.com/SciML/OrdinaryDiffEq.jl).

```julia
using OrdinaryDiffEqTuar, StaticArrays

lotka_volterra(u, p, t) = SA[u[1] * (p[1] - p[2] * u[2]), u[2] * (p[3] * u[1] - p[4])]
problem = ODEProblem(lotka_volterra, SA[30.0, 4.0], (0.0, 20.0), [0.5, 0.05, 0.025, 0.5])
solution = solve(problem, Tsit5(); saveat = 0.1)
solution[1, :]          # the first variable at every time
```

Gradients pass through `solve`, so it can be called in a `@model`. Use fixed-size vectors (`SA[...]`) for small systems, as here: the gradient is over 100 times faster than with ordinary ones.

`f(u, p, t)` returns a new vector. For larger systems, `f!(du, u, p, t)` fills `du` instead, which avoids allocating and is over twice as fast with 40 variables. Stiff solvers, events and mass matrices are not here.

The coefficients, interpolation and step size control are those of OrdinaryDiffEq.jl, whose licence is in `LICENSE`. The tests compare the two.
