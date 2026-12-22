"""
    OrdinaryDiffEqTuar

Solves ordinary differential equations with Tsitouras's 5th order Runge-Kutta method and adaptive
steps, as OrdinaryDiffEq.jl's `Tsit5()` does and with the same interface. Gradients pass through
`solve`, so it can be called in a `@model`.
"""
module OrdinaryDiffEqTuar

using StaticArrays: StaticArray

export ODEProblem, ODESolution, Tsit5, solve, remake

"""
    ODEProblem(f, u0, tspan, p)

The equation `du/dt = f(u, p, t)`, where `f` returns a new vector, from `u0` over
`tspan = (t0, t1)` with parameters `p`. For a few variables, give `u0` and return `f`'s result as
fixed-size vectors (`SA[...]`, from StaticArrays): it is much faster, in gradients above all.
For many variables, give an `f!(du, u, p, t)` that fills `du` instead: no vectors are allocated.
"""
ODEProblem(f, u0, tspan) = ODEProblem(f, u0, tspan, 0.0)
ODEProblem(f, u0, tspan, p) = (; f, u0, tspan, p)

"""
    remake(prob; u0, tspan, p)

The same problem with other starting values, times or parameters.
"""
remake(prob; f = prob.f, u0 = prob.u0, tspan = prob.tspan, p = prob.p) = (; f, u0, tspan, p)

"Tsitouras's 5(4) Runge-Kutta method."
struct Tsit5 end

"""
The solution at the times `t`. `sol.u[k]` is the state at `sol.t[k]`, `sol[i, k]` its `i`-th
variable, `sol[i, :]` that variable at every time and `Array(sol)` the whole, variables × times.
`sol.retcode` is `:Success`, or `:Unstable` if the step became too small to go on; the states not
reached are then `NaN`.
"""
struct ODESolution
    t::Vector{Float64}
    values::Matrix{Float64}
    finished::Bool
end
function Base.getproperty(s::ODESolution, name::Symbol)
    if name === :u
        v = getfield(s, :values)
        return [v[:, k] for k in 1:size(v, 2)]
    elseif name === :retcode
        return getfield(s, :finished) ? :Success : :Unstable
    end
    return getfield(s, name)
end
Base.getindex(s::ODESolution, i::Integer, k::Integer) = s.values[i, k]
Base.getindex(s::ODESolution, i::Integer, ::Colon) = s.values[i, :]
Base.getindex(s::ODESolution, ::Colon, k::Integer) = s.values[:, k]
Base.getindex(s::ODESolution, k::Integer) = s.values[:, k]
Base.length(s::ODESolution) = length(s.t)
Base.size(s::ODESolution) = size(s.values)
Base.Array(s::ODESolution) = s.values
Base.show(io::IO, s::ODESolution) = print(io, "ODESolution(", size(s.values, 1), " variables at ", length(s.t), " times, ", s.retcode, ")")

_state(u::StaticArray) = 1.0 .* u
_state(u) = [float(v) for v in u]

_times(at::Real, t0, t1) = [t0 + (k - 1) * at for k in 1:(floor(Int, (t1 - t0) / at + 1.0e-9) + 1)]
_times(at::AbstractVector, t0, t1) = [float(t) for t in at]

"""
    solve(prob, Tsit5(); saveat, reltol = 1e-3, abstol = 1e-6, dt, maxiters = 100_000)

Solve `prob` and return an [`ODESolution`](@ref) at the times `saveat`: a vector, or the time
between them. Without it, at every step the solver took. `dt` is the first step (by default
chosen from the equation).
"""
function solve(prob, alg = Tsit5(); saveat = nothing, reltol = 1.0e-3, abstol = 1.0e-6, dt = 0.0, maxiters = 100_000)
    t0, t1 = float(prob.tspan[1]), float(prob.tspan[2])
    u0 = _state(prob.u0)
    if saveat === nothing
        t, values, ok = _all_steps(prob.f, u0, prob.p, t0, t1, reltol, abstol, dt, maxiters)
        return ODESolution(t, values, ok)
    end
    times = _times(saveat, t0, t1)
    values = _solve_at(prob.f, u0, prob.p, t0, t1, times, reltol, abstol, dt, maxiters)
    return ODESolution(times, values, isfinite(values[1, length(times)]))
end

# Root mean square of the error relative to the tolerance
function _error_norm(e, u, v, reltol, abstol)
    s = 0.0
    for i in 1:length(e)
        s += (e[i] / (abstol + max(abs(u[i]), abs(v[i])) * reltol))^2
    end
    return sqrt(s / length(e))
end

# The first step (Hairer, Nørsett and Wanner 1993, II.4)
function _first_step(f, u, p, t, k1, reltol, abstol, span)
    d0 = _error_norm(u, u, u, reltol, abstol)
    d1 = _error_norm(k1, u, u, reltol, abstol)
    h0 = d0 < 1.0e-5 || d1 < 1.0e-5 ? 1.0e-6 : 0.01 * d0 / d1
    h0 = min(h0, span)
    k2 = f(u .+ h0 .* k1, p, t + h0)
    d2 = _error_norm(k2 .- k1, u, u, reltol, abstol) / h0
    m = max(d1, d2)
    h1 = m <= 1.0e-15 ? max(1.0e-6, h0 * 1.0e-3) : (0.01 / m)^(1 / 5)
    return min(100 * h0, h1, span)
end

# The state a fraction θ through a step of length h from u (4th order)
function _between(θ, h, u, k1, k2, k3, k4, k5, k6, k7)
    b1 = θ * (1.0 + θ * (-2.763706197274826 + θ * (2.9132554618219126 - θ * 1.0530884977290216)))
    b2 = θ^2 * (0.13169999999999998 + θ * (-0.2234 + θ * 0.1017))
    b3 = θ^2 * (3.9302962368947516 + θ * (-5.941033872131505 + θ * 2.490627285651253))
    b4 = θ^2 * (-12.411077166933676 + θ * (30.33818863028232 - θ * 16.548102889244902))
    b5 = θ^2 * (37.50931341651104 + θ * (-88.1789048947664 + θ * 47.37952196281928))
    b6 = θ^2 * (-27.896526289197286 + θ * (65.09189467479366 - θ * 34.87065786149661))
    b7 = θ^2 * (1.5 + θ * (-4.0 + θ * 2.5))
    return u .+ h .* (b1 .* k1 .+ b2 .* k2 .+ b3 .* k3 .+ b4 .* k4 .+ b5 .* k5 .+ b6 .* k6 .+ b7 .* k7)
end

# What multiplies the step length, given the error of this step and of the last accepted one
function _step_factor(err, last)
    q = exp(0.14 * log(err) - 0.08 * log(last)) / 0.9
    return 1 / clamp(q, 0.1, 5.0)
end

function _at_times(f, u0, p, t0, t1, times, reltol, abstol, dt, maxiters)
    d = length(u0)
    n = length(times)
    out = fill(NaN, d, n)
    next = 1
    while next <= n && times[next] <= t0
        for i in 1:d
            out[i, next] = u0[i]
        end
        next += 1
    end
    u = u0
    t = t0
    k1 = f(u, p, t)
    h = dt > 0 ? dt : _first_step(f, u, p, t, k1, reltol, abstol, t1 - t0)
    last = 1.0e-4
    iter = 0
    going = next <= n
    while going
        iter += 1
        h = min(h, t1 - t)
        k2 = f(u .+ h .* (0.161 .* k1), p, t + 0.161 * h)
        k3 = f(u .+ h .* (-0.008480655492356989 .* k1 .+ 0.335480655492357 .* k2), p, t + 0.327 * h)
        k4 = f(u .+ h .* (2.8971530571054935 .* k1 .- 6.359448489975075 .* k2 .+ 4.3622954328695815 .* k3), p, t + 0.9 * h)
        k5 = f(u .+ h .* (5.325864828439257 .* k1 .- 11.748883564062828 .* k2 .+ 7.4955393428898365 .* k3 .- 0.09249506636175525 .* k4), p, t + 0.9800255409045097 * h)
        k6 = f(u .+ h .* (5.86145544294642 .* k1 .- 12.92096931784711 .* k2 .+ 8.159367898576159 .* k3 .- 0.071584973281401 .* k4 .- 0.028269050394068383 .* k5), p, t + h)
        v = u .+ h .* (0.09646076681806523 .* k1 .+ 0.01 .* k2 .+ 0.4798896504144996 .* k3 .+ 1.379008574103742 .* k4 .- 3.290069515436081 .* k5 .+ 2.324710524099774 .* k6)
        k7 = f(v, p, t + h)
        e = h .* (-0.00178001105222577714 .* k1 .- 0.0008164344596567469 .* k2 .+ 0.007880878010261995 .* k3 .- 0.1447110071732629 .* k4 .+ 0.5823571654525552 .* k5 .- 0.45808210592918697 .* k6 .+ 0.015151515151515152 .* k7)
        err = _error_norm(e, u, v, reltol, abstol)
        if err <= 1.0
            stop = t + h >= t1 - 1.0e-12 * abs(t1) ? t1 : t + h
            while next <= n && times[next] <= stop
                w = _between((times[next] - t) / h, h, u, k1, k2, k3, k4, k5, k6, k7)
                for i in 1:d
                    out[i, next] = w[i]
                end
                next += 1
            end
            u = v
            k1 = k7
            t = t + h
            err = max(err, 1.0e-10)
            h = h * _step_factor(err, last)
            last = max(err, 1.0e-4)
            going = next <= n && stop < t1
        elseif isfinite(err)
            h = h * min(1.0, _step_factor(err, last))
        else
            h = h * 0.2
        end
        if iter >= maxiters || h < 1.0e-14 * max(1.0, abs(t))
            going = false
        end
    end
    return out
end

# `f!(du, u, p, t)` or `f(u, p, t)`? (`applicable` is written in the branch itself, where the
# compiler knows its answer and leaves the other branch out; fixed-size vectors are never filled)
function _solve_at(f, u0, p, t0, t1, times, reltol, abstol, dt, maxiters)
    if applicable(f, u0, u0, p, t0)
        return _at_times_inplace(f, u0, p, t0, t1, times, reltol, abstol, dt, maxiters)
    end
    return _at_times(f, u0, p, t0, t1, times, reltol, abstol, dt, maxiters)
end
function _solve_at(f, u0::StaticArray, p, t0, t1, times, reltol, abstol, dt, maxiters)
    return _at_times(f, u0, p, t0, t1, times, reltol, abstol, dt, maxiters)
end

function _starting_step(f, u, p, t, reltol, abstol, span)
    if applicable(f, u, u, p, t)
        return _first_step_inplace(f, u, p, t, reltol, abstol, span)
    end
    return _first_step(f, u, p, t, f(u, p, t), reltol, abstol, span)
end
function _starting_step(f, u::StaticArray, p, t, reltol, abstol, span)
    return _first_step(f, u, p, t, f(u, p, t), reltol, abstol, span)
end

function _first_step_inplace(f!, u, p, t, reltol, abstol, span)
    g = (u, p, t) -> (du = zeros(length(u)); f!(du, u, p, t); du)
    return _first_step(g, u, p, t, g(u, p, t), reltol, abstol, span)
end

# `_at_times` for `f!(du, u, p, t)`: the same steps, in vectors used over and over
function _at_times_inplace(f!, u0, p, t0, t1, times, reltol, abstol, dt, maxiters)
    d = length(u0)
    n = length(times)
    out = fill(NaN, d, n)
    next = 1
    while next <= n && times[next] <= t0
        for i in 1:d
            out[i, next] = u0[i]
        end
        next += 1
    end
    u = [x for x in u0]
    w, v, k1, k2, k3, k4, k5, k6, k7 = zeros(d), zeros(d), zeros(d), zeros(d), zeros(d), zeros(d), zeros(d), zeros(d), zeros(d)
    t = t0
    h = dt > 0 ? dt : _first_step_inplace(f!, u, p, t, reltol, abstol, t1 - t0)
    f!(k1, u, p, t)
    last = 1.0e-4
    iter = 0
    going = next <= n
    while going
        iter += 1
        h = min(h, t1 - t)
        for i in 1:d
            w[i] = u[i] + h * (0.161 * k1[i])
        end
        f!(k2, w, p, t + 0.161 * h)
        for i in 1:d
            w[i] = u[i] + h * (-0.008480655492356989 * k1[i] + 0.335480655492357 * k2[i])
        end
        f!(k3, w, p, t + 0.327 * h)
        for i in 1:d
            w[i] = u[i] + h * (2.8971530571054935 * k1[i] - 6.359448489975075 * k2[i] + 4.3622954328695815 * k3[i])
        end
        f!(k4, w, p, t + 0.9 * h)
        for i in 1:d
            w[i] = u[i] + h * (5.325864828439257 * k1[i] - 11.748883564062828 * k2[i] + 7.4955393428898365 * k3[i] - 0.09249506636175525 * k4[i])
        end
        f!(k5, w, p, t + 0.9800255409045097 * h)
        for i in 1:d
            w[i] = u[i] + h * (5.86145544294642 * k1[i] - 12.92096931784711 * k2[i] + 8.159367898576159 * k3[i] - 0.071584973281401 * k4[i] - 0.028269050394068383 * k5[i])
        end
        f!(k6, w, p, t + h)
        for i in 1:d
            v[i] = u[i] + h * (0.09646076681806523 * k1[i] + 0.01 * k2[i] + 0.4798896504144996 * k3[i] + 1.379008574103742 * k4[i] - 3.290069515436081 * k5[i] + 2.324710524099774 * k6[i])
        end
        f!(k7, v, p, t + h)
        s = 0.0
        for i in 1:d
            e = h * (-0.00178001105222577714 * k1[i] - 0.0008164344596567469 * k2[i] + 0.007880878010261995 * k3[i] - 0.1447110071732629 * k4[i] + 0.5823571654525552 * k5[i] - 0.45808210592918697 * k6[i] + 0.015151515151515152 * k7[i])
            s += (e / (abstol + max(abs(u[i]), abs(v[i])) * reltol))^2
        end
        err = sqrt(s / d)
        if err <= 1.0
            stop = t + h >= t1 - 1.0e-12 * abs(t1) ? t1 : t + h
            while next <= n && times[next] <= stop
                at = _between((times[next] - t) / h, h, u, k1, k2, k3, k4, k5, k6, k7)
                for i in 1:d
                    out[i, next] = at[i]
                end
                next += 1
            end
            for i in 1:d
                u[i] = v[i]
                k1[i] = k7[i]
            end
            t = t + h
            err = max(err, 1.0e-10)
            h = h * _step_factor(err, last)
            last = max(err, 1.0e-4)
            going = next <= n && stop < t1
        elseif isfinite(err)
            h = h * min(1.0, _step_factor(err, last))
        else
            h = h * 0.2
        end
        if iter >= maxiters || h < 1.0e-14 * max(1.0, abs(t))
            going = false
        end
    end
    return out
end

_like(u0::StaticArray, u) = typeof(u0)(u...)
_like(u0, u) = u
function _all_steps(f, u0, p, t0, t1, reltol, abstol, dt, maxiters)
    times, states = [t0], [[v for v in u0]]
    h = dt > 0 ? dt : _starting_step(f, u0, p, t0, reltol, abstol, t1 - t0)
    # one step at a time: from the last state to the next the solver accepts
    while times[end] < t1 && length(times) < maxiters
        t = times[end]
        step = min(h, t1 - t)
        last = NaN
        for _ in 1:60
            y = _solve_at(f, _like(u0, states[end]), p, t, t + step, [t + step], reltol, abstol, step, 1)
            last = y[1, 1]
            isfinite(last) && (push!(times, t + step); push!(states, y[:, 1]); break)
            step /= 2
        end
        isfinite(last) || return times, reduce(hcat, states), false
        h = 1.5 * step
    end
    return times, reduce(hcat, states), times[end] >= t1
end

end
