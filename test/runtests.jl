using OrdinaryDiffEqTuar, StaticArrays, Test

lv(u, p, t) = [u[1] * (p[1] - p[2] * u[2]), u[2] * (p[3] * u[1] - p[4])]

@testset "OrdinaryDiffEqTuar" begin
    # exact solutions
    decay = ODEProblem((u, p, t) -> -p[1] .* u, [2.0], (0.0, 3.0), [0.7])
    s = solve(decay, Tsit5(); saveat = 0.5, reltol = 1e-10, abstol = 1e-12)
    @test s.t == 0:0.5:3
    @test maximum(abs.(s[1, :] .- 2 .* exp.(-0.7 .* s.t))) < 1e-9
    circle = ODEProblem((u, p, t) -> [u[2], -u[1]], [0.0, 1.0], (0.0, 10.0))
    s = solve(circle, Tsit5(); saveat = [1.0, 2.5, 10.0], reltol = 1e-10, abstol = 1e-12)
    @test maximum(abs.(s[1, :] .- sin.(s.t))) < 1e-8
    # an equation in t alone
    s = solve(ODEProblem((u, p, t) -> [3t^2], [1.0], (0.0, 2.0)), Tsit5(); saveat = 1.0)
    @test s[1, 3] ≈ 9 atol = 1e-6
    # the error follows the tolerance
    err(tol) = (s = solve(circle, Tsit5(); saveat = 10.0, reltol = tol, abstol = tol); abs(s[1, 2] - sin(10)))
    @test err(1e-9) < 1e-7 && err(1e-4) > err(1e-9)
    # Lotka-Volterra, from OrdinaryDiffEq.jl at reltol = abstol = 1e-12
    p = [0.55, 0.028, 0.024, 0.8]
    s = solve(ODEProblem(lv, [30.0, 4.0], (0.0, 20.0), p), Tsit5(); saveat = 5.0, reltol = 1e-10, abstol = 1e-10)
    reference = [30.0 18.58483947231745 23.439797944765367 31.86407872375568 18.489301086274267;
                 4.0 49.52995160455057 4.387077917422649 55.943279782455726 5.203177252234013]
    @test Array(s) ≈ reference rtol = 1e-8
    @test s.retcode === :Success && length(s.u) == 5 && s.u[2] == s[:, 2] == s[2]
    # every step
    s = solve(ODEProblem(lv, [30.0, 4.0], (0.0, 20.0), p), Tsit5())
    @test s.t[1] == 0 && s.t[end] == 20 && issorted(s.t)
    # a solution that blows up at t = 1
    s = solve(ODEProblem((u, p, t) -> u .^ 2, [1.0], (0.0, 2.0)), Tsit5(); saveat = 0.5)
    @test s.retcode === :Unstable
    @test s[1, 2] ≈ 2 rtol = 1e-3
    # gradients
    loss(θ) = (s = solve(ODEProblem(lv, θ[5:6], (0.0, 20.0), θ[1:4]), Tsit5(); saveat = 1.0, reltol = 1e-8, abstol = 1e-8);
               sum(abs2(log(s[1, k]) - 3) + s[2, k] for k in 1:21))
    θ = vcat(p, [30.0, 4.0])
    g = gradient(loss, θ)
    fd = [(loss(θ .+ 1e-6 .* (1:6 .== i) .* θ[i]) - loss(θ .- 1e-6 .* (1:6 .== i) .* θ[i])) / (2e-6 * θ[i]) for i in 1:6]
    @test g ≈ fd rtol = 1e-4
    # fixed-size vectors: the same answers
    slv(u, p, t) = SA[u[1] * (p[1] - p[2] * u[2]), u[2] * (p[3] * u[1] - p[4])]
    prob = ODEProblem(slv, SA[30.0, 4.0], (0.0, 20.0), p)
    @test Array(solve(prob, Tsit5(); saveat = 5.0, reltol = 1e-10, abstol = 1e-10)) ≈ reference rtol = 1e-8
    @test solve(prob, Tsit5()).t[end] == 20
    sloss(θ) = (s = solve(ODEProblem(slv, SA[θ[5], θ[6]], (0.0, 20.0), θ[1:4]), Tsit5(); saveat = 1.0, reltol = 1e-8, abstol = 1e-8);
                sum(abs2(log(s[1, k]) - 3) + s[2, k] for k in 1:21))
    @test gradient(sloss, θ) ≈ g rtol = 1e-8
    # `f!(du, u, p, t)`: the same answers, gradients included
    function lv!(du, u, p, t)
        du[1] = u[1] * (p[1] - p[2] * u[2])
        du[2] = u[2] * (p[3] * u[1] - p[4])
        nothing
    end
    prob = ODEProblem(lv!, [30.0, 4.0], (0.0, 20.0), p)
    @test Array(solve(prob, Tsit5(); saveat = 5.0, reltol = 1e-10, abstol = 1e-10)) ≈ reference rtol = 1e-8
    @test solve(prob, Tsit5()).t == solve(ODEProblem(lv, [30.0, 4.0], (0.0, 20.0), p), Tsit5()).t
    anonymous = ODEProblem((du, u, p, t) -> (du[1] = -p * u[1]; nothing), [2.0], (0.0, 1.0), 3.0)
    @test solve(anonymous, Tsit5(); saveat = 0.5, reltol = 1e-9, abstol = 1e-9)[1, 3] ≈ 2exp(-3) rtol = 1e-7
    iloss(θ) = (s = solve(ODEProblem(lv!, θ[5:6], (0.0, 20.0), θ[1:4]), Tsit5(); saveat = 1.0, reltol = 1e-8, abstol = 1e-8);
                sum(abs2(log(s[1, k]) - 3) + s[2, k] for k in 1:21))
    @test gradient(iloss, θ) ≈ g rtol = 1e-8
end
