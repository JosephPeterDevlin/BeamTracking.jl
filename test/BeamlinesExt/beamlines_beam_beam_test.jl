# Weak-strong beam-beam interaction (BeamBeamKick, src/kernels/beam_beam.jl)
using Random
using LinearAlgebra: eigen, diag

# In place of random numbers: only the k-th radiation kick acts, with the energy change dpz. Stores
# the number of kicks and the standard deviation of the k-th
mutable struct SinglePhoton <: KernelAbstractions.Backend
  const k::Int
  const dpz::Float64
  n::Int
  sigma::Float64
end
function BeamTracking.gaussian_random(b::SinglePhoton, sigma1::Float64, sigma2::Float64)
  b.n += 1
  b.n == b.k || return 0.0, 0.0
  b.sigma = sigma1
  return b.dpz, 0.0
end

@testset "Beam-beam" begin
  proton = Species("proton")
  electron = Species("electron")
  R(species, E) = Beamlines.E_to_R(species, E)

  # Low energy, large angles and a strong beam with a large hourglass effect, so that every term
  # (mass, angles, solenoid, energy change) is far above the errors
  # Covariance matrix of (x, dx/ds, y, dy/ds) of the strong beam in the coordinates of the element
  # (s of the tracked beam), and in its own (turned by pi about y), which covariance_strong is in
  twiss(sigma, beta, alpha) = sigma^2*[1 -alpha/beta; -alpha/beta (1 + alpha^2)/beta^2]
  covariance(; sigma_x=2e-3, sigma_y=1e-3, beta_x=0.2, beta_y=0.1, alpha_x=0.3, alpha_y=-0.2) =
    [twiss(sigma_x, beta_x, alpha_x) zeros(2, 2); zeros(2, 2) twiss(sigma_y, beta_y, alpha_y)]
  turn = [-1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 -1]
  strong_beam(cov) = (; species_strong=electron, n_particles_strong=2e13, sigma_z_strong=0.05,
                      E_strong=1e9, covariance_strong=turn*cov*turn')
  strong = strong_beam(covariance())
  # One with transverse coupling, tilted by ~30 degrees at s = 0 and changing its tilt along s
  # (a symplectic matrix: rotations by different angles of x, y and of the phase space planes)
  mix(a, b) = (c = cos(a); s = sin(a); L = [1 0 0 b; 0 1 0 0; 0 b 1 0; 0 0 0 1];
               L*kron([c -s; s c], [1 0; 0 1]))
  coupled = strong_beam((M = mix(0.5, 0.03); M*covariance()*M'))

  v0 = [ 1e-3  0.02 -5e-4 -0.01  0.0   0.0;
        -2e-3  0.01  1e-3  0.03  0.01  0.05;
         3e-3 -0.03 -2e-3  0.02 -0.02 -0.04]

  function track_bb(v, ele; species=proton, E=3e9, spin=false, T=Float64, kwargs...)
    q = spin ? repeat(T[1 0 0 0], size(v, 1)) : nothing
    b = Bunch(T.(v), q; species, p_over_q_ref=R(species, E))
    track!(b, ele; notify=false, kwargs...)
    return b
  end

  # Independent reference: the Lorentz force, T-BMT, and radiation reaction equations in the lab
  # frame (x, y, s, p, S) with c = 1, integrated with RK4 in ζ = (s + t)/2 through the strong beam
  # and without it from and to s = 0 (the element is thin). The strong beam's covariance matrix is
  # transported by the linear motion of its particles (x, x', y, y') in the solenoid
  function reference(v, p; species, E, Ksol=0.0, rad=false, n=4000, mass_scale=1, k_scale=1,
                     solenoid_rad=true, turn=turn)
    mc2 = massof(species)
    a = gyromagnetic_anomaly(species)
    P0 = sqrt(E^2 - mc2^2)
    m = mc2/P0*mass_scale
    EPS_0 = BeamTracking.EPS_0
    coeff = p.n_particles_strong*chargeof(p.species_strong)*chargeof(species)/(4pi*EPS_0*P0)
    C = rad ? 2/3*chargeof(species)^2/(4pi*EPS_0*mc2)*(E/mc2)^3 : 0.0
    # x'' = k*y', y'' = -k*x' with k = q*Bs/ps of the strong particles, ps < 0
    E_s = p.E_strong
    k = k_scale*(isfinite(E_s) ? -Ksol*R(species, E)/R(p.species_strong, E_s) : 0.0)
    A = SA[0 1 0 0; 0 0 0 k; 0 0 0 1; 0 -k 0 0]
    # The covariance is that of the canonical momenta x' - k*y/2, y' + k*x/2 at s = 0
    cov = turn*p.covariance_strong*turn'
    can = SA[1 0 0 0; 0 1 k/2 0; 0 0 1 0; -k/2 0 0 1]
    S0 = can*SMatrix{4,4}(cov)*can'
    # Gradient, and the s derivative Σ_ij'*U_ij/2, from the principal axes of the covariance
    function strong_field(x, y, s)
      M = exp(A*s)
      S = M*S0*M'
      dS = A*S + S*A'
      th = atan(2S[1,3], S[1,1] - S[3,3])/2
      c, sn = cos(th), sin(th)
      Rot = SA[c sn; -sn c]
      Sp = Rot*SA[S[1,1] S[1,3]; S[1,3] S[3,3]]*Rot'
      X = Rot*SA[x, y]
      U1, U2, U11, U22 = BeamTracking.gaussian_beam_derivatives(X[1], X[2], Sp[1,1], Sp[2,2])
      d = 1e-6
      U12 = (BeamTracking.gaussian_beam_derivatives(X[1], X[2] + d, Sp[1,1], Sp[2,2])[1] -
             BeamTracking.gaussian_beam_derivatives(X[1], X[2] - d, Sp[1,1], Sp[2,2])[1])/2d
      H = Rot'*SA[U11 U12; U12 U22]*Rot
      G = Rot'*SA[U1, U2]
      return G[1], G[2], (dS[1,1]*H[1,1] + 2dS[1,3]*H[1,2] + dS[3,3]*H[2,2])/2
    end
    dot3(a, b) = a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
    cross3(a, b) = SA[a[2]*b[3]-a[3]*b[2], a[3]*b[1]-a[1]*b[3], a[1]*b[2]-a[2]*b[1]]
    # d/dt of (x, y, s, p, S, t)
    function rhs(u, beam)
      r, pv, S, t = u[SA[1,2,3]], u[SA[4,5,6]], u[SA[7,8,9]], u[10]
      En = sqrt(dot3(pv, pv) + m^2)
      beta = pv/En
      gamma = En/m
      e = SA[0.0, 0.0, 0.0]
      b_sol = SA[0.0, 0.0, Ksol]
      b_beam = SA[0.0, 0.0, 0.0]
      if beam
        Ux, Uy, Us = strong_field(r[1], r[2], r[3])
        sz = p.sigma_z_strong
        lambda = coeff*exp(-(r[3] + t)^2/(2sz^2))/(sqrt(2pi)*sz)
        e = -lambda*SA[Ux, Uy, Us]
        b_beam = lambda*SA[-Uy, Ux, 0.0]
      end
      b = b_sol + b_beam
      force = e + cross3(beta, b)
      if rad
        phat = pv/sqrt(dot3(pv, pv))
        F = e - dot3(e, phat)*phat + cross3(phat, b)
        G = cross3(phat, b_sol)
        force -= C*dot3(pv, pv)*(dot3(F, F) - (solenoid_rad ? 0 : dot3(G, G)))*beta
      end
      om = -((a + 1/gamma)*b - a*gamma/(gamma + 1)*dot3(beta, b)*beta -
             (a + 1/(gamma + 1))*cross3(beta, e))/m
      return vcat(beta, force, cross3(om, S), SA[1.0])
    end
    f_zeta(u, beam) = (d = rhs(u, beam); d/((d[3] + 1)/2))
    f_s(u, beam) = (d = rhs(u, beam); d/d[3])
    function rk4(f, u, L, n, beam)
      h = L/n
      for _ in 1:n
        k1 = f(u, beam); k2 = f(u + h/2*k1, beam); k3 = f(u + h/2*k2, beam); k4 = f(u + h*k3, beam)
        u += h/6*(k1 + 2k2 + 2k3 + k4)
      end
      return u
    end
    x, px, y, py, z, pz = v
    pxk, pyk = px + Ksol*y/2, py - Ksol*x/2
    beta0 = (1 + pz)/sqrt((1 + pz)^2 + m^2)
    out = map((SA[1.0,0,0], SA[0,1.0,0], SA[0,0,1.0])) do S
      u = SA[x, y, 0.0, pxk, pyk, sqrt((1 + pz)^2 - pxk^2 - pyk^2), S[1], S[2], S[3], -z/beta0]
      z1 = 4.5*p.sigma_z_strong
      u = rk4(f_zeta, u, -z1 - u[10]/2, 1000, false)
      u = rk4(f_zeta, u, 2z1, n, true)
      rk4(f_s, u, -u[3], 1000, false)
    end
    u = out[1]
    pn = sqrt(u[4]^2 + u[5]^2 + u[6]^2)
    return ([u[1], u[4] - Ksol*u[2]/2, u[2], u[5] + Ksol*u[1]/2, -u[10]*pn/sqrt(pn^2 + m^2), pn - 1],
            reduce(hcat, [collect(o[SA[7,8,9]]) for o in out]))
  end
  rotation(q) = reduce(hcat, [collect(quat_rotate(e, q)) for e in ((1,0,0), (0,1,0), (0,0,1))])

  tm = BeamBeamKick(order=8, n_steps=20)

  @testset "Against the equations of motion" begin
    # species, energy, solenoid, radiation (electrons at an energy where they lose ~1e-3)
    strong_rad = merge(strong, (; n_particles_strong=2e15))
    cases = ((proton, 3e9, 0.0, false, strong), (proton, 3e9, 0.8, false, strong),
             (electron, 1e9, 0.8, false, strong), (electron, 100e9, 0.0, true, strong_rad),
             (electron, 100e9, 0.005, true, strong_rad),
             # A low energy strong beam, strongly focused and rotated by the solenoid
             (proton, 3e9, 2.0, false, merge(strong, (; E_strong=0.3e9))),
             (proton, 3e9, 0.8, false, strong_beam(covariance(sigma_y=2e-3, beta_y=0.2))),
             # With transverse coupling
             (proton, 3e9, 0.0, false, coupled), (proton, 3e9, 2.0, false, merge(coupled, (; E_strong=0.3e9))),
             (electron, 100e9, 0.005, true, merge(coupled, (; n_particles_strong=2e15))))
    for (species, E, Ksol, rad, p) in cases
      ele = BeamBeam(; tracking_method=tm, rad_damping=rad, p...)
      Ksol == 0 || (ele.Ksol = Ksol)
      b = track_bb(v0, ele; species, E, spin=true)
      # (without spin the same orbit, up to rounding)
      @test track_bb(v0, ele; species, E).coords.v ≈ b.coords.v rtol=1e-12
      for i in 1:size(v0, 1)
        v, M = reference(v0[i,:], p; species, E, Ksol, rad)
        @test b.coords.v[i,:] ≈ v atol=2e-10
        @test rotation(b.coords.q[i,:]) ≈ M atol=1e-8
        @test maximum(abs, v - v0[i,:]) > 1e-3 # (the interaction is not weak)
      end
    end
    # Negative controls: the solenoid turns the strong beam the other way, or does not act on it
    v = track_bb(v0, BeamBeam(; tracking_method=tm, coupled...)).coords.v[2,:]
    for (i, j) in ((1, 3), (1, 4), (2, 3), (2, 4)) # (each element of the coupling matters)
      cov = copy(coupled.covariance_strong)
      cov[i,j] *= 0.9
      cov[j,i] *= 0.9
      @test !isapprox(v, reference(v0[2,:], merge(coupled, (; covariance_strong=cov)); species=proton, E=3e9)[1], atol=1e-8)
    end
    # (the covariance matrix is not in the coordinates of the element)
    @test !isapprox(v, reference(v0[2,:], coupled; species=proton, E=3e9, turn=I)[1], atol=1e-5)
    low = merge(strong, (; E_strong=0.3e9))
    v = track_bb(v0, BeamBeam(; tracking_method=tm, Ksol=2.0, low...)).coords.v[2,:]
    @test !isapprox(v, reference(v0[2,:], low; species=proton, E=3e9, Ksol=2.0, k_scale=-1)[1], atol=1e-5)
    @test !isapprox(v, reference(v0[2,:], low; species=proton, E=3e9, Ksol=2.0, k_scale=0)[1], atol=1e-5)
    # Radiation in the solenoid alone (at a field where it is visible) is included up to a relative
    # error of the order of the angles
    v = track_bb(v0, BeamBeam(; tracking_method=tm, Ksol=0.2, rad_damping=true, strong_rad...);
                 species=electron, E=100e9).coords.v
    errors = map((true, false)) do solenoid_rad
      maximum(1:3) do i
        maximum(abs, v[i,:] - reference(v0[i,:], strong_rad; species=electron, E=100e9, Ksol=0.2,
                                        rad=true, solenoid_rad)[1])
      end
    end
    @test errors[1] < 0.03*errors[2]
    # The terms left out in the paper (mass, solenoid) and radiation are visible
    ele = BeamBeam(; tracking_method=tm, strong...)
    v = track_bb(v0, ele).coords.v[2,:]
    @test !isapprox(v, reference(v0[2,:], strong; species=proton, E=3e9, mass_scale=1.01)[1], atol=1e-7)
    @test !isapprox(v, reference(v0[2,:], strong; species=proton, E=3e9, Ksol=0.1)[1], atol=1e-7)
    v = track_bb(v0, BeamBeam(; tracking_method=tm, strong_rad...); species=electron, E=100e9).coords.v[2,:]
    @test !isapprox(v, reference(v0[2,:], strong_rad; species=electron, E=100e9, rad=true)[1], atol=1e-4)
  end

  @testset "Nodes" begin
    # Each kick is the charge of its substep at its centroid, by quadrature of λ(-2ζ) between the
    # ends of the substeps, which follow from the sum of the charges
    lambda(z) = exp(-2z^2)/sqrt(2pi)
    simpson(f, a, b; n=2000) = (h = (b - a)/n; h/3*sum((k in (0, n) ? 1 : isodd(k) ? 4 : 2)*f(a + k*h) for k in 0:n))
    for order in (2, 4, 6, 8, 10), n_steps in (1, 2, 5)
      zeta, w, = BeamTracking.beam_beam_nodes(Val(order), Val(n_steps))
      @test sum(w) ≈ 1/2 rtol=1e-14
      @test zeta ≈ -reverse(zeta) atol=1e-13
      charge = cumsum(w)
      for k in 2:length(w)-1
        # (precise ends only where there is charge on both sides)
        all(q -> 1e-3 < q < 0.499, (charge[k-1], charge[k])) || continue
        a, b = map(q -> -BeamTracking.SpecialFunctions.erfcinv(4q)/sqrt(2), (charge[k-1], charge[k]))
        @test zeta[k] ≈ simpson(z -> z*lambda(z), a, b)/simpson(lambda, a, b) atol=1e-10
      end
    end
    # Half of the beam in each of two steps: the mean of half a Gaussian
    @test BeamTracking.beam_beam_nodes(Val(2), Val(2))[1] ≈ [-1, 1]/sqrt(2pi) rtol=1e-14
    @test BeamTracking.beam_beam_nodes(Val(2), Val(1))[1] == [0.0]
  end

  @testset "Order of convergence, no strong beam" begin
    ref = track_bb(v0, BeamBeam(; tracking_method=BeamBeamKick(order=10, n_steps=20), Ksol=0.8, strong...); spin=true)
    for (order, n) in ((2, 40), (4, 16), (6, 8), (8, 6))
      err = map((n, 2n)) do n
        b = track_bb(v0, BeamBeam(; tracking_method=BeamBeamKick(; order, n_steps=n), Ksol=0.8, strong...); spin=true)
        max(maximum(abs, b.coords.v - ref.coords.v), maximum(abs, b.coords.q - ref.coords.q))
      end
      @test log2(err[1]/err[2]) > order - 0.7
    end
    # A negligible strong beam: the entrance and exit maps cancel, also in a solenoid
    for Ksol in (0.0, 0.8)
      b = track_bb(v0, BeamBeam(; strong..., n_particles_strong=1e-10, Ksol); spin=true)
      @test b.coords.v ≈ v0 atol=1e-15
      @test b.coords.q ≈ repeat([1.0 0 0 0], 3) atol=1e-14
    end
    # Also with radiation damping (that of the solenoids around the element is not repeated)
    b = track_bb(v0, BeamBeam(; strong..., n_particles_strong=1e-10, Ksol=0.2, rad_damping=true);
                 species=electron, E=100e9)
    @test b.coords.v ≈ v0 atol=1e-15
    # The same inside of a solenoid
    function in_solenoid(n_particles_strong, ends)
      b = Bunch(copy(v0), repeat([1.0 0 0 0], 3); species=proton, p_over_q_ref=R(proton, 3e9))
      track!(b, Solenoid(L=0.4, Ksol=0.8, fringe_at=ends[1]); notify=false)
      track!(b, BeamBeam(; strong..., n_particles_strong, Ksol=0.8); notify=false)
      track!(b, Solenoid(L=0.6, Ksol=0.8, fringe_at=ends[2]); notify=false)
      return b.coords
    end
    whole = Bunch(copy(v0), repeat([1.0 0 0 0], 3); species=proton, p_over_q_ref=R(proton, 3e9))
    track!(whole, Solenoid(L=1.0, Ksol=0.8); notify=false)
    no_edge = (Fringe.EntranceEnd, Fringe.ExitEnd)
    b = in_solenoid(1e-10, no_edge)
    @test b.v ≈ whole.coords.v atol=1e-14
    @test b.q ≈ whole.coords.q atol=1e-13
    # Edges at the interaction point (wrong: the field does not end there) change the spin, not the
    # canonical coordinates
    b1 = in_solenoid(strong.n_particles_strong, no_edge)
    b2 = in_solenoid(strong.n_particles_strong, (Fringe.BothEnds, Fringe.BothEnds))
    @test b1.v ≈ b2.v atol=1e-14
    @test !isapprox(b1.q, b2.q, atol=1e-8)
    # None: skipped
    @test track_bb(v0, BeamBeam(; strong..., n_particles_strong=0)).coords.v == v0
  end

  @testset "Symplecticity, derivatives" begin
    J = kron([1 0 0; 0 1 0; 0 0 1], [0 1; -1 0])
    round_beam = strong_beam(covariance(sigma_y=2e-3, beta_y=0.2))
    # Coupled, and round at s = 0 but with coupling elsewhere
    round_cov = covariance(sigma_y=2e-3, beta_y=0.2, alpha_y=0.3)
    coupled_round = strong_beam((M = [1 0 0 0; 0 1 0.5 0; 0 0 1 0; 0.5 0 0 1]; M*round_cov*M'))
    # Round everywhere: only the expansions about a round beam
    round_all_s = strong_beam(round_cov)
    for p in (strong, round_beam, round_all_s, coupled, coupled_round), order in (2, 4), kw in ((;), (; Ksol=0.8))
      ele = BeamBeam(; tracking_method=BeamBeamKick(; order, n_steps=2), kw..., p...)
      f(x) = vec(track_one(x, ele))
      function track_one(x, ele)
        b = Bunch(reshape(x, 1, 6); species=proton, p_over_q_ref=R(proton, 3e9))
        track!(b, ele; notify=false)
        return b.coords.v
      end
      M = ForwardDiff.jacobian(f, v0[2,:])
      @test M*J*M' ≈ J atol=1e-11
      # GTPSA, scalar part and first order
      v = reshape(v0[2,:] + vars(Val(D1)), 1, 6)
      m = vec(track_one(vec(v), ele))
      @test GTPSA.jacobian(m) ≈ M rtol=1e-11
      @test scalar.(m) ≈ f(v0[2,:]) rtol=1e-13
      # Central differences
      h = 1e-6
      M_fd = reduce(hcat, [(f(v0[2,:] + h*(1:6 .== k)) - f(v0[2,:] - h*(1:6 .== k)))/2h for k in 1:6])
      @test M ≈ M_fd rtol=1e-6
    end
    # Derivatives with respect to a coupling that is zero
    g(c) = begin
      cov = strong.covariance_strong .+ c*[0 0 1 0; 0 0 0 0; 1 0 0 0; 0 0 0 0]
      b = Bunch(v0 .+ 0*c; species=proton, p_over_q_ref=R(proton, 3e9))
      vec(track!(b, BeamBeam(; strong..., covariance_strong=cov); notify=false).coords.v)
    end
    dg = ForwardDiff.derivative(g, 0.0)
    @test maximum(abs, dg) > 1
    @test dg ≈ (g(1e-10) - g(-1e-10))/2e-10 rtol=1e-5
    @test [t[1] for t in g(vars(Descriptor(1, 1))[1])] ≈ dg rtol=1e-10
    # Negative control: with radiation it is not symplectic
    ele = BeamBeam(; tracking_method=BeamBeamKick(order=2, n_steps=2), rad_damping=true, strong..., n_particles_strong=2e15)
    M = ForwardDiff.jacobian(v0[2,:]) do x
      b = Bunch(reshape(x, 1, 6); species=electron, p_over_q_ref=R(electron, 100e9))
      vec(track!(b, ele; notify=false).coords.v)
    end
    @test maximum(abs, M*J*M' - J) > 1e-4
  end

  @testset "Radiation fluctuations" begin
    # Against the textbook variances (Sands) for a particle that hardly moves in the strong beam:
    # 55/(24√3) r_e ħc/mc² γ^5 ∫|F/P0|^3 ds for pz, with the field of the strong beam at
    # s = ct, and 13/55/γ^2 of that perpendicular to the plane of the force. N particles: the
    # relative error of a variance is sqrt(2/N), the tolerance 5 times that
    N = 40_000
    E = 100e9
    mc2 = massof(electron)
    gamma = E/mc2
    sigma_x, sigma_y = 2e-3, 1e-3
    p = (; species_strong=electron, n_particles_strong=1e13, sigma_z_strong=0.01,
         covariance_strong=[sigma_x^2 0 0 0; 0 0 0 0; 0 0 sigma_y^2 0; 0 0 0 0])
    x, y = 1.5e-3, 0.7e-3
    Ux, Uy, = BeamTracking.gaussian_beam_derivatives(x, y, sigma_x^2, sigma_y^2)
    r_e = 1/(4pi*BeamTracking.EPS_0*mc2)
    # Force 2*E of density λ(2s), over P0
    F(s) = 2*p.n_particles_strong*r_e/gamma*hypot(Ux, Uy)*exp(-(2s)^2/(2*p.sigma_z_strong^2))/
           (sqrt(2pi)*p.sigma_z_strong)
    ds = p.sigma_z_strong/200
    C_q = 55/(24*sqrt(3))*r_e*BeamTracking.H_BAR*BeamTracking.C_LIGHT/mc2
    variance = C_q*gamma^5*sum(F(s)^3 for s in -800ds:ds:800ds)*ds
    sample_var(x) = (m = sum(x)/length(x); sum(abs2, x .- m)/(length(x) - 1))
    v = repeat([x 0 y 0 0 0], N)
    # Perpendicular to the force (which is along (Ux, Uy))
    perpendicular(v) = (v[:,2]*Uy - v[:,4]*Ux)/hypot(Ux, Uy)
    for (order, n_steps, T, spin, kw) in ((2, 20, Float64, false, (;)), (4, 10, Float64, true, (;)),
                                          (8, 4, Float64, false, (;)), (4, 10, Float32, false, (;)),
                                          (4, 10, Float64, false, (; use_KA=true)))
      ele = BeamBeam(; tracking_method=BeamBeamKick(; order, n_steps), rad_fluctuations=true, p...)
      Random.seed!(1)
      b = track_bb(v, ele; species=electron, E, T, spin, kw...)
      @test all(==(STATE_ALIVE), b.coords.state)
      @test sample_var(Float64.(b.coords.v[:,6])) ≈ variance rtol=5*sqrt(2/N)
      # (no damping: the mean is that of the kick itself)
      off = track_bb(v[1:1,:], BeamBeam(; tracking_method=ele.tracking_method, p...); species=electron, E, T)
      @test abs(sum(b.coords.v[:,6])/N - off.coords.v[1,6]) < 5*sqrt(variance/N)
      if T == Float64
        @test sample_var(perpendicular(b.coords.v)) ≈ 13/55/gamma^2*variance rtol=5*sqrt(8/N)
      end
    end
    # In a solenoid too; none without a strong beam, and none for TPS
    b = track_bb(v, BeamBeam(; rad_fluctuations=true, rad_damping=true, Ksol=1e-3, p...); species=electron, E)
    @test sample_var(b.coords.v[:,6]) ≈ variance rtol=5*sqrt(2/N)
    b = track_bb(v0, BeamBeam(; rad_fluctuations=true, Ksol=0.8, p..., n_particles_strong=1e-10); species=electron, E)
    @test b.coords.v ≈ v0 atol=1e-15
    f(rad_fluctuations) = (b = Bunch(reshape(v0[2,:] + vars(Val(D1)), 1, 6); species=electron, p_over_q_ref=R(electron, E));
                           track!(b, BeamBeam(; rad_fluctuations, p...); notify=false).coords.v)
    @test all(normTPS.(f(true) - f(false)) .== 0)
    # A batch of lengths of the strong beam
    ele = BeamBeam(; rad_fluctuations=true, p..., sigma_z_strong=BatchParam([0.01, 0.02]))
    b = track_bb(v0[1:2,:], ele; species=electron, E)
    @test all(==(STATE_ALIVE), b.coords.state)
  end

  @testset "Order of convergence of the radiation fluctuations" begin
    # The covariance matrix of (v, q) from the fluctuations, to first order in their variances and
    # without random numbers: the sum over the kicks of σ_k^2*g_k*g_k', g_k the derivative of the
    # final coordinates with respect to the energy change in the k-th. Of second order in the step
    # for every order of the integrator
    function fluctuation_covariance(order, n_steps; E, n_particles, Ksol, damping)
      q, mc2 = chargeof(electron), massof(electron)
      p_over_q_ref = R(electron, E)
      coeff = n_particles*q/(4pi*BeamTracking.EPS_0*C_LIGHT)/p_over_q_ref
      h = isnothing(Ksol) ? nothing : -Ksol*p_over_q_ref/(2*R(electron, strong.E_strong))
      cov = covariance()
      size_x = (cov[1,1], 2*cov[1,2], cov[2,2])
      size_y = (cov[3,3], 2*cov[3,4], cov[4,4])
      nodes = map(collect, BeamTracking.beam_beam_nodes(Val(order), Val(n_steps)))
      function final(k, dpz)
        photon = SinglePhoton(k, dpz, 0, 0.0)
        coords = Coords([STATE_ALIVE], v0[2:2,:], [1.0 0 0 0], nothing, ())
        BeamTracking.beam_beam!(1, coords, damping ? (q, mc2, E) : nothing, (photon, q, mc2, E),
          mc2/sqrt(E^2 - mc2^2), gyromagnetic_anomaly(electron), Ksol, h, coeff, size_x, nothing,
          size_y, strong.sigma_z_strong, nodes...)
        coords.state[1] == STATE_ALIVE && photon.n == n_steps ||
          error("lost, or not one radiation kick per step")
        return [vec(coords.v); vec(coords.q)], photon.sigma
      end
      return sum(1:n_steps) do k
        (u1, sigma), (u2, _) = final(k, 1e-4), final(k, -1e-4)
        g = (u1 - u2)/2e-4
        sigma^2*g*g'
      end
    end
    # High energy with damping, also in a solenoid, and low energy (the mass and the spin)
    for kw in ((; E=100e9, n_particles=2e15, Ksol=nothing, damping=true),
               (; E=100e9, n_particles=2e15, Ksol=0.005, damping=true),
               (; E=1e9, n_particles=2e13, Ksol=0.8, damping=false))
      ref = (4*fluctuation_covariance(2, 160; kw...) - fluctuation_covariance(2, 80; kw...))/3
      scale = sqrt.(diag(ref))
      for (order, n) in ((2, 20), (4, 10), (8, 10))
        err1, err2 = map((n, 2n)) do m
          abs.(fluctuation_covariance(order, m; kw...) - ref)./(scale*scale')
        end
        # The orbit, and the spin (also its correlations with the orbit)
        for part in ((1:6, 1:6), (7:10, 1:10))
          @test log2(maximum(err1[part...])/maximum(err2[part...])) > 1.9
        end
      end
    end
  end

  @testset "Number types, lanes, launch" begin
    # A strong beam that is round for some of the particles of a SIMD vector (at their s)
    crossing_cov = covariance(sigma_y=2e-3, beta_y=0.2, alpha_y=0.3 + 1e-3)
    crossing = strong_beam(crossing_cov)
    v = repeat(v0, 7).*range(-1, 1, length=21)
    coupled_crossing = strong_beam((M = [1 0 0 0; 0 1 1e-3 0; 0 0 1 0; 1e-3 0 0 1]; M*crossing_cov*M'))
    for p in (strong, crossing, coupled, coupled_crossing), Ksol in (0.0, 0.8), rad_damping in (false, true)
      ele = BeamBeam(; rad_damping, Ksol, p...)
      b = track_bb(v, ele; spin=true)
      # One particle at a time, KernelAbstractions
      b1 = track_bb(v, ele; spin=true, use_explicit_SIMD=false)
      b2 = track_bb(v, ele; spin=true, use_KA=true)
      @test b.coords.v ≈ b1.coords.v rtol=1e-12
      @test b.coords.q ≈ b1.coords.q rtol=1e-12
      @test b2.coords.v ≈ b1.coords.v rtol=1e-12
      @test b2.coords.q ≈ b1.coords.q rtol=1e-12
      b32 = track_bb(v, ele; spin=true, T=Float32)
      @test eltype(b32.coords.v) == Float32
      @test b32.coords.v ≈ b.coords.v atol=2e-6
      @test b32.coords.q ≈ b.coords.q atol=2e-5
      @test all(==(BeamTracking.STATE_ALIVE), b.coords.state)
    end
    # Too large transverse momentum: lost; no allocations per particle
    for p in (strong, coupled)
      ele = BeamBeam(; p...)
      b = track_bb([0.0 0.8 0 0.8 0 0; 0 0 0 0 0 0], ele)
      @test b.coords.state[1] != BeamTracking.STATE_ALIVE && b.coords.state[2] == BeamTracking.STATE_ALIVE
      allocs = map((8, 80)) do n
        b = track_bb(zeros(n, 6), ele; spin=true)
        track!(b, ele; notify=false)
        @allocated track!(b, ele; notify=false)
      end
      @test allocs[1] == allocs[2]
    end
  end

  @testset "Reference species, time, prepared tracking" begin
    ext = Base.get_extension(BeamTracking, :BeamTrackingBeamlinesExt)
    R_e = R(electron, 1e9)
    positron = Species("positron")
    function line(ele; p_over_q_ref=R_e)
      return Beamline([Drift(L=0.1), ele, Drift(L=0.1)]; species_ref=electron, p_over_q_ref)
    end
    # Positrons in an electron line: the strong beam and the solenoid field are physically fixed
    b = Bunch(copy(v0), repeat([1.0 0 0 0], 3); species=positron)
    track!(b, Beamline([BeamBeam(; Ksol=0.8, strong...)]; species_ref=electron, p_over_q_ref=R_e); notify=false)
    b1 = track_bb(v0, BeamBeam(; Ksol=-0.8, strong...); species=positron, E=1e9, spin=true)
    @test b.coords.v ≈ b1.coords.v rtol=1e-12
    @test b.coords.q ≈ b1.coords.q rtol=1e-12

    N = strong.n_particles_strong
    v_static = track!(Bunch(copy(v0)), line(BeamBeam(; strong...)); notify=false).coords.v
    # Time dependent number of particles: constant, and at the time of each particle
    v = track!(Bunch(copy(v0)), line(BeamBeam(; strong..., n_particles_strong=N + 0*Time())); notify=false).coords.v
    @test v ≈ v_static rtol=1e-12
    v = track!(Bunch(copy(v0)), line(BeamBeam(; strong..., n_particles_strong=N*(1 + 1e8*Time()))); notify=false).coords.v
    @test !isapprox(v, v_static, atol=1e-5)
    # Batches
    v = track!(Bunch(repeat(v0[1:1,:], 2)), line(BeamBeam(; strong..., n_particles_strong=BatchParam([N, 2N]))); notify=false).coords.v
    v2 = track!(Bunch(repeat(v0[1:1,:], 2)), line(BeamBeam(; strong..., n_particles_strong=2N)); notify=false).coords.v
    @test v[1,:] ≈ v_static[1,:] rtol=1e-12
    @test v[2,:] ≈ v2[2,:] rtol=1e-12
    # Prepared tracking, with a static and a ramped reference energy
    for ref in (R_e, R_e*(1 + 1e6*Time())), kw in ((;), (; Ksol=0.8, rad_damping=true))
      bl = line(BeamBeam(; kw..., strong...); p_over_q_ref=ref)
      b = track!(Bunch(copy(v0)), bl; notify=false)
      b1 = Bunch(copy(v0))
      chains = ext.prepare(b1, bl; notify=false)
      track!(b1, chains)
      @test b1.coords.v == b.coords.v
    end
    # A fixed solenoid field under a ramp, also evaluated for each particle
    for ramp_update_each_particle in (false, true)
      bl = line(BeamBeam(; Bsol=2.0, rad_damping=true, strong...); p_over_q_ref=R_e*(1 + 1e6*Time()))
      b = track!(Bunch(copy(v0)), bl; notify=false, ramp_update_each_particle)
      b1 = Bunch(copy(v0))
      track!(b1, ext.prepare(b1, bl; notify=false, ramp_update_each_particle))
      @test b1.coords.v == b.coords.v
      @test all(isfinite, b.coords.v)
    end
    # Time dependent and batched sizes (round for some particles), and with coupling
    static(c) = track!(Bunch(repeat(v0[1:1,:], 2)), line(BeamBeam(; strong..., covariance_strong=c)); notify=false).coords.v
    round_beam = strong_beam(covariance(sigma_y=2e-3, beta_y=0.2))
    for (c1, c2) in ((strong.covariance_strong, round_beam.covariance_strong),
                     (coupled.covariance_strong, 2*coupled.covariance_strong))
      batched = static([BatchParam([c1[i,j], c2[i,j]]) for i in 1:4, j in 1:4])
      @test batched[1,:] ≈ static(c1)[1,:] rtol=1e-12
      @test batched[2,:] ≈ static(c2)[2,:] rtol=1e-12
      @test static(c1 .+ 0*Time()) ≈ static(c1) rtol=1e-12
      @test !isapprox(static(c1 .* (1 + 1e8*Time())), static(c1), atol=1e-5)
    end
    bl = line(BeamBeam(; coupled..., Ksol=0.8, rad_damping=true))
    b1 = Bunch(copy(v0))
    track!(b1, ext.prepare(b1, bl; notify=false))
    @test b1.coords.v == track!(Bunch(copy(v0)), bl; notify=false).coords.v
  end

  @testset "Covariance matrix of the strong beam" begin
    for kw in ((;), (; Ksol=0.8))
      b = track_bb(v0, BeamBeam(; kw..., strong...))
      # Rotated by any angle, with the particle
      for a in (0.3, pi/4, 1.2, pi/2, 2.5)
        M = kron([cos(a) -sin(a); sin(a) cos(a)], [1 0; 0 1])
        M6 = [M zeros(4, 2); zeros(2, 4) [1 0; 0 1]]
        b1 = track_bb(v0*M6', BeamBeam(; kw..., strong_beam(M*covariance()*M')...))
        @test b1.coords.v*M6 ≈ b.coords.v rtol=1e-12
        # (the tilt of the element does the same)
        @test track_bb(v0*M6', BeamBeam(; kw..., tilt=a, strong...)).coords.v ≈ b1.coords.v rtol=1e-12
        a != pi/2 && @test !isapprox(track_bb(v0*M6', BeamBeam(; kw..., tilt=-a, strong...)).coords.v, b1.coords.v, rtol=1e-5)
      end
    end
    cov = coupled.covariance_strong
    with(i, j, x) = (c = Matrix{Float64}(cov); c[i,j] = x; c)
    @test_throws "no covariance_strong" track_bb(v0, BeamBeam(; coupled..., covariance_strong=nothing))
    @test_throws "symmetric" track_bb(v0, BeamBeam(; coupled..., covariance_strong=with(1, 3, 0.0)))
    @test_throws "covariance matrix" track_bb(v0, BeamBeam(; coupled..., covariance_strong=with(4, 4, 0.0)))
    @test_throws "covariance matrix" track_bb(v0, BeamBeam(; coupled..., covariance_strong=zeros(4, 4)))
  end

  @testset "Crossing angle, offset, errors" begin
    kw = (; x_offset=1e-3, y_offset=-5e-4, y_rot=0.02, x_rot=0.01)
    misaligned(; kw...) = track_bb(v0, BeamBeam(; strong..., kw...)).coords.v
    # The same with patches to the frame of the strong beam and back
    b = track_bb(v0, LatElement(; L=0, tracking_method=Exact(), dx=1e-3, dy=-5e-4, dx_rot=0.01, dy_rot=0.02))
    track!(b, BeamBeam(; strong...); notify=false)
    # (back: the inverse rotation has no simple angles, so rotate first about y, then x, then shift)
    track!(b, LatElement(; L=0, tracking_method=Exact(), dy_rot=-0.02*0, dx_rot=-0.01); notify=false)
    track!(b, LatElement(; L=0, tracking_method=Exact(), dy_rot=-0.02); notify=false)
    track!(b, LatElement(; L=0, tracking_method=Exact(), dx=-1e-3, dy=5e-4); notify=false)
    @test misaligned(; kw...) ≈ b.coords.v atol=1e-10
    @test !isapprox(misaligned(; kw..., y_rot=-0.02), b.coords.v, atol=1e-6)

    # In a solenoid, which moves with the strong beam. Nothing without a strong beam
    align = (; kw..., z_offset=2e-3, tilt=0.3)
    b = track_bb(v0, BeamBeam(; strong..., align..., n_particles_strong=1e-10, Ksol=0.8); spin=true)
    @test b.coords.v ≈ v0 atol=1e-14
    @test b.coords.q ≈ repeat([1.0 0 0 0], 3) atol=1e-14
    # Between two halves of a solenoid moved the same way: the same as moving the whole
    W = rotation(BeamTracking.rot_quaternion(align.x_rot, align.y_rot, align.tilt))
    d = [align.x_offset, align.y_offset, align.z_offset]
    function half(c, fringe_at) # (its center c is off the center of the rotation)
      o = d + W*[0, 0, c] - [0, 0, c]
      return Solenoid(; L=0.5, Ksol=0.8, fringe_at, align..., x_offset=o[1], y_offset=o[2], z_offset=o[3])
    end
    new_bunch() = Bunch(copy(v0), repeat([1.0 0 0 0], 3); species=proton, p_over_q_ref=R(proton, 3e9))
    function moved(ip_align)
      b = new_bunch()
      for ele in (half(-0.25, Fringe.EntranceEnd), BeamBeam(; strong..., Ksol=0.8, ip_align...), half(0.25, Fringe.ExitEnd))
        track!(b, ele; notify=false)
      end
      return b.coords
    end
    whole = new_bunch()
    transform(s, in) = foreach(1:3) do i
      BeamTracking.track_alignment_straight_at_s!(i, whole.coords, d..., align.x_rot, align.y_rot, align.tilt, 1, 1.0, s, in)
    end
    transform(0.0, Val(true))
    for ele in (Solenoid(L=0.5, Ksol=0.8, fringe_at=Fringe.EntranceEnd), BeamBeam(; strong..., Ksol=0.8),
                Solenoid(L=0.5, Ksol=0.8, fringe_at=Fringe.ExitEnd))
      track!(whole, ele; notify=false)
    end
    transform(1.0, Val(false))
    @test moved(align).v ≈ whole.coords.v atol=1e-13
    @test moved(align).q ≈ whole.coords.q atol=1e-12
    @test !isapprox(moved((;)).v, whole.coords.v, atol=1e-5)
    @test !isapprox(moved((; align..., y_rot=-0.02)).v, whole.coords.v, atol=1e-6)
    # The same with patches onto the axis of the solenoid (the strong beam's) and back, which need
    # the offsets for that axis to go through the interaction point
    function patched(theta, y_rot; dx=-0.5*sin(theta), dz=0.5*(1 - cos(theta)), Ksol=0.8)
      b = new_bunch()
      for ele in (Patch(; dx, dz, dy_rot=theta), Solenoid(; L=0.5, Ksol, fringe_at=Fringe.EntranceEnd),
                  BeamBeam(; strong..., Ksol, y_rot),
                  Solenoid(; L=0.5, Ksol, fringe_at=Fringe.ExitEnd), Patch(; dx, dz=-dz, dy_rot=-theta))
        track!(b, ele; notify=false)
      end
      return b.coords
    end
    for theta in (0.025, -0.03)
      align = (; y_rot=theta)
      W = rotation(BeamTracking.rot_quaternion(0.0, theta, 0.0))
      whole = new_bunch()
      for (c, fringe_at) in ((-0.25, Fringe.EntranceEnd), (0.0, nothing), (0.25, Fringe.ExitEnd))
        o = W*[0, 0, c] - [0, 0, c]
        ele = c == 0 ? BeamBeam(; strong..., Ksol=0.8, align...) :
              Solenoid(; L=0.5, Ksol=0.8, fringe_at, align..., x_offset=o[1], z_offset=o[3])
        track!(whole, ele; notify=false)
      end
      @test patched(theta, 0.0).v ≈ whole.coords.v atol=1e-14
      @test patched(theta, 0.0).q ≈ whole.coords.q atol=1e-13
      @test !isapprox(patched(theta, 0.0; dx=0.0, dz=0.0).v, whole.coords.v, atol=1e-3)
      @test !isapprox(patched(theta, theta).v, whole.coords.v, atol=1e-5)
      # Without a field, the angle can be split between the patches and the strong beam
      @test patched(theta/2, theta/2; Ksol=0.0).v ≈ patched(theta, 0.0; Ksol=0.0).v atol=1e-14
    end

    @test_throws "zero length" track_bb(v0, BeamBeam(; L=1.0, strong...))
    @test_throws "only compatible with a solenoid" track_bb(v0, BeamBeam(; Kn1L=0.1, strong...))
    @test_throws "must be > 0" track_bb(v0, BeamBeam(; strong..., sigma_z_strong=0))
    @test_throws "species_strong" track_bb(v0, BeamBeam(; strong..., species_strong=Species()))
    @test_throws "Try BeamBeamKick" track_bb(v0, BeamBeam(; tracking_method=Exact(), strong...))
  end

  @testset "Field of the strong beam" begin
    # Against the integral of the potential, below and above the switch between the expansion about
    # a round beam and Bassetti-Erskine, for both signs of sigma_x - sigma_y
    function U(x, y, sxx, syy; n=20000)
      f(v) = begin # (Simpson)
        r = (sxx - syy)/(sxx + syy)
        S = (sxx + syy)/2
        E = exp(-v*(x^2/(1 + r*v) + y^2/(1 - r*v))/2S)
        cx = 1/((1 + r*v)*sqrt((1 + r*v)*(1 - r*v)))
        cy = 1/((1 - r*v)*sqrt((1 + r*v)*(1 - r*v)))
        [-x/S*cx*E, -y/S*cy*E, -(1 - x^2*v/(S*(1 + r*v)))/S*cx*E, -(1 - y^2*v/(S*(1 - r*v)))/S*cy*E]
      end
      return sum((k in (0, n) ? 1 : isodd(k) ? 4 : 2)*f(k/n) for k in 0:n)/3n
    end
    for r in (0.0, 0.9e-3, 1.1e-3, 0.3, -0.9e-3, -1.1e-3, -0.9), (x, y) in ((0.3, -0.7), (-2.0, 1.0), (4.0, 3.0), (0.0, 0.0))
      u = U(x, y, 1 + r, 1 - r)
      d = collect(BeamTracking.gaussian_beam_derivatives(x, y, 1 + r, 1 - r))
      @test d[1:2] ≈ u[1:2] atol=1e-12
      @test d[3:4] ≈ u[3:4] atol=1e-11
    end

    # Exactly round: the closed form (numbers and Vecs) against BigFloat, below and above its switch
    # at t = 1, and the expansion, which Duals use: the derivatives of r = 0 count
    for T in (Float64, Float32), t in (0.0, 1e-30, 1e-8, 1e-3, 0.3, 0.999, 1.001, 3.0, 20.0, 300.0), a in (0.0, 0.4, pi/2)
      s2 = T(1.7)
      x, y = T(sqrt(2*1.7*t)*cos(a)), T(sqrt(2*1.7*t)*sin(a))
      X, Y, S = big(x), big(y), big(s2)
      tb = (X^2 + Y^2)/2S
      F0 = tb == 0 ? big(1.0) : -expm1(-tb)/tb
      F1 = tb < 1e-20 ? big(0.5) : (F0 - exp(-tb))/tb
      exact = [-X*F0/S, -Y*F0/S, (X^2/S*F1 - F0)/S, (Y^2/S*F1 - F0)/S]
      d = BeamTracking.gaussian_beam_derivatives(x, y, s2, s2)
      @test eltype(d) == T
      @test collect(d) ≈ exact atol=8*eps(T)
      dv = BeamTracking.gaussian_beam_derivatives(SIMD.Vec(x, -x), SIMD.Vec(y, y), SIMD.Vec(s2, s2), SIMD.Vec(s2, s2))
      @test [dv[k][1] for k in 1:4] ≈ exact atol=8*eps(T)
    end
    for (x, y) in ((0.3, -0.7), (0.0, 0.0), (2.0, 1.0))
      g = ForwardDiff.derivative(d -> collect(BeamTracking.gaussian_beam_derivatives(x, y, 1 + d, 1 - d)), 0.0)
      @test g ≈ (U(x, y, 1 + 1e-4, 1 - 1e-4) - U(x, y, 1 - 1e-4, 1 + 1e-4))/2e-4 atol=1e-7
    end

    # Coupled: against the same in the principal axes, below and above the switch (r is the same
    # rotated), and U_s against the change of U_x, U_y: ∂U_s/∂x = ∂U_x/∂s
    uncoupled(X, C) = begin
      F = eigen((C + C')/2)
      u = F.vectors'*X
      return F.vectors*collect(BeamTracking.gaussian_beam_derivatives(u[1], u[2], F.values...)[1:2])
    end
    coupled_field(X, C, dC) = BeamTracking.coupled_beam_derivatives(X[1], X[2], C[1,1], C[1,2], C[2,2], dC[1,1], dC[1,2], dC[2,2])
    dC = [0.3 -0.2; -0.2 -0.1]
    for r in (0.0, 0.9e-3, 1.1e-3, 0.3, 0.99), a in (0.0, 0.4, pi/4, 1.3, pi/2, 2.2), X in ([0.3, -0.7], [-2.0, 1.0], [4.0, 3.0], [0.0, 0.0])
      Rot = [cos(a) -sin(a); sin(a) cos(a)]
      C = Rot*[1 + r 0; 0 1 - r]*Rot'
      Ux, Uy, Us = coupled_field(X, C, dC)
      @test [Ux, Uy] ≈ uncoupled(X, C) atol=1e-12
      dU_dX = ForwardDiff.gradient(X -> coupled_field(X, C, dC)[3], X)
      dU_ds = ForwardDiff.derivative(s -> collect(coupled_field(X, C + s*dC, dC)[1:2]), 0.0)
      @test dU_dX ≈ dU_ds atol=2e-9
      h = 1e-4
      r == 0.99 || @test dU_ds ≈ (uncoupled(X, C + h*dC) - uncoupled(X, C - h*dC))/2h atol=1e-7
    end

    # Faddeeva function: values on the axes, no overflow far away, and derivatives of TPSs
    # (erfcx of GTPSA) and Duals (the rational function): w' = -2z*w + 2i/√π,
    # w^(n+2) = -2z*w^(n+1) - 2(n+1)*w^(n)
    for T in (Float64, Float32)
      @test all(isapprox.(BeamTracking.faddeeva(T(0), T(1)), (0.427583576155807, 0), atol=4*eps(T)))
      @test all(isapprox.(BeamTracking.faddeeva(T(1), T(0)), (exp(-1), 0.6071577058413937), atol=8*eps(T)))
      @test all(isapprox.(BeamTracking.faddeeva(T(0), T(100)), (0.005641613782989433, 0), rtol=8*eps(T), atol=eps(T)/100))
    end
    x, y = vars(Descriptor(2, 3))
    for r in (0.5, 3.9, 4.1, 9.0, 30.0), phi in (0.1, 1.0, 2.5)
      z = r*cis(phi)
      w = [complex(BeamTracking.faddeeva(real(z), imag(z))...)]
      push!(w, -2z*w[1] + 2im/sqrt(pi))
      push!(w, -2z*w[2] - 2*w[1], -2z*(-2z*w[2] - 2*w[1]) - 4*w[2])
      re, im_ = BeamTracking.faddeeva(real(z) + x, imag(z) + y)
      # (the recursion loses digits ~|z|^2 per order)
      for n in 0:3
        @test complex(re[[n,0]], im_[[n,0]])*factorial(n) ≈ w[n+1] atol=1e-15*(2r + 2)^(n + 1)
      end
      dw = ForwardDiff.derivative(d -> collect(BeamTracking.faddeeva(real(z) + d, imag(z))), 0.0)
      @test complex(dw...) ≈ w[2] atol=1e-15*(2r + 2)^2
    end
  end
end