using Random

@testset "Short-range wake" begin
  btbl = Base.get_extension(BeamTracking, :BeamTrackingBeamlinesExt)
  erfc = BeamTracking.SpecialFunctions.erfc
  E_CHARGE = BeamTracking.E_CHARGE
  e = Species("electron")
  W0, a, sigma = 2e14, 3e11, 1e-12
  wake(t, p) = t < 0 ? 0.0 : p[1]*exp(-p[2]*t)
  kw = (; sr_wake_z=wake, sr_wake_z_params=(W0, a), sr_wake_sigma=sigma, sr_wake_dt=2e-13)
  # wake convolved with the Gaussian, exactly
  smoothed(t) = W0/2*exp(a^2*sigma^2/2 - a*t)*erfc((a*sigma^2 - t)/(sqrt(2)*sigma))
  energy(b) = Beamlines.R_to_E.(Ref(b.species), b.p_over_q_ref .* (1 .+ b.coords.v[:,6]))
  beta(b) = sqrt.(1 .- (massof(b.species) ./ energy(b)).^2)
  time(b) = -b.coords.v[:,5] ./ (beta(b) .* C_LIGHT)
  mkv(N, sz=1e-3) = randn(MersenneTwister(1), N, 6) .* [1e-4 1e-5 1e-4 1e-5 sz 1e-3]
  # A thin element with a wake
  thin_wake(; kw...) = LatElement(; L=0.0, tracking_method=Exact(), kw...)

  # Against the sum over all pairs of particles with the exact smoothed wake, at 0.2 MeV/c (β = 0.36:
  # the change is one of the energy, and β differs between the particles) and 1 GeV/c, for even and
  # uneven weights. The error of the grid is of second order in sr_wake_dt
  N = 300
  weights = 2e7 .* (1 .+ rand(MersenneTwister(2), N))
  for (pc, scale) in ((0.2e6, 1e-4), (1e9, 1.0)), weight in (scale*3e7, scale .* weights),
      sp in (e, Species("proton"))
    sp == e || pc == 1e9 || continue
    b0 = Bunch(; v=mkv(N), weight, species=sp, p_over_q_ref=Beamlines.pc_to_R(sp, pc))
    t = time(b0)
    w = weight isa Number ? fill(weight, N) : weight
    dE = [-E_CHARGE*sum(w[k]*smoothed(t[i] - t[k]) for k in 1:N) for i in 1:N]
    errs = map((2e-13, 1e-13, 5e-14)) do dt
      b = Bunch(; v=copy(b0.coords.v), weight, species=sp, p_over_q_ref=b0.p_over_q_ref)
      track!(b, thin_wake(; kw..., sr_wake_dt=dt); notify=false)
      @test time(b) ≈ t rtol=1e-12 # (the kick changes β, so also z)
      @test b.coords.v[:,1:4] == b0.coords.v[:,1:4]
      maximum(abs, energy(b) .- energy(b0) .- dE)/maximum(abs, dE)
    end
    @test errs[1] < 1e-2
    @test errs[3] < 1e-3
    @test 3 < errs[1]/errs[2] < 5 && 3 < errs[2]/errs[3] < 5
    # Negative control: the wake ahead of the source
    wrong = [-E_CHARGE*sum(w[k]*smoothed(t[k] - t[i]) for k in 1:N) for i in 1:N]
    @test maximum(abs, wrong .- dE) > 0.3*maximum(abs, dE)
  end

  # One particle is slowed down by half of its own wake (beam loading), here without decay
  R = Beamlines.pc_to_R(e, 1e6)
  step(t) = t < 0 ? 0.0 : W0
  b = Bunch(; v=zeros(1, 6), weight=1e8, species=e, p_over_q_ref=R)
  E0 = energy(b)
  track!(b, thin_wake(; sr_wake_z=step, sr_wake_sigma=sigma, sr_wake_dt=5e-14); notify=false)
  @test energy(b) - E0 ≈ [-1e8*E_CHARGE*W0/2] rtol=1e-3
  # and a second one, far behind it, by the whole wake of the first one too (without smoothing)
  b = Bunch(; v=[0 0 0 0 0 0; 0 0 0 0 -1.0 0], weight=1e8, species=e, p_over_q_ref=R)
  track!(b, thin_wake(; sr_wake_z=step, sr_wake_dt=1e-12); notify=false)
  @test energy(b) .- E0 ≈ -1e8*E_CHARGE*W0 .* [0.5, 1.5] rtol=1e-3

  # A wake singular at t = 0 (1/sqrt(t), smoothed: by a quadrature in sqrt(t))
  h = 1e-3
  sing(t) = sum(2*exp(-(t - y^2)^2/2)/sqrt(2pi) for y in h/2:h:8)*h
  sing_wake(dt) = BeamTracking.SRWake(t -> t < 0 ? 0.0 : 1/sqrt(t), nothing, 1.0, dt, 1.0)
  errs = map((0.2, 0.1)) do dt
    density = zeros(round(Int, 20/dt) + 1)
    i0 = length(density)÷2 + 1
    density[i0] = 1
    V = BeamTracking.wake_convolution(sing_wake(dt), density)
    maximum(abs, V .- [sing((i - i0)*dt) for i in eachindex(V)])/maximum(V)
  end
  @test errs[1] < 6e-3 && errs[2] < 3e-3

  # Lost particles (frozen far away, or NaN) are not sources and get no kick
  R = Beamlines.pc_to_R(e, 1e8)
  thin = thin_wake(; kw...)
  v = mkv(100)
  b1 = Bunch(; v=copy(v), weight=1e7, species=e, p_over_q_ref=R)
  b2 = Bunch(; v=vcat(v, fill(1e3, 5, 6), fill(NaN, 2, 6)), weight=1e7, species=e, p_over_q_ref=R,
             state=vcat(fill(BeamTracking.STATE_ALIVE, 100), fill(BeamTracking.STATE_LOST, 7)))
  v2 = copy(b2.coords.v)
  track!(b1, thin; notify=false); track!(b2, thin; notify=false)
  @test b2.coords.v[1:100,:] ≈ b1.coords.v rtol=1e-12
  @test isequal(b2.coords.v[101:end,:], v2[101:end,:])
  b2.coords.state .= BeamTracking.STATE_LOST
  v2 = copy(b2.coords.v)
  track!(b2, thin; notify=false)
  @test isequal(b2.coords.v, v2)

  # Bitwise the same with threads, in SIMD lanes or not up to rounding, and in Float32
  v = mkv(20_003)
  run(ele, v; T=Float64, sp=e, tkw...) =
    track!(Bunch(; v=T.(v), weight=1e10/size(v, 1), species=sp,
                 p_over_q_ref=sign(chargeof(sp))*abs(R)), ele; notify=false, tkw...).coords
  c = run(thin, v)
  kick = maximum(abs, c.v[:,6] .- v[:,6])
  @test kick > 1e-4
  @test run(thin, v; use_cpu_multithreading=true).v == c.v
  @test run(thin, v; use_explicit_SIMD=false).v ≈ c.v rtol=1e-13
  @test run(thin, v; use_KA=true).v ≈ c.v rtol=1e-13
  c32 = run(thin, v; T=Float32)
  @test eltype(c32.v) == Float32
  @test maximum(abs, c32.v[:,6] .- c.v[:,6]) < 1e-4*kick
  # The density as computed on GPUs (KernelAbstractions, atomic), here on the CPU, against that of the
  # CPU, for even and uneven weights; it has all of the live particles
  for weight in (2.0, rand(MersenneTwister(3), 20_003)), sz in (1e-3, 1.0) # (many copies, one copy)
    coords = Bunch(; v=mkv(20_003, sz), weight).coords
    coords.state[7] = BeamTracking.STATE_LOST
    args = (coords, 0.005, C_LIGHT*2e-13)
    d1, u1 = BeamTracking.wake_density(args..., CPU(), false)
    d2, u2 = invoke(BeamTracking.wake_density,
                    Tuple{Any,Float64,Any,KernelAbstractions.Backend,Any}, args..., CPU(), false)
    @test u1 == u2
    @test d1 ≈ d2 rtol=1e-13
    alive = coords.state .== BeamTracking.STATE_ALIVE
    @test sum(d1) ≈ sum(alive .* weight) rtol=1e-12
  end
  # The charge enters squared: positrons are slowed down as electrons
  @test run(thin, v; sp=Species("positron")).v ≈ c.v rtol=1e-13

  # Slices: 1/n_slices of the wake at the entrance of each, as thin elements between drifts (the
  # wake moves with the bunch: the second kick is from the bunch after the first slice)
  drift = LatElement(; L=2.0, tracking_method=DriftKick(), n_slices=2, kw...)
  half = thin_wake(; kw..., sr_wake_z_params=(W0/2, a))
  free = LatElement(; L=1.0, tracking_method=DriftKick())
  v = mkv(1000)
  b1 = Bunch(; v=copy(v), weight=1e7, species=e, p_over_q_ref=R)
  b2 = Bunch(; v=copy(v), weight=1e7, species=e, p_over_q_ref=R)
  track!(b1, drift; notify=false)
  foreach(ele -> track!(b2, ele; notify=false), (half, free, half, free))
  @test b1.coords.v ≈ b2.coords.v rtol=1e-13

  # SaganCavity has its own chain; the wake is that before the cavity
  cav = (; L=1.0, voltage=1e6, rf_frequency=1e9, tracking_method=SaganCavity())
  mkb() = Bunch(; v=copy(v), weight=1e7, species=e, p_over_q_ref=R)
  line(eles...; p=R) = Beamline([eles...]; species_ref=e, p_over_q_ref=p)
  b1 = track!(mkb(), line(free, LatElement(; cav..., kw...)); notify=false)
  b2 = track!(mkb(), line(free, thin_wake(; kw...), LatElement(; cav...)); notify=false)
  @test b1.coords.v ≈ b2.coords.v rtol=1e-13

  # ignore_params
  ele = deepcopy(thin)
  ele.ignore_params = [SRWakeParams]
  @test track!(mkb(), ele; notify=false).coords.v == v

  # Prepared: the wake is that of the Bunch at each turn, also with IBS and ramps, and with threads
  # (each launch threaded, not the particles in chunks: every particle sees the whole Bunch)
  vp = mkv(10_001)
  mkl(p) = line(LatElement(; L=0.5, Kn1=0.3, tracking_method=MatrixKick(order=4), kw...),
                LatElement(; L=2.0, tracking_method=DriftKick(), n_slices=2,
                           ibs_model=IBSModel.GaussianDampingOnly, kw...),
                LatElement(; L=0.5, voltage=1e6, rf_frequency=5e8,
                           tracking_method=SolenoidKick(order=4)); p)
  for T in (Float64, Float32), (ramp, each) in ((false, false), (true, false), (true, true))
    bl = mkl(ramp ? R*(1 + 1e3*Time()) : R)
    mkp() = Bunch(; v=T.(vp), weight=1e6, species=e, p_over_q_ref=R)
    b1, b2, b3 = mkp(), mkp(), mkp()
    chains = btbl.prepare(b2, bl; notify=false, ramp_update_each_particle=each)
    @test [pc.collective for pc in chains] == [true, true, true, false]
    for _ in 1:3
      track!(b1, bl; notify=false, ramp_update_each_particle=each)
    end
    track!(b2, chains; n_turns=3)
    track!(b3, chains; n_turns=3, use_cpu_multithreading=true, n_chunks=3)
    @test any(b1.coords.v .!= T.(vp))
    @test isequal(b1.coords.v, b2.coords.v) && b1.t_ref == b2.t_ref
    @test isequal(b1.coords.v, b3.coords.v) && b1.coords.state == b3.coords.state
  end

  # No wake for TPS coordinates
  vt = collect(transpose(@vars(D1)))
  b = Bunch(copy(vt); species=e, p_over_q_ref=R)
  @test track!(b, thin; notify=false).coords.v == vt

  # Errors
  @test_throws "sr_wake_dt" track!(mkb(), thin_wake(; sr_wake_z=step); notify=false)
  @test_throws "too long" track!(mkb(), thin_wake(; sr_wake_z=step, sr_wake_dt=1e-25); notify=false)
end
