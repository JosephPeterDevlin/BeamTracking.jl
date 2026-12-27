using LinearAlgebra, Random

@testset "IBS utilities" begin
  # IBS integral tests: at the mean momentum, 
  # Σ W aₖ/λₖ = ∫_S rₖ^2 / (λ₁ x^2 + λ₂ y^2 + λ₃ z^2) d²r on the unit sphere S
  function ibs_integrals(λs...)
    q = BeamTracking.ibs_quadrature(λs...)
    return ntuple(k -> sum(q[1,:] .* q[k+1,:])/λs[k], 3)
  end
  I1, I2, I3 = ibs_integrals(0.1, 0.2, 0.3)
  @test I1 ≈ 27.9890533889342
  @test I2 ≈ 21.6049985446294
  @test I3 ≈ 18.1548852217996

  I3, I1, I2 = ibs_integrals(0.9, 2.2, 2.2)
  @test I1 ≈ I2 ≈ 2.21694025641334
  @test I3 ≈ 3.12425942904495

  I1, I2, I3 = ibs_integrals(0.7, 0.7, 3.1)
  @test I1 ≈ I2 ≈ 4.11692921384287
  @test I3 ≈ 2.19440958547715

  I1, I2, I3 = ibs_integrals(1.3, 1.3, 1.3)
  @test I1 ≈ I2 ≈ I3 ≈ 4*pi/(3*1.3)

  # IBS kick of a particle at the mean position with the momentum ξ = (0.5, -1.2, 2)./sqrt.(λ) in 
  # the eigenframe (rotated by P), for a coefficient b_coeff = -eps. The expected values are the 3D 
  # integrals of Eq. (25) of the paper (see ibs_quadrature), computed with adaptive cubature
  λ = SA[1e6, 3e7, 1e9]
  J = SA[4.6099990930e-5, -1.87443227553e-4, 1.86291347878e-4]
  D = SA[6.0973414607e-8 7.216498118e-9  -2.825299054e-9;
         7.216498118e-9  1.09279245179e-7 1.0959297875e-8;
         -2.825299054e-9 1.0959297875e-8 1.4583737183e-7]
  P = SMatrix{3,3}(exp([0 -1.1 -0.7; 1.1 0 -0.3; 0.7 0.3 0]))
  function ibs_kicks(T, N, eps, damping, fluctuations; random_node=false, quadrature=BeamTracking.ibs_quadrature(λ...))
    sigma_inv = zeros(6, 6)
    sigma_inv[1:2:5,1:2:5] = [1 0 0; 0 1 0; 0 0 1]
    sigma_inv[2:2:6,2:2:6] = P'*Diagonal(λ)*P
    p0 = P'*(SA[0.5, -1.2, 2.0] ./ sqrt.(λ))
    v = zeros(T, N, 6)
    v[:,2:2:6] .= T.(p0')
    v0 = copy(v)
    b = Bunch(v)
    stats = (1e-3, 1.0, -eps, λ, quadrature, P,
             Tuple(sigma_inv[i,j] for i in 1:6 for j in i:6), zeros(SVector{6}))
    params = (CPU(), Val{damping}(), Val{fluctuations}(), Val{random_node}(), stats, 0, nothing, nothing, 1.0)
    params = BeamTracking.num_lower(T, params)
    kcall = BeamTracking.KernelCall(BeamTracking.ibs_damping_and_diffusion!, params)
    BeamTracking.launch!(b.coords, kcall)
    # tilde_m = 1e-3 and L = 1
    rel_p = 1 + p0[3]
    dt = sqrt(rel_p^2 + 1e-6)/(BeamTracking.C_LIGHT*sqrt(rel_p^2 - p0[1]^2 - p0[2]^2))
    return (b.coords.v .- v0)[:,2:2:6], eps*dt
  end
  Random.seed!(0)
  for T in (Float64, Float32)
    # 9 particles: SIMD vectors and single particles
    dp, eps_dt = ibs_kicks(T, 9, 1e9, true, false)
    @test all(i -> isapprox(dp[i,:]/eps_dt, -P'*J, rtol=1e-5), 1:9)
    dp, eps_dt = ibs_kicks(T, 200000, 1e9, false, true)
    F = cholesky(Symmetric(Matrix(P'*D*P)/2)).L
    @test (F \ (dp'*dp/200000/eps_dt)) / F' ≈ I(3) atol=0.02

    # One random node: the same mean kick (the kicks differ) and diffusion
    dp, eps_dt = ibs_kicks(T, 200001, 1e9, true, false, random_node=true)
    @test !allequal(dp[:,1])
    @test vec(sum(dp, dims=1))/200001/eps_dt ≈ -P'*J rtol=0.01
    dp, eps_dt = ibs_kicks(T, 200000, 1e9, false, true, random_node=true)
    @test (F \ (dp'*dp/200000/eps_dt)) / F' ≈ I(3) atol=0.03
  end

  # Beam statistics tests
  v = [0.1  0.2  0.3  0.4  0.5  0.6;
      -0.2 -0.3 -0.4 -0.5 -0.6 -0.7]
  w = [1.0, 2.0]
  mu = [-0.10000000000000002, -0.13333333333333333, -0.16666666666666666, -0.19999999999999998, -0.2333333333333333, -0.26666666666666666]
  sigma = [0.019999999999999997 0.03333333333333333 0.04666666666666667 0.06                0.07333333333333332 0.08666666666666667; 
           0.03333333333333333  0.05555555555555555 0.07777777777777778 0.09999999999999999 0.12222222222222223 0.14444444444444443; 
           0.04666666666666667  0.07777777777777778 0.1088888888888889  0.13999999999999999 0.1711111111111111  0.20222222222222222; 
           0.06                 0.09999999999999999 0.13999999999999999 0.18                0.21999999999999997 0.26               ; 
           0.07333333333333332  0.12222222222222223 0.1711111111111111  0.21999999999999997 0.26888888888888884 0.3177777777777777 ; 
           0.08666666666666667  0.14444444444444443 0.20222222222222222 0.26                0.3177777777777777  0.37555555555555553]
  mean, cov = BeamTracking.mean_and_cov(v, w, CPU())
  @test mean ≈ mu
  @test cov ≈ sigma
  
  v = [0.1  0.2  0.3  0.4  0.5  0.6;
      -0.2 -0.3 -0.4 -0.5 -0.6 -0.7;
      -0.2 -0.3 -0.4 -0.5 -0.6 -0.7]
  mean, cov = BeamTracking.mean_and_cov(v, nothing, CPU())
  @test mean ≈ mu
  @test cov ≈ sigma

  mean, cov = BeamTracking.mean_and_cov(v, 1e5, CPU())
  @test mean ≈ mu
  @test cov ≈ sigma
end