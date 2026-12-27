# Nodes and weights of the 16-point Gauss-Legendre quadrature on (-1, 1) (Golub-Welsch)
const IBS_GAUSS_LEGENDRE = let N = 16
  E = eigen(SymTridiagonal(zeros(N), [k/sqrt(4*k^2 - 1) for k in 1:N-1]))
  SVector{N}(E.values), SVector{N}(2 .* E.vectors[1,:].^2)
end


"""
Computes the quadrature for the integrals over s from 0 to ∞ in the IBS damping vector and 
diffusion tensor of a Gaussian beam (J. P. Devlin and G. H. Hoffstaetter, "Polarization-dependent 
exchange effects in intrabeam scattering", Eq. 28). λ₁ ≤ λ₂ ≤ λ₃ are the eigenvalues 1/cₖ of the 
momentum block of the inverse covariance matrix.

Each column of the result is (W, a₁, a₂, a₃, W/p, F) at one node, where aₖ = 1/(1 + 2s cₖ) and
W = 2π √s √(2c₁a₁ 2c₂a₂ 2c₃a₃) ds. p is the probability of the node when one node is chosen at
random (its share of the trace of the diffusion tensor at the mean momentum, ∝ W Σ aₖ/λₖ), and F
the sum of p up to and including the node.

The nodes are Gauss-Legendre nodes in x, where 2s = √(λ₁λ₃) τ² and 
τ = sinh(α(1+x))/sinh(α(1-x)). This is linear in √s for s << 1/c₁ and in 1/√s for s >> 1/c₃, in 
which the integrands are analytic, and logarithmic between these scales, so few nodes suffice also 
for very different cₖ. The constant in α only affects the convergence.
"""
function ibs_quadrature(λ1::T, λ2::T, λ3::T) where {T}
  ρ1 = sqrt(λ3/λ1)
  ρ2 = sqrt(λ1/λ2)*sqrt(λ3/λ2)
  ρ3 = sqrt(λ1/λ3)
  α = log(λ3/λ1)/8 + T(0.3)
  nodes = map(IBS_GAUSS_LEGENDRE...) do x, w
    sinh_m = sinh(α*T(1 - x))
    τ = sinh(α*T(1 + x))/sinh_m
    dτ = T(w)*α*sinh(2*α)/sinh_m^2
    a1 = 1/(1 + τ^2*ρ1)
    a2 = 1/(1 + τ^2*ρ2)
    a3 = 1/(1 + τ^2*ρ3)
    SVector(4*T(pi)*τ^2*dτ*sqrt(ρ1*a1*ρ2*a2*ρ3*a3), a1, a2, a3)
  end
  quadrature = hcat(nodes...)
  # W/p = Σ(W t)/t at each node, with t = Σ aₖ/λₖ
  t = map((a1, a2, a3) -> a1/λ1 + a2/λ2 + a3/λ3, quadrature[2,:], quadrature[3,:], quadrature[4,:])
  F = cumsum(quadrature[1,:] .* t)
  return vcat(quadrature, (F[end] ./ t)', (F ./ F[end])')
end


"""
Chooses one node of the ibs_quadrature at random and returns its (W/p, a₁, a₂, a₃), for the
number type of the first argument.
"""
@inline function random_ibs_node(::T, quadrature) where {T}
  u = rand(T)
  n = 1
  for j in 1:size(quadrature, 2)-1
    n += @inbounds(u >= quadrature[6,j])
  end
  return @inbounds (quadrature[5,n], quadrature[2,n], quadrature[3,n], quadrature[4,n])
end


"""
See random_ibs_node, but for SIMD vectors (one node per lane).
"""
@inline function random_ibs_node(::SIMD.Vec{N,T}, quadrature) where {N,T}
  r = ntuple(i -> random_ibs_node(zero(T), quadrature), Val(N))
  return ntuple(k -> SIMD.Vec(ntuple(i -> r[i][k], Val(N))), Val(4))
end
