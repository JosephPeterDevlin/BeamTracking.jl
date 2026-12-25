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

Each column of the result is (W, a₁, a₂, a₃) at one node, where aₖ = 1/(1 + 2s cₖ) and
W = 2π √s √(2c₁a₁ 2c₂a₂ 2c₃a₃) ds. 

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
  return hcat(nodes...)
end
