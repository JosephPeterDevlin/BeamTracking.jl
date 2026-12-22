@inline function body(tm::BeamBeamKick, kc, bunch, ele)
  p_over_q_ref = ele.ref.p_over_q_ref
  isnothing(ele.emultipoleparams) || error("BeamBeamKick is not compatible with elements containing EMultipoleParams. For an electric dipole, try Exact instead")
  isnothing(ele.bendparams) || error("BeamBeamKick is not compatible with elements containing BendParams. Try BendKick instead")
  isnothing(ele.mapparams) || error("BeamBeamKick is not compatible with elements containing MapParams. Try Exact instead")
  isnothing(ele.patchparams) || error("BeamBeamKick is not compatible with elements containing PatchParams. Try Exact instead")
  isnothing(ele.fourpotentialparams) || error("BeamBeamKick is not compatible with elements containing FourPotentialParams. Try Implicit instead")
  isnothing(ele.rfparams) || error("BeamBeamKick is not compatible with elements containing RFParams. Try SolenoidKick or DriftKick instead")
  isnothing(ele.emfieldparams) || error("BeamBeamKick is not compatible with elements containing EMFieldParams. Try RK4 instead")
  ele.universalparams.L == 0 || error("BeamBeamKick is only compatible with zero length elements (the interaction is a thin map at the interaction point). Try L = 0 instead")

  # Nothing in the element, which is thin
  bbp = ele.beambeamparams
  isnothing(bbp) && return kc
  isnullspecies(bbp.species_strong) && error("The BeamBeamParams of the element have no species_strong set")
  # (comparisons of time dependent sizes are false)
  bbp.sigma_z_strong <= 0 && error("sigma_z_strong of BeamBeamParams must be > 0")
  size_x, size_xy, size_y = strong_beam_sizes(bbp, bbp.covariance_strong)

  # The solenoid that the interaction is in
  if isnothing(ele.bmultipoleparams)
    Ksol = nothing
    h = nothing
  else
    bm = ele.bmultipoleparams
    length(bm.order) == 1 && first(bm.order) == 0 || error("BeamBeamKick is only compatible with a solenoid in the BMultipoleParams")
    !first(bm.integrated) || error("BeamBeamKick is thin: set Ksol or Bsol of the solenoid instead of the integrated strength")
    # (the alignment transforms are those of a field free region)
    isnothing(ele.alignmentparams) || error("BeamBeamKick is not compatible with elements containing both a solenoid and AlignmentParams")
    Ksol = strengths(ele)[1][1]
    # Half of the solenoid strength for the strong beam, which moves with -s: x'' = 2h*y',
    # y'' = -2h*x' as functions of s, like Ksol for the tracked beam
    h = -Ksol*p_over_q_ref/(2*Beamlines.E_to_R(bbp.species_strong, bbp.E_strong))
  end

  tilde_m, _, beta_0 = drift_params(ele)
  mc2 = massof(bunch.species)
  a = gyromagnetic_anomaly(bunch.species)

  # The potential of the strong beam over p_over_q_ref*c
  coeff = bbp.n_particles_strong*chargeof(bbp.species_strong)/(4*pi*EPS_0*C_LIGHT)/p_over_q_ref

  # Radiation coefficients of deterministic_radiation_field! and stochastic_radiation_field!, in
  # Float64
  q = chargeof(bunch.species)
  gamma_0 = 1/tilde_m/beta_0
  if ele.universalparams.rad_damping
    rad_coeff = 2/3/(4*pi*EPS_0)*(q*q)/mc2*(gamma_0*gamma_0*gamma_0)
  else
    rad_coeff = nothing
  end
  if isprimitivetype(eltype(bunch.coords.v)) && ele.universalparams.rad_fluctuations
    backend = get_backend(bunch.coords.v)
    fluct_coeff = 55/(24*sqrt(3))/(4*pi*EPS_0)*H_BAR*C_LIGHT*(q*q)/(mc2*mc2)*
                  (gamma_0*gamma_0*gamma_0*gamma_0*gamma_0)
  else
    backend = nothing
    fluct_coeff = nothing
  end

  nodes = BeamTracking.beam_beam_nodes(Val{tm.order}(), Val{tm.n_steps}())
  params = (rad_coeff, backend, fluct_coeff, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, bbp.sigma_z_strong, nodes...)
  return push(kc, make_kernel_call(BeamTracking.beam_beam!, params))
end

# The covariances <x²>, <xy>, <y²> of the strong beam at s, each as the coefficients of 1, s, s^2
@inline function strong_beam_sizes(bbp, ::Nothing)
  (bbp.sigma_x_strong <= 0 || bbp.sigma_y_strong <= 0) &&
    error("sigma_x_strong and sigma_y_strong of BeamBeamParams must be > 0 (or set covariance_strong)")
  size_x = strong_beam_size(bbp.sigma_x_strong, bbp.beta_x_strong, bbp.alpha_x_strong)
  size_y = strong_beam_size(bbp.sigma_y_strong, bbp.beta_y_strong, bbp.alpha_y_strong)
  return size_x, nothing, size_y
end

@inline function strong_beam_sizes(bbp, cov)
  (bbp.sigma_x_strong == 0 && bbp.sigma_y_strong == 0 && bbp.beta_x_strong == Inf &&
   bbp.beta_y_strong == Inf && bbp.alpha_x_strong == 0 && bbp.alpha_y_strong == 0) ||
    error("covariance_strong of BeamBeamParams replaces sigma_x_strong, sigma_y_strong, and the beta and alpha of the strong beam, which must not be set together with it")
  check_covariance(cov)
  size_x = (cov[1,1], 2*cov[1,2], cov[2,2])
  size_xy = (cov[1,3], cov[1,4] + cov[2,3], cov[2,4])
  size_y = (cov[3,3], 2*cov[3,4], cov[4,4])
  return size_x, size_xy, size_y
end

check_covariance(cov) = nothing # (e.g. time dependent)
function check_covariance(cov::SMatrix{4,4,T}) where {T<:AbstractFloat}
  # In units of the rms values: symmetric and not negative up to rounding, with a finite size
  scale = map(x -> x > 0 ? 1/sqrt(x) : one(x), diag(cov))
  corr = scale .* cov .* scale'
  tol = sqrt(eps(T))
  all(x -> abs(x) <= tol, corr - corr') || error("covariance_strong of BeamBeamParams must be symmetric")
  (cov[1,1] > 0 && cov[3,3] > 0 && abs(corr[1,3]) < 1 && isposdef(Symmetric(corr + tol*I))) ||
    error("covariance_strong of BeamBeamParams must be a covariance matrix (no negative eigenvalues), with nonzero sizes in x and y")
  return nothing
end

# Variance of the strong beam at s, sigma^2*(1 - 2*alpha*s/beta + (1 + alpha^2)*(s/beta)^2), as
# the coefficients of 1, s, s^2
@inline function strong_beam_size(sigma, beta, alpha)
  sigma2 = sigma*sigma
  return (sigma2, -2*alpha/beta*sigma2, (1 + alpha*alpha)/(beta*beta)*sigma2)
end
