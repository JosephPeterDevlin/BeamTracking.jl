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
  isnothing(bbp.covariance_strong) && error("The BeamBeamParams of the element have no covariance_strong set")
  # (comparisons of time dependent sizes are false)
  bbp.sigma_z_strong <= 0 && error("sigma_z_strong of BeamBeamParams must be > 0")
  size_x, size_xy, size_y = strong_beam_sizes(bbp.covariance_strong)

  # The solenoid that the interaction is in
  if isnothing(ele.bmultipoleparams)
    Ksol = nothing
    h = nothing
  else
    bm = ele.bmultipoleparams
    length(bm.order) == 1 && first(bm.order) == 0 || error("BeamBeamKick is only compatible with a solenoid in the BMultipoleParams")
    !first(bm.integrated) || error("BeamBeamKick is thin: set Ksol or Bsol of the solenoid instead of the integrated strength")
    # With AlignmentParams the solenoid moves with the strong beam. The alignment transforms are those
    # of a field free region: exact if the solenoids around the element are moved the same way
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

  q = chargeof(bunch.species)
  E_ref = mc2/tilde_m/beta_0
  radiation_params = ele.universalparams.rad_damping ? (q, mc2, E_ref) : nothing
  if isprimitivetype(eltype(bunch.coords.v)) && ele.universalparams.rad_fluctuations
    photon_params = (get_backend(bunch.coords.v), q, mc2, E_ref)
  else
    photon_params = nothing
  end

  nodes = BeamTracking.beam_beam_nodes(Val{tm.order}(), Val{tm.n_steps}())
  params = (radiation_params, photon_params, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, bbp.sigma_z_strong, nodes...)
  return push(kc, make_kernel_call(BeamTracking.beam_beam!, params))
end

# The covariances <x²>, <xy>, <y²> of the strong beam at s, each as the coefficients of 1, s, s^2.
# cov is in the coordinates of the strong beam, turned by pi about y: x and s, and so dy/ds, have
# the opposite sign in those of the element, dx/ds and y the same
@inline function strong_beam_sizes(cov)
  check_covariance(cov)
  size_x = (cov[1,1], -2*cov[1,2], cov[2,2])
  size_y = (cov[3,3], -2*cov[3,4], cov[4,4])
  size_xy = is_coupled(cov) ? (-cov[1,3], cov[1,4] + cov[2,3], -cov[2,4]) : nothing
  return size_x, size_xy, size_y
end

# Without coupling the kernel is faster (much, for a round beam). Only decided for numbers: e.g. the
# zeros of a TPS can have derivatives
is_coupled(cov) = true
is_coupled(cov::SMatrix{4,4,T}) where {T<:AbstractFloat} =
  !(cov[1,3] == 0 && cov[1,4] == 0 && cov[2,3] == 0 && cov[2,4] == 0)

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
