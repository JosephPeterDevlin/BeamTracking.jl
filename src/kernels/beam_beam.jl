#
# Weak-strong beam-beam interaction with a Gaussian strong beam, by symplectic integration with
# the light-cone variable ζ = (s + ct)/2 as the independent variable (J. P. Devlin and G. H.
# Hoffstaetter, "Higher-order explicit symplectic integrators for weak-strong beam-beam
# simulations"; numbers of equations below are its), with these generalizations: a longitudinal
# solenoid field, and the mass of the weak particle.
#
# The strong beam moves with -c, so its potentials are φ and As = -φ. With π the transverse kinetic
# momentum (canonical minus the vector potential of the solenoid), E and ps the energy and the
# longitudinal momentum of the particle (without potential), all over P0 (c = 1), and t the time
# from the crossing of the reference particle at the interaction point s = 0, E - φ_tot etc.
# combine to the Hamiltonian
#   K = (π² + tilde_m²)/(2*P) + 2*φ,   P = (E + ps)/2,
# for the canonical pairs (x, px), (y, py) and (Z = s - t, P). P is a constant of the motion
# without φ, and (E - ps)/2 = (π² + tilde_m²)/(4*P) also with φ: E and ps follow from π and P.
# The first part of K is the exact motion in the solenoid: dx/dσ = π and dt/dσ = E, with
# dσ = dζ/P. Eq. (5) is tilde_m = 0 and no solenoid.
#
# Between enter_light_cone! and exit_light_cone! the coordinates of a particle are (x, px, y, py,
# Z, P - 1) on a plane of constant ζ instead of (x, px, y, py, z, pz) on one of constant s (also
# those of a particle lost there).

"""
    beam_beam_nodes(Val(order), Val(n_steps)) -> (zeta, zeta_c, w, w2, w3)

The kicks of the integration through a Gaussian strong beam of rms length 1: the position `zeta`
of each kick, the center of its substep in u, the centroid `zeta_c` of the density λ(-2ζ) in the
substep, the integrals of λ(-2ζ) (`w`) and of its square (`w2`) over the substep, and of its cube
over the whole step at the middle kick of the step, 0 at the others (`w3`, for the variance of the
radiation: substeps of the higher orders are negative). The steps are uniform in
u = erf(√(2/(order + 1))*ζ) in (-1, 1) (eq. 18), which takes ζ from -∞ to ∞. Requires a scheme with all its substeps inside the step.
"""
@generated function beam_beam_nodes(::Val{order}, ::Val{n_steps}) where {order,n_steps}
  if order == 2
    ws = [1.0]
  elseif order == 4
    w0, w1 = _ORDER_FOUR_OPT
    ws = [w1, w1, w0, w1, w1]
  else
    c = collect(order == 6 ? _ORDER_SIX_OPT : order == 8 ? _ORDER_EIGHT_OPT : _ORDER_TEN)
    ws = [reverse(c[2:end]); c]
  end
  # ζ*√(2/(order + 1)) = erfinv(u) at the fraction f = (u + 1)/2 of the integration region
  # (precise also near its ends)
  xi(f) = f < 1/2 ? -SpecialFunctions.erfcinv(Float64(2*f)) :
                     SpecialFunctions.erfcinv(Float64(2*(1 - f)))
  zeta, zeta_c, w, w2, w3 = Float64[], Float64[], Float64[], Float64[], Float64[]
  for step in 1:n_steps, j in eachindex(ws)
    f_1 = (step - 1 + sum(big, ws[1:j-1]; init=big(0.0)))/n_steps
    f_2 = j == length(ws) ? big(step)/n_steps : (step - 1 + sum(big, ws[1:j]))/n_steps
    xi_1, xi_2 = xi(f_1), xi(f_2)
    push!(zeta, sqrt((order + 1)/2)*xi((f_1 + f_2)/2))
    push!(w, SpecialFunctions.erf(sqrt(order + 1)*xi_1, sqrt(order + 1)*xi_2)/4) # (eq. 16)
    # ∫ζ*λ(-2ζ)dζ/w: with the field there the kick, an integral over ζ at constant x, y and Z, is
    # exact for a U that is linear in ζ. The same for the substep backward, so the map of a substep
    # stays symmetric (of even order)
    push!(zeta_c, (exp(-(order + 1)*big(xi_1)^2) - exp(-(order + 1)*big(xi_2)^2))/(4*sqrt(2*big(pi))*w[end]))
    push!(w2, SpecialFunctions.erf(sqrt(2*(order + 1))*xi_1, sqrt(2*(order + 1))*xi_2)/(8*sqrt(pi)))
    if 2*j - 1 == length(ws)
      # (the ends of the step)
      x_1, x_2 = sqrt(3*(order + 1)) .* (xi(big(step - 1)/n_steps), xi(big(step)/n_steps))
      push!(w3, SpecialFunctions.erf(x_1, x_2)*sqrt(pi/6)/2/(2*pi)^(3/2))
    else
      push!(w3, 0.0)
    end
  end
  N = length(zeta)
  return :($(SVector{N}(zeta)), $(SVector{N}(zeta_c)), $(SVector{N}(w)), $(SVector{N}(w2)), $(SVector{N}(w3)))
end


"""
    beam_beam!(i, coords, radiation_params, photon_params, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, sigma_z, zeta, zeta_c, w, w2, w3)

Thin map of the whole beam-beam interaction at the interaction point (from the plane s = 0 back
to it), of second order kicks at the nodes of `beam_beam_nodes`.

## Arguments
- `radiation_params`: (q, mc2, E_ref) for the radiation damping, or `nothing` without it
- `photon_params`: (backend, q, mc2, E_ref) for the radiation fluctuations, or `nothing` without them
- `tilde_m`:   1/(βγ)_0
- `a`:         Anomalous magnetic moment
- `Ksol`:      Normalized solenoid strength, or `nothing` without solenoid
- `h`:         Half of the normalized solenoid strength for the strong beam (its Larmor frame turns
               by -h*s), or `nothing` without solenoid
- `coeff`:     N*q_strong/(4π*ε_0*c*p_over_q_ref): φ = coeff*U*λ, U the potential of
               `gaussian_beam_derivatives`, λ the longitudinal density of the strong beam
- `size_x`, `size_xy`, `size_y`: Covariances <x²>, <xy>, <y²> of the strong beam (`size_xy` is
               `nothing` without coupling) as functions of s: (c_0, c_1, c_2) of
               c_0 + c_1*s + c_2*s^2, in the solenoid c_0*C^2 + c_1*C*S + c_2*S^2 in its Larmor
               frame, C = cos(h*s), S = sin(h*s)/h
- `sigma_z`:   Rms length of the strong beam
- `zeta`, `zeta_c`, `w`, `w2`, `w3`: See `beam_beam_nodes`
"""
@makekernel fasttpsa=true function beam_beam!(i, coords::Coords, radiation_params, photon_params, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, sigma_z, zeta, zeta_c, w, w2, w3)
  n = length(zeta)
  # Drift-kick-drift substeps, the drifts between two kicks merged into one
  enter_light_cone!(i, coords, tilde_m, a, Ksol, zeta[1]*sigma_z)
  for k in 1:n
    beam_beam_kick!(i, coords, radiation_params, photon_params, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, zeta[k]*sigma_z, zeta_c[k]*sigma_z, w[k], w2[k]/sigma_z, w3[k]/(sigma_z*sigma_z), !(w3[k] == 0))
    if k < n
      light_cone_drift!(i, coords, tilde_m, a, Ksol, (zeta[k+1] - zeta[k])*sigma_z)
    end
  end
  exit_light_cone!(i, coords, tilde_m, a, Ksol, zeta[n]*sigma_z)
end


# The transverse kinetic momentum, and P, ps, E, the momentum rel_p = |p| and pz = |p| - 1 from the
# coordinates on a plane of constant ζ. The particle is lost if it does not move forward.
@inline function light_cone_momenta(i, coords::Coords, tilde_m, Ksol)
  @FastTPSA begin @inbounds begin
    v = coords.v
    if isnothing(Ksol)
      px_k = v[i,PXI]
      py_k = v[i,PYI]
    else
      px_k = v[i,PXI] + v[i,YI] * Ksol / 2
      py_k = v[i,PYI] - v[i,XI] * Ksol / 2
    end
    pt2 = px_k*px_k + py_k*py_k
    tilde_m2 = tilde_m*tilde_m
    P = 1 + v[i,PZI]
    P_1 = one(P)
    good_P = (scalar(P) > 0)
    P = vifelse(good_P, P, P_1)
    half_diff = (pt2 + tilde_m2)/(4*P) # (E - ps)/2
    ps = P - half_diff
    good_momenta = good_P & (scalar(ps) > 0)
    alive_at_start = (coords.state[i] == STATE_ALIVE)
    coords.state[i] = vifelse(!good_momenta & alive_at_start, STATE_LOST, coords.state[i])
    alive = (coords.state[i] == STATE_ALIVE)
    ps = vifelse(good_momenta, ps, P_1)
    E = P + half_diff
    rel_p = sqrt(ps*ps + pt2)
    # Eq. (21d) is E - 1 = P - 1 + half_diff, and E - |p| = tilde_m^2/(E + |p|)
    pz = v[i,PZI] + half_diff - tilde_m2/(E + rel_p)
  end end
  return px_k, py_k, pt2, P, ps, E, rel_p, pz, half_diff, alive
end


# The transverse motion and the spin rotation in the solenoid (or drift) over σ = ∫ds/ps, the
# length per longitudinal momentum
@makekernel fasttpsa=true function light_cone_transverse!(i, coords::Coords, tilde_m, a, Ksol, px_k, py_k, pt2, ps, rel_p, sigma, alive)
  v = coords.v
  if isnothing(Ksol)
    new_x = v[i,XI] + v[i,PXI]*sigma
    new_y = v[i,YI] + v[i,PYI]*sigma
    v[i,XI] = vifelse(alive, new_x, v[i,XI])
    v[i,YI] = vifelse(alive, new_y, v[i,YI])
  else
    # x, y turn about the center of the gyration, the canonical momentum follows
    arg = Ksol*sigma
    s_over_ks = sigma*sincu(arg)
    cm_over_ks = arg*sigma*one_cos_norm(arg)
    dx = s_over_ks*px_k + cm_over_ks*py_k
    dy = s_over_ks*py_k - cm_over_ks*px_k
    # dπx = Ksol*dy, dπy = -Ksol*dx, and px = πx - Ksol*y/2, py = πy + Ksol*x/2
    new_x = v[i,XI] + dx
    new_y = v[i,YI] + dy
    new_px = v[i,PXI] + Ksol*dy/2
    new_py = v[i,PYI] - Ksol*dx/2
    v[i,XI]  = vifelse(alive, new_x,  v[i,XI])
    v[i,PXI] = vifelse(alive, new_px, v[i,PXI])
    v[i,YI]  = vifelse(alive, new_y,  v[i,YI])
    v[i,PYI] = vifelse(alive, new_py, v[i,PYI])
    if !isnothing(coords.q)
      L = ps*sigma
      rel_p2 = rel_p*rel_p
      solenoid_spin!(i, coords, Ksol, tilde_m, a, L, arg, px_k, py_k, pt2, rel_p, rel_p2, alive)
    end
  end
end


# From pz of the particle to P - 1. Returns E and |p|
@inline function to_light_cone!(i, coords::Coords, tilde_m, Ksol)
  @FastTPSA begin @inbounds begin
    v = coords.v
    if isnothing(Ksol)
      px_k = v[i,PXI]
      py_k = v[i,PYI]
    else
      px_k = v[i,PXI] + v[i,YI] * Ksol / 2
      py_k = v[i,PYI] - v[i,XI] * Ksol / 2
    end
    rel_p = 1 + v[i,PZI]
    pt2 = px_k*px_k + py_k*py_k
    ps2 = rel_p*rel_p - pt2
    good_momenta = (scalar(ps2) > 0) & (scalar(rel_p) > 0)
    alive_at_start = (coords.state[i] == STATE_ALIVE)
    coords.state[i] = vifelse(!good_momenta & alive_at_start, STATE_LOST, coords.state[i])
    alive = (coords.state[i] == STATE_ALIVE)
    ps2_1 = one(ps2)
    ps = sqrt(vifelse(good_momenta, ps2, ps2_1))
    rel_p = vifelse(good_momenta, rel_p, ps2_1)
    tilde_m2 = tilde_m*tilde_m
    E = sqrt(rel_p*rel_p + tilde_m2)

    # P - 1 = pz + ((E - |p|) - (|p| - ps))/2
    new_pz = v[i,PZI] + (tilde_m2/(E + rel_p) - pt2/(rel_p + ps))/2
    v[i,PZI] = vifelse(alive, new_pz, v[i,PZI])
  end end
  return E, rel_p
end


# From the plane s = 0 to the plane ζ (eq. 19)
@makekernel fasttpsa=true function enter_light_cone!(i, coords::Coords, tilde_m, a, Ksol, zeta)
  v = coords.v
  E, rel_p = to_light_cone!(i, coords, tilde_m, Ksol)
  alive = (coords.state[i] == STATE_ALIVE)
  # Z = -t = z/β at s = 0, which is the plane ζ = t/2 for this particle
  new_z = v[i,ZI]*E/rel_p
  v[i,ZI] = vifelse(alive, new_z, v[i,ZI])
  dzeta = zeta + v[i,ZI]/2
  light_cone_drift!(i, coords, tilde_m, a, Ksol, dzeta)
end


# Between two planes of constant ζ (eq. 11), forward or backward
@makekernel fasttpsa=true function light_cone_drift!(i, coords::Coords, tilde_m, a, Ksol, dzeta)
  v = coords.v
  px_k, py_k, pt2, P, ps, E, rel_p, pz, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  sigma = dzeta/P
  new_z = v[i,ZI] - 2*half_diff*sigma
  light_cone_transverse!(i, coords, tilde_m, a, Ksol, px_k, py_k, pt2, ps, rel_p, sigma, alive)
  v[i,ZI] = vifelse(alive, new_z, v[i,ZI])
end


# From the plane ζ to the plane s = 0 (eq. 21)
@makekernel fasttpsa=true function exit_light_cone!(i, coords::Coords, tilde_m, a, Ksol, zeta)
  v = coords.v
  px_k, py_k, pt2, P, ps, E, rel_p, pz, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  sigma = -(zeta + v[i,ZI]/2)/ps
  Z = v[i,ZI] - 2*half_diff*sigma
  new_z = Z*rel_p/E
  light_cone_transverse!(i, coords, tilde_m, a, Ksol, px_k, py_k, pt2, ps, rel_p, sigma, alive)
  v[i,ZI]  = vifelse(alive, new_z, v[i,ZI])
  v[i,PZI] = vifelse(alive, pz, v[i,PZI])
end


# Kick of the strong beam on the plane ζ (eq. 12), with its spin rotation and radiation damping.
# w, w2: integrals of λ(-2ζ) and of its square over the substep, zeta_c: the centroid of λ(-2ζ) in
# it, for the integral of the field. x, y and Z do not change, so its field is the same in all parts. The radiation fluctuations of the whole step (w3) are in the
# center of its `middle` kick: after the kick, with which they do not commute, they would be of
# first order only
@makekernel fasttpsa=true function beam_beam_kick!(i, coords::Coords, radiation_params, photon_params, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, zeta, zeta_c, w, w2, w3, middle)
  v = coords.v
  # The strong beam at the place where the particle meets the centroid (hourglass effect)
  s = zeta_c + v[i,ZI]/2
  if isnothing(h)
    x = v[i,XI]
    y = v[i,YI]
    sigma_xx = size_x[1] + s*(size_x[2] + s*size_x[3])
    sigma_yy = size_y[1] + s*(size_y[2] + s*size_y[3])
    dsigma_xx = size_x[2] + 2*s*size_x[3]
    dsigma_yy = size_y[2] + 2*s*size_y[3]
    if !isnothing(size_xy)
      sigma_xy = size_xy[1] + s*(size_xy[2] + s*size_xy[3])
      dsigma_xy = size_xy[2] + 2*s*size_xy[3]
    end
  else
    # In the solenoid: focused in the Larmor frame (x, y), where the
    # field does not couple its planes
    hs = h*s
    sin_hs, cos_hs = sincos(hs)
    x = cos_hs*v[i,XI] - sin_hs*v[i,YI]
    y = sin_hs*v[i,XI] + cos_hs*v[i,YI]
    S = s*sincu(hs)
    dC = -h*sin_hs
    sigma_xx = cos_hs*(cos_hs*size_x[1] + S*size_x[2]) + S*S*size_x[3]
    sigma_yy = cos_hs*(cos_hs*size_y[1] + S*size_y[2]) + S*S*size_y[3]
    dsigma_xx = 2*cos_hs*(dC*size_x[1] + S*size_x[3]) + (cos_hs*cos_hs + dC*S)*size_x[2]
    dsigma_yy = 2*cos_hs*(dC*size_y[1] + S*size_y[3]) + (cos_hs*cos_hs + dC*S)*size_y[2]
    if !isnothing(size_xy)
      sigma_xy = cos_hs*(cos_hs*size_xy[1] + S*size_xy[2]) + S*S*size_xy[3]
      dsigma_xy = 2*cos_hs*(dC*size_xy[1] + S*size_xy[3]) + (cos_hs*cos_hs + dC*S)*size_xy[2]
    end
  end
  # Its fields, divided by λ (c = 1): E = -∇φ - ∂As/∂t and B = ∇×As, As = -φ. The derivatives of λ
  # cancel in Es, and ∂U/∂sigma_xx = U_xx/2
  if isnothing(size_xy)
    U_x, U_y, U_xx, U_yy = gaussian_beam_derivatives(x, y, sigma_xx, sigma_yy)
    U_s = (dsigma_xx*U_xx + dsigma_yy*U_yy)/2
  else
    U_x, U_y, U_s = coupled_beam_derivatives(x, y, sigma_xx, sigma_xy, sigma_yy, dsigma_xx, dsigma_xy, dsigma_yy)
  end
  if !isnothing(h)
    # The Larmor frame turns: ∂x/∂s = -h*y, ∂y/∂s = h*x
    U_s = U_s + h*(x*U_y - y*U_x)
    U_x_lab = cos_hs*U_x + sin_hs*U_y
    U_y = cos_hs*U_y - sin_hs*U_x
    U_x = U_x_lab
  end
  ex = -coeff*U_x
  ey = -coeff*U_y
  es = -coeff*U_s
  bx = ey
  by = -ex

  dpx = 2*w*ex
  dpy = 2*w*ey
  dP = w*es
  if !isnothing(radiation_params)
    # The place of the kick, between the drifts
    s_kick = zeta + v[i,ZI]/2
    beam_beam_damping!(i, coords, radiation_params, tilde_m, Ksol, ex, ey, es, bx, by, w/2, w2/2, s_kick)
  end

  if !isnothing(photon_params) && middle
    light_cone_kick!(i, coords, dpx/2, dpy/2, dP/2)
    if !isnothing(coords.q)
      beam_beam_spin!(i, coords, tilde_m, a, Ksol, ex, ey, es, bx, by, w/2)
    end
    beam_beam_fluctuations!(i, coords, photon_params, tilde_m, Ksol, ex, ey, es, bx, by, w3)
    if !isnothing(coords.q)
      beam_beam_spin!(i, coords, tilde_m, a, Ksol, ex, ey, es, bx, by, w/2)
    end
    light_cone_kick!(i, coords, dpx/2, dpy/2, dP/2)
  elseif isnothing(coords.q)
    light_cone_kick!(i, coords, dpx, dpy, dP)
  else
    light_cone_kick!(i, coords, dpx/2, dpy/2, dP/2)
    beam_beam_spin!(i, coords, tilde_m, a, Ksol, ex, ey, es, bx, by, w)
    light_cone_kick!(i, coords, dpx/2, dpy/2, dP/2)
  end

  if !isnothing(radiation_params)
    beam_beam_damping!(i, coords, radiation_params, tilde_m, Ksol, ex, ey, es, bx, by, w/2, w2/2, -s_kick)
  end
end


@makekernel fasttpsa=true function light_cone_kick!(i, coords::Coords, dpx, dpy, dP)
  v = coords.v
  alive = (coords.state[i] == STATE_ALIVE)
  new_px = v[i,PXI] + dpx
  new_py = v[i,PYI] + dpy
  new_pz = v[i,PZI] + dP
  v[i,PXI] = vifelse(alive, new_px, v[i,PXI])
  v[i,PYI] = vifelse(alive, new_py, v[i,PYI])
  v[i,PZI] = vifelse(alive, new_pz, v[i,PZI])
end


# Spin rotation in the field of the strong beam (that of the solenoid is in light_cone_transverse!)
@makekernel fasttpsa=true function beam_beam_spin!(i, coords::Coords, tilde_m, a, Ksol, ex, ey, es, bx, by, w)
  v = coords.v
  bs = zero(bx)
  e_vec = (ex, ey, es)
  b_vec = (bx, by, bs)
  pz_lc = v[i,PZI]
  ax, ay, ps, P = from_light_cone!(i, coords, tilde_m, Ksol)
  g = 0
  rotate_spin_field!(i, coords, a, g, tilde_m, ax, ay, e_vec, b_vec, ps*w/P)
  v[i,PZI] = pz_lc
end


# The functions of radiation.jl and spin.jl need pz to be the relative momentum deviation.
# Returns the vector potential, ps and P, for lengths ds = ps*dζ/P
@inline function from_light_cone!(i, coords::Coords, tilde_m, Ksol)
  v = coords.v
  px_k, py_k, pt2, P, ps, E, rel_p, pz, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  @FastTPSA begin @inbounds begin
    ax = v[i,PXI] - px_k
    ay = v[i,PYI] - py_k
    v[i,PZI] = vifelse(alive, pz, v[i,PZI])
  end end
  return ax, ay, ps, P
end


# Radiation damping in the field of the strong beam (e, b)*λ over half of a kick at s, w and w2 the
# integrals of λ and λ^2. With the solenoid b_sol, the integral of the square of the field is
#   w2*|(e, b) + (w/w2)*b_sol|^2 - (w^2/w2)*|b_sol|^2.
# The solenoids around this (thin) element damp the particle along its paths without the strong beam,
# to s = 0 and from there. A kick at s changes the path between s and 0: s_sol = s before the kick and
# -s after it replace one by the other (a negative length undoes the damping)
@makekernel fasttpsa=true function beam_beam_damping!(i, coords::Coords, radiation_params, tilde_m, Ksol, ex, ey, es, bx, by, w, w2, s_sol)
  q, mc2, E_ref = radiation_params
  e_vec = (ex, ey, es)
  zero_0 = zero(bx)
  ax, ay, ps, P = from_light_cone!(i, coords, tilde_m, Ksol)
  if isnothing(Ksol)
    deterministic_radiation_field!(i, coords, q, mc2, E_ref, 0, ax, ay, e_vec, (bx, by, zero_0), ps*w2/P)
  else
    ratio = w/w2
    bs = ratio*Ksol + zero_0
    deterministic_radiation_field!(i, coords, q, mc2, E_ref, 0, ax, ay, e_vec, (bx, by, bs), ps*w2/P)
    deterministic_radiation_field!(i, coords, q, mc2, E_ref, 0, ax, ay, (zero_0, zero_0, zero_0),
                                   (zero_0, zero_0, Ksol + zero_0), s_sol - ps*w*ratio/P)
  end
  to_light_cone!(i, coords, tilde_m, Ksol)
end


# Radiation fluctuations in the field of the strong beam, w3 the integral of λ^3. Without the
# solenoid, whose fluctuations are those of the solenoids around this (thin) element (they can't be
# undone on the way from and to s = 0)
@makekernel fasttpsa=true function beam_beam_fluctuations!(i, coords::Coords, photon_params, tilde_m, Ksol, ex, ey, es, bx, by, w3)
  backend, q, mc2, E_ref = photon_params
  ax, ay, ps, P = from_light_cone!(i, coords, tilde_m, Ksol)
  stochastic_radiation_field!(i, coords, backend, q, mc2, E_ref, 0, ax, ay, (ex, ey, es),
                              (bx, by, zero(bx)), ps*w3/P)
  to_light_cone!(i, coords, tilde_m, Ksol)
end