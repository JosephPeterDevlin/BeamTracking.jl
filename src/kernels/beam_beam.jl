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
    beam_beam_nodes(Val(order), Val(n_steps)) -> (zeta, w, w2, w3)

The kicks of the integration through a Gaussian strong beam of rms length 1: the position `zeta`
of each kick, the centroid of the density λ(-2ζ) in its substep, and the integrals of λ(-2ζ) (`w`)
and of its square (`w2`) over the substep, and of its cube over the whole step at the middle kick of the step, 0 at the others (`w3`,
for the variance of the radiation: substeps of the higher orders are negative). The steps are uniform in u = erf(√(2/(order + 1))*ζ) in (-1, 1) (eq. 18), which takes ζ
from -∞ to ∞. Requires a scheme with all its substeps inside the step.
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
  zeta, w, w2, w3 = Float64[], Float64[], Float64[], Float64[]
  for step in 1:n_steps, j in eachindex(ws)
    f_1 = (step - 1 + sum(big, ws[1:j-1]; init=big(0.0)))/n_steps
    f_2 = j == length(ws) ? big(step)/n_steps : (step - 1 + sum(big, ws[1:j]))/n_steps
    xi_1, xi_2 = xi(f_1), xi(f_2)
    push!(w, SpecialFunctions.erf(sqrt(order + 1)*xi_1, sqrt(order + 1)*xi_2)/4) # (eq. 16)
    # ∫ζ*λ(-2ζ)dζ/w: exact for a force that is linear in ζ, unlike the center of the substep in u.
    # The same for the substep backward, so the map of a substep stays symmetric (of even order)
    push!(zeta, (exp(-(order + 1)*big(xi_1)^2) - exp(-(order + 1)*big(xi_2)^2))/(4*sqrt(2*big(pi))*w[end]))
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
  return :($(SVector{N}(zeta)), $(SVector{N}(w)), $(SVector{N}(w2)), $(SVector{N}(w3)))
end


"""
    beam_beam!(i, coords, rad_coeff, backend, fluct_coeff, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, sigma_z, zeta, w, w2, w3)

Thin map of the whole beam-beam interaction at the interaction point (from the plane s = 0 back
to it), of second order kicks at the nodes of `beam_beam_nodes`.

## Arguments
- `rad_coeff`: Radiation damping coefficient (2/3)*r_c*γ_0^3, or `nothing` without it
- `backend`, `fluct_coeff`: Backend of the random numbers, and coefficient of the radiation
               fluctuations 55/(24√3)*r_c*ħc/mc²*γ_0^5, or `nothing` without them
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
- `zeta`, `w`, `w2`, `w3`: See `beam_beam_nodes`
"""
@makekernel fastgtpsa=true function beam_beam!(i, coords::Coords, rad_coeff, backend, fluct_coeff, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, sigma_z, zeta, w, w2, w3)
  n = length(zeta)
  enter_light_cone!(i, coords, tilde_m, a, Ksol, zeta[1]*sigma_z)
  for k in 1:n
    beam_beam_kick!(i, coords, rad_coeff, backend, fluct_coeff, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, zeta[k]*sigma_z, w[k], w2[k]/sigma_z, w3[k]/(sigma_z*sigma_z))
    if k < n
      light_cone_drift!(i, coords, tilde_m, a, Ksol, (zeta[k+1] - zeta[k])*sigma_z)
    end
  end
  exit_light_cone!(i, coords, tilde_m, a, Ksol, zeta[n]*sigma_z)
end


# The transverse kinetic momentum, and P, ps, E and the momentum rel_p = |p| from the coordinates
# on a plane of constant ζ. The particle is lost if it does not move forward
@inline function light_cone_momenta(i, coords::Coords, tilde_m, Ksol)
  @FastGTPSA begin @inbounds begin
    v = coords.v
    if isnothing(Ksol)
      px_k = v[i,PXI]
      py_k = v[i,PYI]
    else
      px_k = v[i,PXI] + v[i,YI] * Ksol / 2
      py_k = v[i,PYI] - v[i,XI] * Ksol / 2
    end
    pt2 = px_k*px_k + py_k*py_k
    P = 1 + v[i,PZI]
    P_1 = one(P)
    good_P = (P > 0)
    P = vifelse(good_P, P, P_1)
    half_diff = (pt2 + tilde_m*tilde_m)/(4*P) # (E - ps)/2
    ps = P - half_diff
    good_momenta = good_P & (ps > 0)
    alive_at_start = (coords.state[i] == STATE_ALIVE)
    coords.state[i] = vifelse(!good_momenta & alive_at_start, STATE_LOST, coords.state[i])
    alive = (coords.state[i] == STATE_ALIVE)
    ps = vifelse(good_momenta, ps, P_1)
    E = P + half_diff
    rel_p = sqrt(ps*ps + pt2)
  end end
  return px_k, py_k, pt2, P, ps, E, rel_p, half_diff, alive
end


# The transverse motion and the spin rotation in the solenoid (or drift) over σ = ∫ds/ps, the
# length per longitudinal momentum
@makekernel fastgtpsa=true function light_cone_transverse!(i, coords::Coords, tilde_m, a, Ksol, px_k, py_k, pt2, ps, rel_p, sigma, alive)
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


# From the plane s = 0 to the plane ζ (eq. 19)
@makekernel fastgtpsa=true function enter_light_cone!(i, coords::Coords, tilde_m, a, Ksol, zeta)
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
  good_momenta = (ps2 > 0) & (rel_p > 0)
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
  # Z = -t = z/β at s = 0, which is the plane ζ = t/2 for this particle
  new_z = v[i,ZI]*E/rel_p
  v[i,ZI]  = vifelse(alive, new_z,  v[i,ZI])
  v[i,PZI] = vifelse(alive, new_pz, v[i,PZI])
  dzeta = zeta + v[i,ZI]/2
  light_cone_drift!(i, coords, tilde_m, a, Ksol, dzeta)
end


# Between two planes of constant ζ (eq. 11), forward or backward
@makekernel fastgtpsa=true function light_cone_drift!(i, coords::Coords, tilde_m, a, Ksol, dzeta)
  v = coords.v
  px_k, py_k, pt2, P, ps, E, rel_p, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  sigma = dzeta/P
  new_z = v[i,ZI] - 2*half_diff*sigma
  light_cone_transverse!(i, coords, tilde_m, a, Ksol, px_k, py_k, pt2, ps, rel_p, sigma, alive)
  v[i,ZI] = vifelse(alive, new_z, v[i,ZI])
end


# From the plane ζ to the plane s = 0 (eq. 21)
@makekernel fastgtpsa=true function exit_light_cone!(i, coords::Coords, tilde_m, a, Ksol, zeta)
  v = coords.v
  px_k, py_k, pt2, P, ps, E, rel_p, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  sigma = -(zeta + v[i,ZI]/2)/ps
  Z = v[i,ZI] - 2*half_diff*sigma
  new_z = Z*rel_p/E
  new_pz = v[i,PZI] - (tilde_m*tilde_m/(E + rel_p) - pt2/(rel_p + ps))/2
  light_cone_transverse!(i, coords, tilde_m, a, Ksol, px_k, py_k, pt2, ps, rel_p, sigma, alive)
  v[i,ZI]  = vifelse(alive, new_z,  v[i,ZI])
  v[i,PZI] = vifelse(alive, new_pz, v[i,PZI])
end


# Kick of the strong beam on the plane ζ (eq. 12), with its spin rotation and radiation damping.
# w, w2: integrals of λ(-2ζ) and of its square over the substep. x, y and Z do not change, so its
# field is the same in all parts
@makekernel fastgtpsa=true function beam_beam_kick!(i, coords::Coords, rad_coeff, backend, fluct_coeff, tilde_m, a, Ksol, h, coeff, size_x, size_xy, size_y, zeta, w, w2, w3)
  v = coords.v
  # The strong beam at the place where the particle meets this plane (hourglass effect)
  s = zeta + v[i,ZI]/2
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
  if !isnothing(rad_coeff)
    K_sol = solenoid_damping(i, coords, rad_coeff, tilde_m, Ksol, dpx, dpy, dP, s)
    beam_beam_radiation!(i, coords, rad_coeff, tilde_m, Ksol, ex, ey, es, bx, by, w/2, w2/2, K_sol/2)
  end

  if isnothing(coords.q)
    light_cone_kick!(i, coords, dpx, dpy, dP)
  else
    light_cone_kick!(i, coords, dpx/2, dpy/2, dP/2)
    beam_beam_spin!(i, coords, tilde_m, a, Ksol, ex, ey, es, bx, by, w)
    light_cone_kick!(i, coords, dpx/2, dpy/2, dP/2)
  end

  if !isnothing(rad_coeff)
    beam_beam_radiation!(i, coords, rad_coeff, tilde_m, Ksol, ex, ey, es, bx, by, w/2, w2/2, K_sol/2)
  end
  if !isnothing(fluct_coeff)
    # (one kick per step)
    if !(w3 == 0)
      beam_beam_fluctuations!(i, coords, backend, fluct_coeff, tilde_m, Ksol, ex, ey, es, bx, by, w3)
    end
  end
end


@makekernel fastgtpsa=true function light_cone_kick!(i, coords::Coords, dpx, dpy, dP)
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
@makekernel fastgtpsa=true function beam_beam_spin!(i, coords::Coords, tilde_m, a, Ksol, ex, ey, es, bx, by, w)
  v = coords.v
  px_k, py_k, pt2, P, ps, E, rel_p, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  c = c_light(eltype(v))
  bs = zero(bx)
  e_vec = (c*ex, c*ey, c*es)
  b_vec = (bx, by, bs)
  # rotate_spin_field! takes pz of the particle, and the length ds = ps*dσ = ps*dζ/P
  pz_lc = v[i,PZI]
  ax = v[i,PXI] - px_k
  ay = v[i,PYI] - py_k
  pz = pz_lc - (tilde_m*tilde_m/(E + rel_p) - pt2/(rel_p + ps))/2
  L = ps*w/P
  g = 0
  v[i,PZI] = vifelse(alive, pz, pz_lc)
  rotate_spin_field!(i, coords, a, g, tilde_m, ax, ay, e_vec, b_vec, L)
  v[i,PZI] = pz_lc
end


# Radiation damping in the field of the strong beam: d(1/|p|) = rad_coeff*F^2 dl along the path
# dl = |p|*dζ/P, as in deterministic_radiation_field!, F the force per |p|. F^2 is that of the strong
# beam (~λ^2: w2) and its cross term with the solenoid (~λ: w). K_sol: that of the solenoid alone
@makekernel fastgtpsa=true function beam_beam_radiation!(i, coords::Coords, rad_coeff, tilde_m, Ksol, ex, ey, es, bx, by, w, w2, K_sol)
  v = coords.v
  px_k, py_k, pt2, P, ps, E, rel_p, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  betax = px_k/rel_p
  betay = py_k/rel_p
  betas = ps/rel_p
  fx, fy, fs = transverse_force(ex, ey, es, bx, by, betax, betay, betas)
  field_2 = (fx*fx + fy*fy + fs*fs)*w2
  if !isnothing(Ksol)
    field_2 = field_2 + 2*Ksol*(fx*betay - fy*betax)*w
  end
  # The momentum changes by the factor 1/(1 + K) = 1 + dr, its direction does not
  K = rad_coeff*rel_p*rel_p/P*field_2 + K_sol
  dr = -K/(1 + K)
  dp2 = rel_p*rel_p*dr*(2 + dr)
  E_new = sqrt(E*E + dp2)
  dE = dp2/(E_new + E)
  new_px = v[i,PXI] + dr*px_k
  new_py = v[i,PYI] + dr*py_k
  new_pz = v[i,PZI] + (dr*ps + dE)/2
  v[i,PXI] = vifelse(alive, new_px, v[i,PXI])
  v[i,PYI] = vifelse(alive, new_py, v[i,PYI])
  v[i,PZI] = vifelse(alive, new_pz, v[i,PZI])
end


# The force perpendicular to the direction beta of the particle
@inline function transverse_force(ex, ey, es, bx, by, betax, betay, betas)
  @FastGTPSA begin
    e_dot_beta = ex*betax + ey*betay + es*betas
    fx = ex - e_dot_beta*betax - betas*by
    fy = ey - e_dot_beta*betay + betas*bx
    fs = es - e_dot_beta*betas + betax*by - betay*bx
  end
  return fx, fy, fs
end


# Radiation fluctuations in the field of the strong beam, as in stochastic_radiation_field!: a
# Gaussian change of |p| of variance fluct_coeff*|p|^4*F^3 dl, F^3 ~ λ^3 (w3), dl = |p|*dζ/P. Without
# the solenoid, whose fluctuations are those of the solenoids around this (thin) element (they
# can't be undone on the way from and to s = 0)
@makekernel fastgtpsa=true function beam_beam_fluctuations!(i, coords::Coords, backend, fluct_coeff, tilde_m, Ksol, ex, ey, es, bx, by, w3)
  v = coords.v
  px_k, py_k, pt2, P, ps, E, rel_p, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  betax = px_k/rel_p
  betay = py_k/rel_p
  betas = ps/rel_p
  fx, fy, fs = transverse_force(ex, ey, es, bx, by, betax, betay, betas)
  field_2 = fx*fx + fy*fy + fs*fs
  field_1 = sqrt(field_2)
  # Unit vector along beta x F (perpendicular to each other)
  good_field = (field_1 > 0)
  field_safe = vifelse(good_field, field_1, one(field_1))
  nx = (betay*fs - betas*fy)/field_safe
  ny = (betas*fx - betax*fs)/field_safe

  rel_p2 = rel_p*rel_p
  sigma = sqrt(fluct_coeff*rel_p2*rel_p2*rel_p/P*field_2*field_1*w3)
  T = float_type(typeof(sigma))
  # (T folded at compile time: no Float64 on GPUs)
  sigma_theta = sqrt(T(13)/T(55))*tilde_m/E
  dp, theta = gaussian_random(backend, sigma, sigma_theta)
  s, c = sincos(theta)
  dpx = dp*(c*betax + s*nx)
  dpy = dp*(c*betay + s*ny)

  # |p| changes by dp, and with it E and ps
  dp2 = dp*(2*rel_p + dp)
  dps2 = dp2 - dpx*(2*px_k + dpx) - dpy*(2*py_k + dpy)
  E2 = E*E + dp2
  ps2 = ps*ps + dps2
  good_momenta = (ps2 > 0) & (rel_p + dp > 0)
  alive_at_start = alive
  coords.state[i] = vifelse(!good_momenta & alive_at_start, STATE_LOST, coords.state[i])
  alive = (coords.state[i] == STATE_ALIVE)
  one_1 = one(ps2)
  dE = dp2/(sqrt(vifelse(good_momenta, E2, one_1)) + E)
  dps = dps2/(sqrt(vifelse(good_momenta, ps2, one_1)) + ps)
  new_px = v[i,PXI] + dpx
  new_py = v[i,PYI] + dpy
  new_pz = v[i,PZI] + (dE + dps)/2
  v[i,PXI] = vifelse(alive, new_px, v[i,PXI])
  v[i,PYI] = vifelse(alive, new_py, v[i,PYI])
  v[i,PZI] = vifelse(alive, new_pz, v[i,PZI])
end


# Radiation damping in the solenoid alone, of a kick (dpx, dpy, dP) at s. The solenoids around this
# (thin) element damp the particle along its paths without the strong beam, incoming to s = 0 and
# outgoing from there, and the transverse kinetic momentum π is constant between the kicks. So the
# rest, ∫rad_coeff*Ksol^2*π^2 ds/ps along the actual path minus that along these two, is (by parts)
# the sum over the kicks of -s times the change of the integrand
@inline function solenoid_damping(i, coords::Coords, rad_coeff, tilde_m, Ksol, dpx, dpy, dP, s)
  isnothing(Ksol) && return zero(s)
  px_k, py_k, pt2, P, ps, E, rel_p, half_diff, alive = light_cone_momenta(i, coords, tilde_m, Ksol)
  @FastGTPSA begin
    # (the change in a form without cancellation)
    dpt2 = dpx*(2*px_k + dpx) + dpy*(2*py_k + dpy)
    P_new = P + dP
    ps_new = P_new - (pt2 + dpt2 + tilde_m*tilde_m)/(4*P_new)
    K = -rad_coeff*Ksol*Ksol*s*(dpt2 - pt2*(ps_new - ps)/ps)/ps_new
  end
  return K
end
