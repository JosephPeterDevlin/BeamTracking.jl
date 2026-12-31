# The transverse field of a two-dimensional Gaussian charge distribution (Bassetti-Erskine)

# Coefficients a_1, ..., a_N and L of Weideman's rational approximation of the Faddeeva function,
# w(z) = 2*p(Z)/(L - iz)^2 + 1/(√π*(L - iz)), Z = (L + iz)/(L - iz), p(Z) = Σ a_n*Z^(n-1)
# (SIAM J. Numer. Anal. 31, 1497 (1994)): a discrete Fourier transform of 4N points
function _weideman_coefficients(N)
  M = 2*N
  L = sqrt(N/sqrt(big(2)))
  theta = [k*big(pi)/M for k in -M+1:M-1]
  t = [L*tan(th/2) for th in theta]
  f = [(L^2 + x^2)*exp(-x^2) for x in t]
  a = [sum(f[k]*cos(n*theta[k]) for k in eachindex(f))/(2*M) for n in 1:N]
  return a, L
end

"""
    faddeeva(x, y) -> (real(w), imag(w))

The Faddeeva function `w(z) = exp(-z^2)*erfc(-iz)` of `z = x + iy` in the upper half plane
(`y >= 0`), within 8 eps. By a rational function of x and y without branches, so also for
`SIMD.Vec`s and ForwardDiff Duals.
"""
@inline faddeeva(x, y) = _faddeeva_rational(x, y, Val{float_type(typeof(x))}())

# For TPSs erfcx(-iz) = w(z) of the TPSA package is faster: GTPSA's ~30x, but its coefficients lose
# digits with |z| (order 3: 2e-11 at |z| = 4, 5e-10 at 6) and are wrong for |z| >= 8 (orders >= 3)
function faddeeva(x::AbstractTPS, y::AbstractTPS)
  if scalar(x)^2 + scalar(y)^2 < 16
    w = SpecialFunctions.erfcx(y - im*x)
    return real(w), imag(w)
  else
    return _faddeeva_rational(x, y, Val{float_type(typeof(x))}())
  end
end

# (TS as an argument: the generator does not see the methods of a TPSA package)
@generated function _faddeeva_rational(x, y, ::Val{TS}) where {TS}
  a, L = _weideman_coefficients(TS == Float64 ? 40 : 16)
  a = TS.(a)
  L = TS(L)
  inv_sqrtpi = TS(1/sqrt(big(pi)))
  horner = Expr(:block)
  for n in length(a)-1:-1:1
    push!(horner.args, quote
      p_new = p_re*Z_re - p_im*Z_im + $(a[n])
      p_im = p_re*Z_im + p_im*Z_re
      p_re = p_new
    end)
  end
  return quote
    @FastTPSA begin
      # inv = 1/(L - iz)
      l_plus = $L + y
      l_minus = $L - y
      den = 1/(l_plus*l_plus + x*x)
      inv_re = l_plus*den
      inv_im = x*den
      Z_re = l_minus*inv_re - x*inv_im
      Z_im = l_minus*inv_im + x*inv_re
      p_re = $(a[end]) + 0*x
      p_im = 0*x
      $horner
      # w = (2*p*inv + 1/√π)*inv
      q_re = 2*(p_re*inv_re - p_im*inv_im) + $inv_sqrtpi
      q_im = 2*(p_re*inv_im + p_im*inv_re)
      w_re = q_re*inv_re - q_im*inv_im
      w_im = q_re*inv_im + q_im*inv_re
    end
    return w_re, w_im
  end
end


"""
    gaussian_beam_derivatives(x, y, sigma_xx, sigma_yy) -> (U_x, U_y, U_xx, U_yy)

Derivatives of the potential `U` of a two-dimensional Gaussian distribution `g` with variances
`sigma_xx` and `sigma_yy`, `∇²U = -4π*g` (`U = -log(x^2 + y^2)` far away).
"""
function gaussian_beam_derivatives(x, y, sigma_xx, sigma_yy)
  # The Bassetti-Erskine formula loses digits (~eps/r) near a round beam, r = (sigma_xx -
  # sigma_yy)/(sigma_xx + sigma_yy), where the expansion in r is used instead (error ~(2r)^5)
  T = float_type(typeof(x))
  threshold = T == Float64 ? T(1e-3) : T(0.03)
  total = sigma_xx + sigma_yy
  diff = sigma_xx - sigma_yy
  near_round = abs(diff) < threshold*total
  all(near_round) && return _gaussian_beam_round(x, y, total/2, diff/total)

  # Bassetti-Erskine is for sigma_xx > sigma_yy, otherwise swap the planes
  # (a round beam in another lane of a Vec: any other size, its result is not used)
  swap = diff < 0
  x_1 = vifelse(swap, y, x)
  y_1 = vifelse(swap, x, y)
  s_1 = vifelse(swap, sigma_yy, sigma_xx)
  s_2 = vifelse(swap, sigma_xx, sigma_yy)
  s_1 = vifelse(near_round, 2*s_1, s_1)
  f1, f2, f11, f22 = _gaussian_beam_elliptical(x_1, y_1, s_1, s_2)
  fx = vifelse(swap, f2, f1)
  fy = vifelse(swap, f1, f2)
  fxx = vifelse(swap, f22, f11)
  fyy = vifelse(swap, f11, f22)
  any(near_round) || return fx, fy, fxx, fyy

  rx, ry, rxx, ryy = _gaussian_beam_round(x, y, total/2, diff/total)
  return (vifelse(near_round, rx, fx), vifelse(near_round, ry, fy),
          vifelse(near_round, rxx, fxx), vifelse(near_round, ryy, fyy))
end

# Bassetti and Erskine, CERN-ISR-TH/80-06, for sigma_xx > sigma_yy
function _gaussian_beam_elliptical(x, y, sigma_xx, sigma_yy)
  sqrt_2pi = float_type(typeof(x))(sqrt(2*pi))
  # The Faddeeva function is evaluated in the upper half plane, for abs(y)
  y_1 = vifelse(y < 0, -y, y)
  @FastTPSA begin
    diff = sigma_xx - sigma_yy
    ratio = sqrt(sigma_yy/sigma_xx)
    dens = exp(-x*x/(2*sigma_xx) - y*y/(2*sigma_yy))
    scale = 1/sqrt(2*diff)
    x_s = x*scale
    y_s = y_1*scale
    x_r = x_s*ratio
    y_r = y_s/ratio
  end
  w1_re, w1_im = faddeeva(x_s, y_s)
  w2_re, w2_im = faddeeva(x_r, y_r)
  @FastTPSA begin
    coeff = -sqrt_2pi/sqrt(diff)
    fx = coeff*(w1_im - dens*w2_im)
    fy_1 = coeff*(w1_re - dens*w2_re)
    h = x*fx + y_1*fy_1
    fxx = -(h + 2*(1 - ratio*dens))/diff
    fyy =  (h + 2*(1 - dens/ratio))/diff
  end
  fy = vifelse(y < 0, -fy_1, fy_1)
  return fx, fy, fxx, fyy
end

# Expansion of the derivatives in r = (sigma_xx - sigma_yy)/(2*sigma2), sigma2 = (sigma_xx +
# sigma_yy)/2, through r^4. With X = x^2/(2*sigma2) and Y = y^2/(2*sigma2),
#   U_x = -x/sigma2*∫_0^1 (1 + r*v)^(-3/2)*(1 - r*v)^(-1/2)*E(v) dv,
#   E(v) = exp(-v*(X/(1 + r*v) + Y/(1 - r*v)))
# (U_y with r -> -r in the powers). Every r comes with a v, so the integrals are the moments
# F_n(X + Y) = ∫_0^1 v^n*exp(-v*(X + Y)) dv
function _gaussian_beam_round(x, y, sigma2, r)
  # (not for TPSs and Duals: their r can be 0 with derivatives that are not)
  if x isa SeriesTypes && r isa SeriesTypes && all(r == 0)
    return _gaussian_beam_exactly_round(x, y, sigma2)
  end
  T = float_type(typeof(x))
  @FastTPSA begin
    X = x*x/(2*sigma2)
    Y = y*y/(2*sigma2)
    t = X + Y
    d = X - Y
  end
  F, dens_t = _exp_moments(t)
  # Coefficients of (r*v)^k in the powers (for U_xx: with another 1/(1 + r*v))
  J_x  = _round_integral((one(T), -one(T), T(3/2), -T(3/2), T(15/8)), F, t, d, r, 0)
  J_y  = _round_integral((one(T),  one(T), T(3/2),  T(3/2), T(15/8)), F, t, d, r, 0)
  J_xx = _round_integral((one(T), -T(2), T(7/2), -T(5), T(55/8)), F, t, d, r, 1)
  @FastTPSA begin
    fx = -x*J_x/sigma2
    fy = -y*J_y/sigma2
    fxx = (2*X*J_xx - J_x)/sigma2
    # The density of the elliptical beam, for U_xx + U_yy = -4π*g
    r2 = r*r
    dens = dens_t*exp((d*r - t*r2)/(1 - r2))
    fyy = -2*dens/(sigma2*sqrt(1 - r2)) - fxx
  end
  return fx, fy, fxx, fyy
end

# The same for r = 0, where only F_0 = (1 - exp(-t))/t and F_1 = (F_0 - exp(-t))/t are needed. For
# t < 1, where these lose digits, F_1 from its series and F_0 = t*F_1 + exp(-t)
function _gaussian_beam_exactly_round(x, y, sigma2)
  T = float_type(typeof(x))
  X = x*x/(2*sigma2)
  t = X + y*y/(2*sigma2)
  dens = exp(-t)
  small = t < 1
  t_down = vifelse(small, t, zero(t))
  t_up = vifelse(small, one(t), t)
  q = one(T)/(T == Float64 ? 19 : 11) + 0*t_down
  for n in (T == Float64 ? 18 : 10):-1:2
    q = (1 + t_down*q)*inv(T(n))
  end
  F1_down = dens*q
  F0 = vifelse(small, t_down*F1_down + dens, (1 - dens)/t_up)
  F1 = vifelse(small, F1_down, (F0 - dens)/t_up)
  fx = -x*F0/sigma2
  fy = -y*F0/sigma2
  fxx = (2*X*F1 - F0)/sigma2
  fyy = -2*dens/sigma2 - fxx
  return fx, fy, fxx, fyy
end

# ∫_0^1 v^l*W(r*v)*E(v) dv through r^4, W(h) = Σ w[k+1]*h^k. In E(v) = exp(-v*t)*Σ e_k*(r*v)^k,
# e_1 = v*d, e_2 = -v*t + (v*d)^2/2, ...
@inline function _round_integral(w, F, t, d, r, l)
  @inbounds @FastTPSA begin
    d2 = d*d
    c22 = d2/2
    c33 = d2*d/6
    c42 = d2 + t*t/2
    c43 = d2*t/2
    c44 = d2*d2/24
    F1 = F[l+1]
    F2 = F[l+2]
    F3 = F[l+3]
    F4 = F[l+4]
    F5 = F[l+5]
    F6 = F[l+6]
    F7 = F[l+7]
    F8 = F[l+8]
    F9 = F[l+9]
    g1 = w[2]*F2 + d*F3
    g2 = w[3]*F3 + w[2]*d*F4 - t*F4 + c22*F5
    g3 = w[4]*F4 + w[3]*d*F5 + w[2]*(c22*F6 - t*F5) + d*F5 - d*t*F6 + c33*F7
    g4 = w[5]*F5 + w[4]*d*F6 + w[3]*(c22*F7 - t*F6) + w[2]*(d*F6 - d*t*F7 + c33*F8) -
         t*F6 + c42*F7 - c43*F8 + c44*F9
    J = F1 + r*(g1 + r*(g2 + r*(g3 + r*g4)))
  end
  return J
end

"""
    coupled_beam_derivatives(x, y, sigma_xx, sigma_xy, sigma_yy, dsigma_xx, dsigma_xy, dsigma_yy)
      -> (U_x, U_y, U_s)

Derivatives of the potential `U` of `gaussian_beam_derivatives` for a distribution with the
covariance matrix `[sigma_xx sigma_xy; sigma_xy sigma_yy]`, whose derivative with respect to `s` is
`[dsigma_xx dsigma_xy; dsigma_xy dsigma_yy]`.
"""
function coupled_beam_derivatives(x, y, sigma_xx, sigma_xy, sigma_yy, dsigma_xx, dsigma_xy, dsigma_yy)
  # In the principal axes, which a round beam does not have: near one, the expansion in the matrix
  # R = [e f; f -e], covariance (total/2)*(I + R), is used instead (R^2 = r^2*I)
  T = float_type(typeof(x))
  threshold = T == Float64 ? T(1e-3) : T(0.03)
  @FastTPSA begin
    total = sigma_xx + sigma_yy
    e = (sigma_xx - sigma_yy)/total
    f = 2*sigma_xy/total
    r2 = e*e + f*f
  end
  near_round = r2 < threshold*threshold
  all(near_round) && return _coupled_beam_round(x, y, total/2, e, f, r2, dsigma_xx, dsigma_xy, dsigma_yy)

  # (a round beam in another lane of a Vec: any other size, its result is not used)
  e_1 = vifelse(near_round, one(e), e)
  f_1 = vifelse(near_round, zero(f), f)
  r = sqrt(vifelse(near_round, one(r2), r2))
  # The axis closest to x is 1, so the angle is at most 45 degrees (and 0 without coupling)
  swap = e_1 < 0
  cos_2 = vifelse(swap, -e_1, e_1)/r
  sin_2 = vifelse(swap, -f_1, f_1)/r
  c = sqrt((1 + cos_2)/2)
  s = sin_2/(2*c)
  @FastTPSA begin
    large = total/2*(1 + r)
    # (the determinant over the other one: 1 - r loses digits for a flat beam)
    small = (sigma_xx*(sigma_yy/total) - sigma_xy*(sigma_xy/total))*2/(1 + r)
    x_1 =  c*x + s*y
    x_2 = -s*x + c*y
  end
  sigma_1 = vifelse(swap, small, large)
  sigma_2 = vifelse(swap, large, small)
  U_1, U_2, U_11, U_22 = gaussian_beam_derivatives(x_1, x_2, sigma_1, sigma_2)
  diff = total*vifelse(swap, -r, r)
  @FastTPSA begin
    # U does not change if the beam and the point are rotated together
    U_12 = (x_2*U_1 - x_1*U_2)/diff
    dsigma_11 = c*c*dsigma_xx + 2*c*s*dsigma_xy + s*s*dsigma_yy
    dsigma_22 = s*s*dsigma_xx - 2*c*s*dsigma_xy + c*c*dsigma_yy
    dsigma_12 = c*s*(dsigma_yy - dsigma_xx) + (c*c - s*s)*dsigma_xy
    # ∂U/∂sigma_ij = U_ij/2
    U_s = (dsigma_11*U_11 + dsigma_22*U_22)/2 + dsigma_12*U_12
    U_x = c*U_1 - s*U_2
    U_y = s*U_1 + c*U_2
  end
  any(near_round) || return U_x, U_y, U_s

  rx, ry, rs = _coupled_beam_round(x, y, total/2, e, f, r2, dsigma_xx, dsigma_xy, dsigma_yy)
  return vifelse(near_round, rx, U_x), vifelse(near_round, ry, U_y), vifelse(near_round, rs, U_s)
end

# As _gaussian_beam_round, with the vector X = (x, y) and h = r*v:
#   ∇U = -1/sigma2*∫_0^1 (1 - v*R)*X*(1 - h^2)^(-3/2)*E(v) dv,
#   E(v) = exp(-(v*t - v^2*D)/(1 - h^2)), t = X'*X/(2*sigma2), D = X'*R*X/(2*sigma2)
# It is a polynomial in e and f, so also its derivatives are regular at a round beam
function _coupled_beam_round(x, y, sigma2, e, f, r2, dsigma_xx, dsigma_xy, dsigma_yy)
  T = float_type(typeof(x))
  @FastTPSA begin
    Rx = e*x + f*y
    Ry = f*x - e*y
    t = (x*x + y*y)/(2*sigma2)
    D = (x*Rx + y*Ry)/(2*sigma2)
  end
  F, _ = _exp_moments(t)
  # ∫ v^l*(1 - h^2)^(-3/2)*E dv, and with (1 - h^2)^(-5/2): each through the order in r that is left
  # after its factors R
  J_0 = _coupled_round_integral(T(3/2), T(15/8), F, t, D, r2, 0, Val(4))
  J_1 = _coupled_round_integral(T(3/2), T(15/8), F, t, D, r2, 1, Val(3))
  K_1 = _coupled_round_integral(T(5/2), T(35/8), F, t, D, r2, 1, Val(4))
  K_2 = _coupled_round_integral(T(5/2), T(35/8), F, t, D, r2, 2, Val(3))
  K_3 = _coupled_round_integral(T(5/2), T(35/8), F, t, D, r2, 3, Val(2))
  @FastTPSA begin
    U_x = (Rx*J_1 - x*J_0)/sigma2
    U_y = (Ry*J_1 - y*J_0)/sigma2
    U_xx = (e*J_1 - J_0 + (x*x*K_1 - 2*x*Rx*K_2 + Rx*Rx*K_3)/sigma2)/sigma2
    U_yy = (-e*J_1 - J_0 + (y*y*K_1 - 2*y*Ry*K_2 + Ry*Ry*K_3)/sigma2)/sigma2
    U_xy = (f*J_1 + (x*y*K_1 - (x*Ry + y*Rx)*K_2 + Rx*Ry*K_3)/sigma2)/sigma2
    U_s = (dsigma_xx*U_xx + dsigma_yy*U_yy)/2 + dsigma_xy*U_xy
  end
  return U_x, U_y, U_s
end

# ∫_0^1 v^l*W(h^2)*E(v) dv through r^N, W = 1 + w2*h^2 + w4*h^4, D ~ r
@inline function _coupled_round_integral(w2, w4, F, t, D, r2, l, ::Val{N}) where {N}
  @inbounds @FastTPSA begin
    D2 = D*D
    J = F[l+1] + D*F[l+3] + r2*(w2*F[l+3] - t*F[l+4]) + D2/2*F[l+5]
    if N >= 3
      J = J + D*(r2*((1 + w2)*F[l+5] - t*F[l+6]) + D2/6*F[l+7])
    end
    if N >= 4
      J = J + r2*r2*(w4*F[l+5] - (1 + w2)*t*F[l+6] + t*t/2*F[l+7]) +
          r2*D2*((1 + w2/2)*F[l+7] - t/2*F[l+8]) + D2*D2/24*F[l+9]
    end
  end
  return J
end

# F_n(t) = ∫_0^1 v^n*exp(-v*t) dv for n = 0, ..., 9 and t >= 0, and exp(-t). For t < 10 by the
# (then stable) downward recursion from the series of F_9, above by the upward one
function _exp_moments(t)
  T = float_type(typeof(t))
  dens = exp(-t)
  small = t < 10
  t_down = vifelse(small, t, zero(t))
  @FastTPSA begin
    q = 1/(one(T)*(T == Float64 ? 60 : 35)) + 0*t_down
  end
  for n in (T == Float64 ? 59 : 34):-1:10
    # (a division here would be ~20% of the time of a kick)
    q = @FastTPSA (1 + t_down*q)*inv(T(n))
  end
  F9 = dens*q
  F8 = @FastTPSA (t_down*F9 + dens)/9
  F7 = @FastTPSA (t_down*F8 + dens)/8
  F6 = @FastTPSA (t_down*F7 + dens)/7
  F5 = @FastTPSA (t_down*F6 + dens)/6
  F4 = @FastTPSA (t_down*F5 + dens)/5
  F3 = @FastTPSA (t_down*F4 + dens)/4
  F2 = @FastTPSA (t_down*F3 + dens)/3
  F1 = @FastTPSA (t_down*F2 + dens)/2
  F0 = @FastTPSA t_down*F1 + dens
  down = (F0, F1, F2, F3, F4, F5, F6, F7, F8, F9)
  all(small) && return down, dens

  t_up = vifelse(small, 10*one(t), t)
  G0 = @FastTPSA (1 - dens)/t_up
  G1 = @FastTPSA (G0 - dens)/t_up
  G2 = @FastTPSA (2*G1 - dens)/t_up
  G3 = @FastTPSA (3*G2 - dens)/t_up
  G4 = @FastTPSA (4*G3 - dens)/t_up
  G5 = @FastTPSA (5*G4 - dens)/t_up
  G6 = @FastTPSA (6*G5 - dens)/t_up
  G7 = @FastTPSA (7*G6 - dens)/t_up
  G8 = @FastTPSA (8*G7 - dens)/t_up
  G9 = @FastTPSA (9*G8 - dens)/t_up
  up = (G0, G1, G2, G3, G4, G5, G6, G7, G8, G9)
  return map((a, b) -> vifelse(small, a, b), down, up), dens
end