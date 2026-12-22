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
@inline faddeeva(x, y) = _faddeeva_rational(x, y)

# GTPSA's wf is ~30x faster than the rational function with TPS, but its coefficients lose digits
# with |z| (order 3: 2e-11 at |z| = 4, 5e-10 at 6) and are wrong for |z| >= 8 (orders >= 3)
function faddeeva(x::TPS, y::TPS)
  if scalar(x)^2 + scalar(y)^2 < 16
    w = wf(x + im*y)
    return real(w), imag(w)
  else
    return _faddeeva_rational(x, y)
  end
end

@generated function _faddeeva_rational(x::T, y) where {T}
  TS = float_type(T)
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
    @FastGTPSA begin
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
  @FastGTPSA begin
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
  @FastGTPSA begin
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
  T = float_type(typeof(x))
  @FastGTPSA begin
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
  @FastGTPSA begin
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

# ∫_0^1 v^l*W(r*v)*E(v) dv through r^4, W(h) = Σ w[k+1]*h^k. In E(v) = exp(-v*t)*Σ e_k*(r*v)^k,
# e_1 = v*d, e_2 = -v*t + (v*d)^2/2, ...
@inline function _round_integral(w, F, t, d, r, l)
  @FastGTPSA @inbounds begin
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

# F_n(t) = ∫_0^1 v^n*exp(-v*t) dv for n = 0, ..., 9 and t >= 0, and exp(-t). For t < 10 by the
# (then stable) downward recursion from the series of F_9, above by the upward one
function _exp_moments(t)
  T = float_type(typeof(t))
  dens = exp(-t)
  small = t < 10
  t_down = vifelse(small, t, zero(t))
  @FastGTPSA begin
    q = 1/(one(T)*(T == Float64 ? 60 : 35)) + 0*t_down
  end
  for n in (T == Float64 ? 59 : 34):-1:10
    q = @FastGTPSA (1 + t_down*q)/n
  end
  F9 = dens*q
  F8 = @FastGTPSA (t_down*F9 + dens)/9
  F7 = @FastGTPSA (t_down*F8 + dens)/8
  F6 = @FastGTPSA (t_down*F7 + dens)/7
  F5 = @FastGTPSA (t_down*F6 + dens)/6
  F4 = @FastGTPSA (t_down*F5 + dens)/5
  F3 = @FastGTPSA (t_down*F4 + dens)/4
  F2 = @FastGTPSA (t_down*F3 + dens)/3
  F1 = @FastGTPSA (t_down*F2 + dens)/2
  F0 = @FastGTPSA t_down*F1 + dens
  down = (F0, F1, F2, F3, F4, F5, F6, F7, F8, F9)
  all(small) && return down, dens

  t_up = vifelse(small, 10*one(t), t)
  G0 = @FastGTPSA (1 - dens)/t_up
  G1 = @FastGTPSA (G0 - dens)/t_up
  G2 = @FastGTPSA (2*G1 - dens)/t_up
  G3 = @FastGTPSA (3*G2 - dens)/t_up
  G4 = @FastGTPSA (4*G3 - dens)/t_up
  G5 = @FastGTPSA (5*G4 - dens)/t_up
  G6 = @FastGTPSA (6*G5 - dens)/t_up
  G7 = @FastGTPSA (7*G6 - dens)/t_up
  G8 = @FastGTPSA (8*G7 - dens)/t_up
  G9 = @FastGTPSA (9*G8 - dens)/t_up
  up = (G0, G1, G2, G3, G4, G5, G6, G7, G8, G9)
  return map((a, b) -> vifelse(small, a, b), down, up), dens
end
