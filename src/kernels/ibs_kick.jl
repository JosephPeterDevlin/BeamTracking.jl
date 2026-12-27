# stats: the statistics of the Bunch (one argument, so that prepared tracking computes them once per call)
@inline function ibs_damping_and_diffusion!(i, coords::Coords, backend, ::Val{damping_on}, ::Val{fluctuations_on}, ::Val{random_node}, stats, g, w, w_inv, L) where {damping_on, fluctuations_on, random_node}
  tilde_m, gamma_0, b_coeff, lambdas, quadrature, P, sigma_inv, means = stats
  @inbounds begin
    if isprimitivetype(eltype(coords.v))
      v = coords.v
      alive = (coords.state[i] == STATE_ALIVE)

      if !isnothing(w)
        rotation!(i, coords, w, 0)
      end

      h = 1 + g*v[i,XI]

      if !isnothing(w_inv)
        rotation!(i, coords, w_inv, 0)
      end

      rel_p = 1 + v[i,PZI]
      beta_gamma = rel_p/tilde_m 
      gamma = sqrt(1 + beta_gamma*beta_gamma)
      beta = beta_gamma/gamma

      pl2 = rel_p*rel_p - v[i,PXI]*v[i,PXI] - v[i,PYI]*v[i,PYI]
      pl2_0 = zero(pl2)
      good_momenta = (scalar(pl2) > scalar(pl2_0))
      alive_at_start = (coords.state[i] == STATE_ALIVE)
      coords.state[i] = vifelse(!good_momenta & alive_at_start, STATE_LOST, coords.state[i])
      alive = (coords.state[i] == STATE_ALIVE)
      pl2_1 = one(pl2)
      pl = sqrt(vifelse(good_momenta, pl2, pl2_1)) 

      dt_ds = h*rel_p/(beta*c_light(eltype(coords.v))*pl)
      moving_forward = (scalar(dt_ds) > 0)
      coords.state[i] = vifelse(!moving_forward & alive, STATE_LOST, coords.state[i])
      dt_ds = vifelse(moving_forward, dt_ds, one(dt_ds))
      dt = dt_ds*L

      X =   v[i,XI]  - means[XI]
      Y =   v[i,YI]  - means[YI]
      Z =   v[i,ZI]  - means[ZI] 
      PX =  v[i,PXI] - means[PXI]
      PY =  v[i,PYI] - means[PYI]
      PZ =  v[i,PZI] - means[PZI]

      kx = sigma_inv[2]*X + sigma_inv[8]*Y + sigma_inv[10]*Z + sigma_inv[7]*PX + sigma_inv[9]*PY + sigma_inv[11]*PZ
      ky = sigma_inv[4]*X + sigma_inv[13]*Y + sigma_inv[17]*Z + sigma_inv[9] *PX + sigma_inv[16]*PY + sigma_inv[18]*PZ
      kz = sigma_inv[6]*X + sigma_inv[15]*Y + sigma_inv[20]*Z + sigma_inv[11]*PX + sigma_inv[18]*PY + sigma_inv[21]*PZ
      kz = kz * gamma_0
      
      wx = P[1,1]*kx + P[1,2]*ky + P[1,3]*kz
      wy = P[2,1]*kx + P[2,2]*ky + P[2,3]*kz
      wz = P[3,1]*kx + P[3,2]*ky + P[3,3]*kz

      X_A_X  = sigma_inv[1]*X*X + sigma_inv[12]*Y*Y + sigma_inv[19]*Z*Z
      X_A_X  = X_A_X + 2*(sigma_inv[3]*X*Y + sigma_inv[5]*X*Z  + sigma_inv[14]*Y*Z)

      X_B_P = X*(sigma_inv[2]*PX  + sigma_inv[4]*PY  + sigma_inv[6]*PZ)
      X_B_P = X_B_P + Y*(sigma_inv[8]*PX  + sigma_inv[13]*PY + sigma_inv[15]*PZ) 
      X_B_P = X_B_P + Z*(sigma_inv[10]*PX + sigma_inv[17]*PY + sigma_inv[20]*PZ)

      P_C_P = sigma_inv[7]*PX*PX + sigma_inv[16]*PY*PY + sigma_inv[21]*PZ*PZ
      P_C_P = P_C_P + 2*(sigma_inv[9]*PX*PY + sigma_inv[11]*PX*PZ + sigma_inv[18]*PY*PZ)

      # The momentum relative to its mean at the particle's position is (wx/λ₁, wy/λ₂, wz/λ₃) in 
      # the eigenframe
      xi_x = wx/lambdas[1]
      xi_y = wy/lambdas[2]
      xi_z = wz/lambdas[3]
      xi2_x = wx*xi_x
      xi2_y = wy*xi_y
      xi2_z = wz*xi_z

      # Integrals over s of the damping vector (S_i) and the diffusion tensor (T_i, S_ij):
      # the sum over all nodes, or one random node weighted with its inverse probability
      log_rho = -X_A_X/2 - X_B_P - P_C_P/2
      S_x = S_y = S_z = zero(log_rho)
      T_x = T_y = T_z = zero(log_rho)
      S_xy = S_xz = S_yz = zero(log_rho)
      for n in (random_node ? Base.OneTo(1) : axes(quadrature, 2))
        if random_node
          W, a_x, a_y, a_z = random_ibs_node(log_rho, quadrature)
        else
          W = quadrature[1,n]
          a_x = quadrature[2,n]
          a_y = quadrature[3,n]
          a_z = quadrature[4,n]
        end
        f = W*exp(log_rho + (a_x*xi2_x + a_y*xi2_y + a_z*xi2_z)/2)
        f_x = f*a_x
        f_y = f*a_y
        f_z = f*a_z
        S_x += f_x
        S_y += f_y
        S_z += f_z
        if fluctuations_on
          T_x += f_x*(1 + a_x*xi2_x)
          T_y += f_y*(1 + a_y*xi2_y)
          T_z += f_z*(1 + a_z*xi2_z)
          S_xy += f_x*a_y
          S_xz += f_x*a_z
          S_yz += f_y*a_z
        end
      end

      if damping_on
        mx = xi_x*S_x
        my = xi_y*S_y
        mz = xi_z*S_z

        b_x = b_coeff*(P[1,1]*mx + P[2,1]*my + P[3,1]*mz)/gamma_0
        b_y = b_coeff*(P[1,2]*mx + P[2,2]*my + P[3,2]*mz)/gamma_0
        b_z = b_coeff*(P[1,3]*mx + P[2,3]*my + P[3,3]*mz)

        v[i,PXI] = vifelse(alive, v[i,PXI] + b_x*dt, v[i,PXI])
        v[i,PYI] = vifelse(alive, v[i,PYI] + b_y*dt, v[i,PYI])
        v[i,PZI] = vifelse(alive, v[i,PZI] + b_z*dt, v[i,PZI])
      end

      if fluctuations_on
        # Diffusion tensor in the eigenframe
        T_x = T_x/lambdas[1]
        T_y = T_y/lambdas[2]
        T_z = T_z/lambdas[3]
        d_xx = T_y + T_z
        d_yy = T_x + T_z
        d_zz = T_x + T_y
        d_xy = -xi_x*xi_y*S_xy
        d_xz = -xi_x*xi_z*S_xz
        d_yz = -xi_y*xi_z*S_yz

        # Its decomposition L*D*L' (all zero where the density underflows)
        nonzero = d_xx > zero(d_xx)
        inv_d = 1/vifelse(nonzero, d_xx, one(d_xx))
        l_yx = d_xy*inv_d
        l_zx = d_xz*inv_d
        d_yy = d_yy - l_yx*d_xy
        d_yz = d_yz - l_yx*d_xz
        nonzero = d_yy > zero(d_yy)
        d_yy = vifelse(nonzero, d_yy, zero(d_yy))
        l_zy = d_yz/vifelse(nonzero, d_yy, one(d_yy))
        d_zz = d_zz - l_zx*d_xz - l_zy*d_yz
        d_zz = vifelse(d_zz > zero(d_zz), d_zz, zero(d_zz))

        dt_d = vifelse(alive, -b_coeff*dt/2, zero(dt))
        rand_x, rand_y = gaussian_random(backend, sqrt(d_xx*dt_d), sqrt(d_yy*dt_d))
        rand_z, _      = gaussian_random(backend, sqrt(d_zz*dt_d), zero(d_zz))
        rand_z = rand_z + l_zx*rand_x + l_zy*rand_y
        rand_y = rand_y + l_yx*rand_x

        # Rotate out with P'
        sqrt_gamma_0 = sqrt(gamma_0)
        rand_px = (P[1,1]*rand_x + P[2,1]*rand_y + P[3,1]*rand_z)/sqrt_gamma_0
        rand_py = (P[1,2]*rand_x + P[2,2]*rand_y + P[3,2]*rand_z)/sqrt_gamma_0
        rand_pz = (P[1,3]*rand_x + P[2,3]*rand_y + P[3,3]*rand_z)*sqrt_gamma_0

        v[i,PXI] = vifelse(alive, v[i,PXI] + rand_px, v[i,PXI])
        v[i,PYI] = vifelse(alive, v[i,PYI] + rand_py, v[i,PYI])
        v[i,PZI] = vifelse(alive, v[i,PZI] + rand_pz, v[i,PZI])
      end
    end
  end
  return nothing
end
