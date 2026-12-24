#=

Short-range wakefields (longitudinal monopole), as in TRANFT (M. Blaskiewicz): the particles are put
on a time grid by linear interpolation, the voltage on the grid is the convolution of this density
with the smoothed wake (by FFT), and each particle gets the voltage interpolated at its time:

  V(t) = -Σ_k q_k*Ŵ(t - t_k)      Ŵ: the wake convolved with a Gaussian of rms length sigma

The energy of a particle of charge q changes by q*V (a positive wake is an energy loss) at constant
time: Δp = q*V/(β*c) to first order. The time of a particle is u = c*(t - t_ref) = -z/β [m].

The grid covers the live particles, however long the bunch is, so no particle is left out or
wrapped around. The times, the density and the kicks are computed in parallel (threads on the CPU,
KernelAbstractions on a GPU), the convolution on the host: it is independent of the number of
particles.

=#

# The wake of an element (or of a slice: scale is its fraction of the element). spectrum: the
# transform of the last smoothed wake used, which only depends on the number of grid points (many
# turns of a prepared element use the same)
struct SRWake{F,P}
  wake::F
  params::P
  sigma::Float64
  dt::Float64
  scale::Float64
  spectrum::Base.RefValue{Vector{ComplexF64}}
end
SRWake(wake, params, sigma, dt, scale) =
  SRWake(wake, params, Float64(sigma), Float64(dt), Float64(scale), Ref(ComplexF64[]))

# rfft of the smoothed wake on a periodic grid of N points (the lags -N/2:N/2-1). Each point is the
# mean of the wake over its cell, by one point in each half of the cell: the wake is never
# evaluated at t = 0, and the particle itself sees half of the jump of a causal wake there. In the
# cell of t = 0 the points are where they give the mean of 1/sqrt(t) exactly (and of a constant)
function wake_spectrum(w::SRWake, N)
  spectrum = w.spectrum[]
  length(spectrum) == N÷2 + 1 && return spectrum
  W = isnothing(w.params) ? w.wake : t -> w.wake(t, w.params)
  samples = Vector{Float64}(undef, N)
  for i in 1:N
    lag = i <= N÷2 ? i - 1 : i - 1 - N
    h = lag == 0 ? 0.125 : 0.25
    samples[i] = (W((lag - h)*w.dt) + W((lag + h)*w.dt))/2
  end
  spectrum = rfft(samples)
  for k in eachindex(spectrum)
    omega_sigma = 2*pi*(k - 1)/N*(w.sigma/w.dt)
    spectrum[k] *= exp(-omega_sigma*omega_sigma/2)
  end
  w.spectrum[] = spectrum
  return spectrum
end

# Σ_j density[j]*Ŵ((i - j)*dt) at the grid points i. The periodic grid of the transforms is at least
# twice as long as the density and the smoothing (8 sigma), so nothing wraps around into it
function wake_convolution(w::SRWake, density::Vector{Float64})
  n = length(density)
  N = nextpow(2, 2*(n + ceil(Int, 8*w.sigma/w.dt)))
  padded = zeros(N)
  copyto!(padded, density)
  return resize!(irfft(rfft(padded) .* wake_spectrum(w, N), N), n)
end

# c*(t - t_ref), NaN for a lost particle
@inline function _wake_time(state, z, pz, tilde_m)
  rel_p = 1 + pz
  u = -z*sqrt(rel_p*rel_p + tilde_m*tilde_m)/rel_p
  return ifelse(state == STATE_ALIVE, u, oftype(u, NaN))
end

# The first and last finite time
_wake_extent(u::AbstractArray{T}) where {T} =
  mapreduce(x -> isfinite(x) ? (x, x) : (T(Inf), -T(Inf)),
            (a, b) -> (min(a[1], b[1]), max(a[2], b[2])), u; init=(T(Inf), -T(Inf)))

# The grid point k before the time u, and the fraction of the cell after it. ok: u is on the grid of
# n points (false for a NaN; k is then valid anyway)
@inline function wake_cell(u, u0, inv_du, n)
  x = (u - u0)*inv_du
  ok = (x >= zero(x)) & (x < oftype(inv_du, n - 1))
  x = vifelse(ok, x, zero(x))
  cell = floor(x)
  return cell, x - cell, ok
end

_wake_weight(::Type{T}, ::Nothing, i) where {T} = one(T)
_wake_weight(::Type{T}, weight::Number, i) where {T} = weight
Base.@propagate_inbounds _wake_weight(::Type{T}, weight, i) where {T} = weight[i]

function _wake_deposit!(density, u::AbstractArray{T}, weight, u0, inv_du, particles) where {T}
  n = length(density)
  @inbounds for i in particles
    cell, f, ok = wake_cell(u[i], u0, inv_du, n)
    ok || continue
    k = unsafe_trunc(Int, cell) + 1
    q = _wake_weight(T, weight, i)
    density[k]   += q*(1 - f)
    density[k+1] += q*f
  end
  return nothing
end

# density: a column per copy
@kernel function _wake_deposit_kernel!(density, @Const(u), weight, u0, inv_du, n, copies)
  i = @index(Global, Linear)
  @inbounds begin
    cell, f, ok = wake_cell(u[i], u0, inv_du, n)
    if ok
      k = unsafe_trunc(Int32, cell) + Int32(1)
      q = _wake_weight(eltype(u), weight, i)
      c = rem(i - 1, copies) + 1
      KernelAbstractions.@atomic density[k,c] += q*(1 - f)
      KernelAbstractions.@atomic density[k+Int32(1),c] += q*f
    end
  end
end

# The grid for the times between lo and hi (all of the live particles): one more cell at each end,
# as the times may round differently
function _wake_grid(::Type{T}, lo, hi, du) where {T}
  lo <= hi || return zero(T), 2 # no live particle
  cells = (Float64(hi) - Float64(lo))/du
  cells < 2^24 || error(lazy"The bunch is too long for the wake grid: $(hi - lo) m with a spacing \
                             (c*sr_wake_dt) of $du m")
  return T(lo - du), floor(Int, cells) + 4
end

# The times of the particles are computed once, in an array, then the density: on the CPU in chunks
# of particles with a density each. The chunks do not depend on the number of threads (nor on
# threaded), so neither do the results; they are longer than the grid, so that adding up their
# densities is never most of the work
function wake_density(coords, tilde_m::T, du, ::CPU, threaded) where {T}
  v = coords.v
  # (KernelAbstractions on the CPU may still be running)
  synchronize_launches(coords)
  N = size(v, 1)
  u = Vector{T}(undef, N)
  len = max(4096, cld(N, 64))
  extents = Vector{Tuple{T,T}}(undef, cld(N, len))
  _wake_chunks(N, len, threaded) do c, r
    @views u[r] .= _wake_time.(coords.state[r], v[r,ZI], v[r,PZI], tilde_m)
    extents[c] = _wake_extent(view(u, r))
  end
  u0, n = _wake_grid(T, minimum(first, extents), maximum(last, extents), du)
  inv_du = T(1/du)
  len = max(len, n)
  densities = Vector{Vector{Float64}}(undef, cld(N, len))
  _wake_chunks(N, len, threaded) do c, r
    densities[c] = zeros(n)
    _wake_deposit!(densities[c], u, coords.weight, u0, inv_du, r)
  end
  return reduce((a, b) -> a .+= b, densities), u0
end

function _wake_chunks(f, N, len, threaded)
  chunk(c) = f(c, (c - 1)*len + 1:min(c*len, N))
  if threaded
    Threads.@threads :dynamic for c in 1:cld(N, len)
      chunk(c)
    end
  else
    foreach(chunk, 1:cld(N, len))
  end
  return nothing
end

# On a GPU the particles are added to the density with atomic operations. A bunch only has ~100 grid
# points, so many threads wait for the same one: neighbouring particles go to different copies of
# the density (Metal, 1e6 particles, 160 points: 44 ms with one, 3.0 with 8, 0.93 with 64)
function wake_density(coords, tilde_m::T, du, backend::Backend, threaded) where {T}
  v = coords.v
  u = @views _wake_time.(coords.state, v[:,ZI], v[:,PZI], tilde_m)
  u0, n = _wake_grid(T, _wake_extent(u)..., du)
  copies = clamp(length(u) ÷ n, 1, 64)
  density = fill!(similar(u, n, copies), zero(T))
  weight = coords.weight isa Number ? T(coords.weight) : coords.weight
  _wake_deposit_kernel!(backend)(density, u, weight, u0, T(1/du), n, copies;
                                  ndrange=length(u))
  return vec(sum(Float64, Array(density); dims=2)), u0
end

# The arguments of sr_wake_kick! for the particles as they are now: their energy change (over the
# reference momentum) on the grid, and the grid. charge: of a particle [e], pc: the reference [eV]
function wake_field(w::SRWake, coords, charge, pc, beta_0, tilde_m, threaded)
  T = eltype(coords.v)
  backend = get_backend(coords.v)
  du = C_LIGHT*w.dt
  density, u0 = wake_density(coords, T(tilde_m), du, backend, threaded)
  dE = wake_convolution(w, density)
  dE .*= -charge*charge*E_CHARGE*w.scale/pc
  dE_v = copyto!(similar(coords.v, T, length(dE)), convert(Vector{T}, dE))
  return (dE_v, u0, T(1/du), T(beta_0), T(tilde_m))
end

@inline _wake_index(i, cell) = unsafe_trunc(Int, cell) + 1
@inline _wake_index(::SIMD.VecRange{N}, cell) where {N} = convert(SIMD.Vec{N,Int}, cell) + 1

# field: see wake_field (one argument, computed once per launch)
@makekernel function sr_wake_kick!(i, coords::Coords, field)
  dE, u0, inv_du, beta_0, tilde_m = field
  v = coords.v
  bmad_to_mad!(i, coords, beta_0, tilde_m, 0)

  alive = (coords.state[i] == STATE_ALIVE)
  cell, f, ok = wake_cell(-v[i,ZI], u0, inv_du, length(dE))
  k = _wake_index(i, cell)
  new_pz = v[i,PZI] + ((1 - f)*dE[k] + f*dE[k+1])

  v[i,PZI] = vifelse(alive & ok, new_pz, v[i,PZI])
  mad_to_bmad!(i, coords, beta_0, tilde_m, 0)
end
