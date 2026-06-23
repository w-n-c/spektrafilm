import jax.numpy as jnp
import jax.scipy.signal
from spektrafilm.jax_model.utils_filter import jax_gaussian_filter, jax_exponential_filter

def boost_highlights(
    x: jnp.ndarray,
    boost_ev: float = 0.0,
    boost_range: float = 0.1,
    protect_ev: float = 0.0,
    midgray: float = 0.184,
) -> jnp.ndarray:
    """
    JAX version of boost_highlights.
    """
    if boost_ev == 0.0:
        return x

    max_raw = jnp.max(x)
    max_raw_safe = jnp.where(max_raw == 0.0, 1.0, max_raw)
    raw_x0 = jnp.clip(midgray * (2.0 ** protect_ev), 0.0, max_raw)

    a = 28.0 ** (1.0 - boost_range)
    x0 = raw_x0 / max_raw_safe
    denom = jnp.exp(a * (1.0 - x0)) - a * (1.0 - x0) - 1.0

    k = (2.0 ** boost_ev - 1.0) / jnp.where(denom <= 0.0, 1.0, denom)
    boost_scale = k * max_raw
    inv_max_raw = 1.0 / max_raw_safe

    dx = (x - raw_x0) * inv_max_raw
    b = boost_scale * (jnp.exp(a * dx) - a * dx - 1.0)

    res = jnp.where(x <= raw_x0, x, x + b)
    return jnp.where(max_raw == 0.0, 0.0, res)


# Constant config shapes
_DIFFUSION_FILTER_SHAPES = {
    'glimmerglass': {
        'core':  {'lambda_um':  10.0, 'spread': 1.5, 'n_components': 2},
        'halo':  {'lambda_um':  50.0, 'spread': 2.0, 'n_components': 3},
        'bloom': {'lambda_um': 260.0, 'spread': 2.5, 'n_components': 4, 'alpha': 3.2},
        'w_c': 0.60, 'w_h': 0.30, 'w_b': 0.10,
        'halo_warmth_base': 0.0,
    },
    'black_pro_mist': {
        'core':  {'lambda_um':  16.0, 'spread': 1.5, 'n_components': 2},
        'halo':  {'lambda_um':  95.0, 'spread': 2.0, 'n_components': 3},
        'bloom': {'lambda_um': 380.0, 'spread': 2.5, 'n_components': 4, 'alpha': 3.5},
        'w_c': 0.40, 'w_h': 0.47, 'w_b': 0.13,
        'halo_warmth_base': 0.65,
    },
    'pro_mist': {
        'core':  {'lambda_um':  14.0, 'spread': 1.5, 'n_components': 2},
        'halo':  {'lambda_um': 150.0, 'spread': 2.0, 'n_components': 3},
        'bloom': {'lambda_um': 650.0, 'spread': 2.5, 'n_components': 4, 'alpha': 2.9},
        'w_c': 0.28, 'w_h': 0.42, 'w_b': 0.30,
        'halo_warmth_base': 0.40,
    },
    'cinebloom': {
        'core':  {'lambda_um':  20.0, 'spread': 1.5, 'n_components': 2},
        'halo':  {'lambda_um': 200.0, 'spread': 2.0, 'n_components': 3},
        'bloom': {'lambda_um': 1000.0, 'spread': 2.5, 'n_components': 4, 'alpha': 2.5},
        'w_c': 0.22, 'w_h': 0.30, 'w_b': 0.48,
        'halo_warmth_base': 0.85,
    },
}

_DIFFUSION_FAMILY_TOTAL_GAIN = {
    'glimmerglass':   0.65,
    'black_pro_mist': 0.75,
    'pro_mist':       1.05,
    'cinebloom':      1.00,
}

_DIFFUSION_STRENGTH_BREAKPOINTS = jnp.array([0.125, 0.25, 0.5, 1.0, 2.0])
_DIFFUSION_STRENGTH_TOTAL_FRACTION = jnp.array([0.10, 0.20, 0.35, 0.55, 0.75])
_HALO_CHANNEL_WARMTH_AXIS = jnp.array([+1.30, +0.15, -1.45])

def apply_unsharp_mask(image, sigma=0.0, amount=0.0):
    image_blur = jax_gaussian_filter(image, sigma)
    image_sharp = image + amount * (image - image_blur)
    return image_sharp

def apply_halation_um(raw, halation, pixel_size_um):
    if not halation.active:
        return raw

    s_amount = float(halation.scatter_amount)
    s_scale = float(halation.scatter_spatial_scale)
    w_s = jnp.asarray(halation.scatter_tail_weight)
    sigma_c_px = jnp.asarray(halation.scatter_core_um) * s_scale / pixel_size_um
    lambda_t_px = jnp.asarray(halation.scatter_tail_um) * s_scale / pixel_size_um
    
    if s_amount > 0 and (jnp.any(sigma_c_px > 0) or jnp.any(lambda_t_px > 0)):
        core = jax_gaussian_filter(raw, jnp.maximum(sigma_c_px, 1e-6))
        tail = jax_exponential_filter(raw, jnp.maximum(lambda_t_px, 1e-6))
        scattered = (1.0 - w_s) * core + w_s * tail
        raw = (1.0 - s_amount) * raw + s_amount * scattered

    h_amount = float(halation.halation_amount)
    h_scale = float(halation.halation_spatial_scale)
    a_tot = jnp.asarray(halation.halation_strength) * h_amount
    sigma_h_px = jnp.asarray(halation.halation_first_sigma_um) * h_scale / pixel_size_um
    N = int(halation.halation_n_bounces)
    rho = float(halation.halation_bounce_decay)
    
    if N >= 1 and jnp.any(a_tot > 0) and jnp.any(sigma_h_px > 0):
        decay = jnp.array([rho ** (k - 1) for k in range(1, N + 1)])
        decay /= decay.sum()
        halation_blur = jnp.zeros_like(raw)
        for k, wk in zip(range(1, N + 1), decay):
            sigma_k_px = jnp.maximum(sigma_h_px * jnp.sqrt(k), 1e-6)
            halation_blur += wk * jax_gaussian_filter(raw, sigma_k_px)
        raw = raw + a_tot * halation_blur
        if halation.halation_renormalize:
            raw = raw / (1.0 + a_tot)

    return raw

def apply_gaussian_blur(data, sigma):
    if sigma > 0:
        return jax_gaussian_filter(data, sigma)
    return data

def apply_gaussian_blur_um(data, sigma_um, pixel_size_um):
    if sigma_um <= 0:
        return data
    sigma = sigma_um / pixel_size_um
    if sigma > 0:
        return jax_gaussian_filter(data, sigma)
    return data

def apply_diffusion_filter_mm(data, diffusion_filter_params, pixel_size_um):
    diffusion_fraction, sigma_mm, iterations, growth, decay = diffusion_filter_params
    iterations = int(iterations)
    sigma = sigma_mm * 1000 / pixel_size_um
    if sigma_mm <= 0 or sigma <= 0 or diffusion_fraction <= 0 or iterations <= 0:
        return data
    
    max_sigma = sigma * (growth ** max(iterations - 1, 0))
    image_size = min(data.shape[:2])
    if max_sigma > image_size / 6:
        max_sigma = image_size / 6
    
    radius = max(int(jnp.ceil(max_sigma * 3)), 0)
    result = jnp.pad(data, ((radius, radius), (radius, radius), (0, 0)), mode='reflect') if radius > 0 else data.copy()
    
    # 2D FFT in JAX
    result_fft = jnp.fft.fft2(result, axes=(0, 1))
    
    H_p, W_p, C = result.shape
    u = jnp.fft.fftfreq(H_p)[:, None, None]
    v = jnp.fft.fftfreq(W_p)[None, :, None]
    
    for _ in range(iterations):
        k_u = jnp.exp(-2.0 * (jnp.pi * u * sigma)**2)
        k_v = jnp.exp(-2.0 * (jnp.pi * v * sigma)**2)
        blurred_fft = result_fft * k_u * k_v
        
        result_fft = diffusion_fraction * blurred_fft + (1 - diffusion_fraction) * result_fft
        sigma *= growth
        diffusion_fraction *= decay
        
    result = jnp.fft.ifft2(result_fft, axes=(0, 1)).real

    if radius > 0:
        return result[radius:-radius, radius:-radius, :]
    return result

def _strength_to_scatter(strength: float, family: str) -> float:
    if strength <= 0:
        return 0.0
    log_strength = jnp.log2(jnp.clip(strength, 1e-6, None))
    log_breaks = jnp.log2(_DIFFUSION_STRENGTH_BREAKPOINTS)
    base_total = float(jnp.interp(log_strength, log_breaks, _DIFFUSION_STRENGTH_TOTAL_FRACTION))
    gain = _DIFFUSION_FAMILY_TOTAL_GAIN.get(family, 1.0)
    return float(jnp.clip(base_total * gain, 0.0, 0.99))

def _expand_group(group_cfg: dict, *, kind: str):
    lambda_center = float(group_cfg['lambda_um'])
    spread = float(group_cfg.get('spread', 1.0))
    n = max(int(group_cfg.get('n_components', 1)), 1)
    if n == 1 or spread <= 1.0:
        return jnp.array([lambda_center]), jnp.array([1.0])

    log_lo = jnp.log(lambda_center / spread)
    log_hi = jnp.log(lambda_center * spread)
    lambdas = jnp.exp(jnp.linspace(log_lo, log_hi, n))

    if kind == 'bloom':
        alpha = float(group_cfg.get('alpha', 3.0))
        weights = lambdas ** (2.0 - alpha)
    else:
        weights = jnp.ones_like(lambdas)
    weights = weights / weights.sum()
    return lambdas, weights

def _halo_channel_weights(weights, warmth: float):
    n = len(weights)
    if n < 2:
        return jnp.tile(weights, (3, 1))
    warmth = float(jnp.clip(warmth, -1.5, 1.5))
    g = jnp.linspace(-1.0, 1.0, n)
    g = g - jnp.average(g, weights=weights)
    target_total = float(jnp.sum(weights))
    
    out_list = []
    for c in range(3):
        raw = weights * (1.0 + warmth * _HALO_CHANNEL_WARMTH_AXIS[c] * g)
        raw = jnp.maximum(raw, 0.0)
        s = raw.sum()
        val = jnp.where(s > 0.0, raw * (target_total / s), weights)
        out_list.append(val)
    return jnp.stack(out_list, axis=0)

def _resolve_family_cfg(family: str, overrides: dict | None = None) -> dict:
    base = _DIFFUSION_FILTER_SHAPES[family]
    if overrides is None:
        return base
    ci = float(overrides.get('core_intensity', 1.0))
    hi = float(overrides.get('halo_intensity', 1.0))
    bi = float(overrides.get('bloom_intensity', 1.0))
    cs = float(overrides.get('core_size', 1.0))
    hs = float(overrides.get('halo_size', 1.0))
    bs = float(overrides.get('bloom_size', 1.0))
    if ci == 1.0 and hi == 1.0 and bi == 1.0 and cs == 1.0 and hs == 1.0 and bs == 1.0:
        return base
    w_c = float(base['w_c']) * max(ci, 0.0)
    w_h = float(base['w_h']) * max(hi, 0.0)
    w_b = float(base['w_b']) * max(bi, 0.0)
    total = w_c + w_h + w_b
    if total <= 0.0:
        return base
    return {
        **base,
        'core':  {**base['core'],  'lambda_um': float(base['core']['lambda_um'])  * max(cs, 1e-6)},
        'halo':  {**base['halo'],  'lambda_um': float(base['halo']['lambda_um'])  * max(hs, 1e-6)},
        'bloom': {**base['bloom'], 'lambda_um': float(base['bloom']['lambda_um']) * max(bs, 1e-6)},
        'w_c': w_c / total,
        'w_h': w_h / total,
        'w_b': w_b / total,
    }

def _bloom_max_lambda_um(family: str, overrides: dict | None = None) -> float:
    cfg = _resolve_family_cfg(family, overrides)
    bloom = cfg['bloom']
    return float(bloom['lambda_um']) * float(bloom.get('spread', 1.0))

def _overrides_from_params(diffusion_filter) -> dict | None:
    out = {}
    any_set = False
    for key in ('core_intensity', 'halo_intensity', 'bloom_intensity', 'core_size', 'halo_size', 'bloom_size'):
        v = getattr(diffusion_filter, key, 1.0)
        out[key] = float(v)
        if float(v) != 1.0:
            any_set = True
    return out if any_set else None

def _radial_components(
    radius_or_pixel_grid,
    *,
    family: str,
    spatial_scale: float,
    pixel_size_um: float,
    halo_warmth: float,
    overrides: dict | None = None,
) -> dict:
    cfg = _resolve_family_cfg(family, overrides)
    spatial_scale = max(float(spatial_scale), 1e-6)

    core_lambdas, core_weights = _expand_group(cfg['core'], kind='core')
    halo_lambdas, halo_weights = _expand_group(cfg['halo'], kind='halo')
    bloom_lambdas, bloom_weights = _expand_group(cfg['bloom'], kind='bloom')

    halo_per_ch = _halo_channel_weights(halo_weights, halo_warmth)

    core_lambdas_px = core_lambdas * spatial_scale / pixel_size_um
    halo_lambdas_px = halo_lambdas * spatial_scale / pixel_size_um
    bloom_lambdas_px = bloom_lambdas * spatial_scale / pixel_size_um

    r = jnp.asarray(radius_or_pixel_grid)

    def _exp_sum(lambdas_px, weights) -> jnp.ndarray:
        total = jnp.zeros_like(r)
        for wk, lk in zip(weights, lambdas_px):
            lk = max(float(lk), 1e-6)
            total += wk * jnp.exp(-r / lk) / (2.0 * jnp.pi * lk ** 2)
        return total

    core = cfg['w_c'] * _exp_sum(core_lambdas_px, core_weights)
    bloom = cfg['w_b'] * _exp_sum(bloom_lambdas_px, bloom_weights)

    halo_channels = jnp.stack(
        [cfg['w_h'] * _exp_sum(halo_lambdas_px, halo_per_ch[c]) for c in range(3)],
        axis=0,
    )

    return {'core': core, 'halo': halo_channels, 'bloom': bloom}

def diffusion_filter_radial_profile(
    radius_um,
    *,
    family: str = 'black_pro_mist',
    spatial_scale: float = 1.0,
    halo_warmth: float = 0.0,
    overrides: dict | None = None,
) -> dict:
    if family not in _DIFFUSION_FILTER_SHAPES:
        raise ValueError(f"Unknown family: {family}")
    cfg = _resolve_family_cfg(family, overrides)
    effective_warmth = float(cfg.get('halo_warmth_base', 0.0)) + float(halo_warmth)
    parts = _radial_components(
        jnp.asarray(radius_um),
        family=family,
        spatial_scale=spatial_scale,
        pixel_size_um=1.0,
        halo_warmth=effective_warmth,
        overrides=overrides,
    )
    total_per_channel = parts['halo'] + parts['core'][None, ...] + parts['bloom'][None, ...]
    return {
        'core': parts['core'],
        'halo': parts['halo'],
        'bloom': parts['bloom'],
        'total_per_channel': total_per_channel,
    }

def diffusion_filter_psf(
    kernel_shape: tuple[int, int],
    *,
    family: str,
    spatial_scale: float,
    pixel_size_um: float,
    halo_warmth: float = 0.0,
    overrides: dict | None = None,
) -> jnp.ndarray:
    if family not in _DIFFUSION_FILTER_SHAPES:
        raise ValueError(f"Unknown family: {family}")
    cfg = _resolve_family_cfg(family, overrides)
    effective_warmth = float(cfg.get('halo_warmth_base', 0.0)) + float(halo_warmth)

    y, x = jnp.ogrid[:kernel_shape[0], :kernel_shape[1]]
    cy, cx = kernel_shape[0] // 2, kernel_shape[1] // 2
    r = jnp.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    parts = _radial_components(
        r,
        family=family,
        spatial_scale=spatial_scale,
        pixel_size_um=pixel_size_um,
        halo_warmth=effective_warmth,
        overrides=overrides,
    )
    
    psf_list = []
    for c in range(3):
        ch_psf = parts['core'] + parts['halo'][c] + parts['bloom']
        ch_psf /= ch_psf.sum()
        psf_list.append(ch_psf)
        
    return jnp.stack(psf_list, axis=-1)

def apply_diffusion_filter_um(image, diffusion_filter, pixel_size_um):
    if not diffusion_filter.active:
        return image
    if diffusion_filter.strength <= 0 or diffusion_filter.spatial_scale <= 0:
        return image
    family = diffusion_filter.filter_family
    if family not in _DIFFUSION_FILTER_SHAPES:
        raise ValueError(f"Unknown family: {family}")

    p_s = _strength_to_scatter(diffusion_filter.strength, family)
    if p_s <= 0:
        return image

    overrides = _overrides_from_params(diffusion_filter)

    bloom_max_lambda_px = (
        _bloom_max_lambda_um(family, overrides) * diffusion_filter.spatial_scale / pixel_size_um
    )
    radius = int(jnp.ceil(max(8.0 * bloom_max_lambda_px, 5.0)))
    radius = min(radius, max(min(image.shape[:2]) // 2 - 1, 1))

    psf_shape = (2 * radius + 1, 2 * radius + 1)
    halo_warmth = float(getattr(diffusion_filter, 'halo_warmth', 0.0))
    psf_per_channel = diffusion_filter_psf(
        psf_shape,
        family=family,
        spatial_scale=diffusion_filter.spatial_scale,
        pixel_size_um=pixel_size_um,
        halo_warmth=halo_warmth,
        overrides=overrides,
    )

    padded = jnp.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode='reflect')
    
    # 2D fftconvolve per channel in JAX
    blurred_list = []
    for channel in range(image.shape[2]):
        val = jax.scipy.signal.fftconvolve(
            padded[:, :, channel], psf_per_channel[..., channel], mode='same'
        )
        blurred_list.append(val)
        
    blurred = jnp.stack(blurred_list, axis=-1)
    blurred = blurred[radius:-radius, radius:-radius, :]

    return (1.0 - p_s) * image + p_s * blurred
