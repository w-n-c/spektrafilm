import numpy as np
import jax.numpy as jnp
from spektrafilm.jax_model.couplers import apply_density_correction_dir_couplers
from spektrafilm.jax_model.density_curves import interpolate_exposure_to_density
from spektrafilm.jax_model.grain import apply_grain
from spektrafilm.utils.morph_curves import apply_print_curves_morph

def compute_density_spectral(
    channel_density,
    density_cmy,
    base_density=None,
):
    """
    JAX version of compute_density_spectral.
    """
    density_spectral = jnp.einsum('ijk, lk->ijl', density_cmy, jnp.asarray(channel_density))
    if base_density is not None:
        density_spectral += jnp.asarray(base_density)
    return density_spectral

def develop_simple(
    log_raw,
    log_exposure,
    density_curves,
    gamma_factor=1.0,
):
    """
    JAX version of develop_simple.
    """
    return interpolate_exposure_to_density(log_raw, density_curves, log_exposure, gamma_factor)

def develop(
    log_raw,
    pixel_size_um,
    log_exposure,
    density_curves,
    density_curves_layers,
    dir_couplers,
    grain,
    profile_type,
    gamma_factor=1.0,
    bypass_grain=False,
    use_fast_stats=False,
):
    """
    JAX version of develop.
    """
    density_curves = jnp.asarray(density_curves)
    normalized_density_curves = density_curves - jnp.nanmin(density_curves, axis=0)

    density_cmy = develop_simple(
        log_raw,
        log_exposure,
        normalized_density_curves,
        gamma_factor=gamma_factor,
    )
    density_cmy = apply_density_correction_dir_couplers(
        density_cmy,
        log_raw,
        pixel_size_um,
        log_exposure,
        normalized_density_curves,
        dir_couplers,
        profile_type,
        gamma_factor=gamma_factor,
    )
    return apply_grain(
        density_cmy,
        pixel_size_um,
        grain,
        normalized_density_curves,
        density_curves_layers,
        profile_type,
        bypass_grain=bypass_grain,
        use_fast_stats=use_fast_stats,
    )

def develop_print_morph(
    log_raw,
    log_exposure,
    density_curves_model,
    density_curves_morph,
    profile_type='negative',
):
    """
    JAX version of develop_print_morph.
    """
    density_curves_morphed = apply_print_curves_morph(
        np.asarray(log_exposure),
        density_curves_model,
        density_curves_morph,
        profile_type=profile_type,
    )
    density_curves_morphed_jax = jnp.asarray(density_curves_morphed)
    
    return interpolate_exposure_to_density(
        log_raw,
        density_curves_morphed_jax,
        log_exposure,
        gamma_factor=1.0,
    )
