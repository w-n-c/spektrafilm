import jax.numpy as jnp
import jax.scipy.ndimage
from spektrafilm.jax_model.utils_interp import fast_interp

def interpolate_exposure_to_density(log_exposure_rgb, density_curves, log_exposure, gamma_factor):
    """
    Interpolates the exposure values to density values using JAX.
    """
    if jnp.size(gamma_factor) == 1:
        gamma_factor = jnp.array([gamma_factor, gamma_factor, gamma_factor])
    gamma_factor = jnp.array(gamma_factor)
    return fast_interp(
        log_exposure_rgb,
        log_exposure[:, None] / gamma_factor[None, :],
        density_curves
    )

def interp_density_cmy_layers(density_cmy, density_curves, density_curves_layers, positive_film=False):
    """
    Interpolates CMY density to layers using JAX.
    """
    res_list = []
    for ch in range(3):
        x_val = jnp.repeat(density_cmy[:, :, ch, jnp.newaxis], 3, axis=-1)
        if positive_film:
            layer_val = fast_interp(-x_val, -density_curves[:, ch], density_curves_layers[:, :, ch])
        else:
            layer_val = fast_interp(x_val, density_curves[:, ch], density_curves_layers[:, :, ch])
        res_list.append(layer_val)
    return jnp.stack(res_list, axis=-1)

def apply_gamma_shift_correction(log_exposure, density_curves, gamma_correction, log_exposure_correction):
    """
    Apply gamma shift correction using JAX.
    """
    dc_out_list = []
    for i in range(3):
        val = jnp.interp(log_exposure, log_exposure / gamma_correction[i] + log_exposure_correction[i], density_curves[:, i])
        dc_out_list.append(val)
    return jnp.stack(dc_out_list, axis=-1)

def remove_viewing_glare_comp(le, dc, factor=0.2, density=1.0, transition=0.3):
    """
    Removes viewing glare compensation using JAX.
    """
    def _measure_slope(le, density_curve, le_center, range_ev=1):
        le_delta = jnp.log10(2**range_ev)/2
        le_0 = le_center - le_delta
        le_1 = le_center + le_delta
        density_0 = jnp.interp(le_0, le, density_curve)
        density_1 = jnp.interp(le_1, le, density_curve)
        slope = (density_1 - density_0)/(le_1 - le_0)
        return slope

    dc_mean = jnp.mean(dc, axis=1)
    le_center = jnp.interp(density, dc_mean, le)
    slope = _measure_slope(le, dc_mean, le_center)
    le_step = jnp.mean(jnp.diff(le))
    
    dc_out_list = []
    for i in range(3):
        le_nl = jnp.copy(le)
        le_nl = jnp.where(le > le_center, le - (le - le_center) * factor, le)
        le_transition = transition / slope
        le_nl = jax.scipy.ndimage.gaussian_filter(le_nl, le_transition / le_step)
        dc_out_list.append(jnp.interp(le_nl, le, dc[:, i]))
    return jnp.stack(dc_out_list, axis=-1)
