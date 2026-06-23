import jax.numpy as jnp
from spektrafilm.runtime.params_schema import DirCouplersParams
from spektrafilm.jax_model.utils_filter import jax_gaussian_filter, jax_exponential_filter
from spektrafilm.jax_model.density_curves import interpolate_exposure_to_density

def compute_density_curves_before_dir_couplers(density_curves, log_exposure, dir_couplers_matrix, positive=False):
    """
    JAX implementation of compute_density_curves_before_dir_couplers.
    """
    if positive:
        density_curves_silver = jnp.nanmax(density_curves, axis=0) - density_curves
    else:
        density_curves_silver = jnp.copy(density_curves)
    
    couplers_amount_curves = jnp.einsum('jk, km->jm', density_curves_silver, dir_couplers_matrix)
    log_exposure_0 = log_exposure[:, None] - couplers_amount_curves
    
    density_curves_corrected_list = []
    for i in range(3):
        if positive:
            val = -jnp.interp(log_exposure, log_exposure_0[:, i], -density_curves[:, i])
        else:
            val = jnp.interp(log_exposure, log_exposure_0[:, i], density_curves[:, i])
        density_curves_corrected_list.append(val)
    return jnp.stack(density_curves_corrected_list, axis=-1)

def compute_dir_couplers_matrix(couplers_params: DirCouplersParams = DirCouplersParams()):
    """
    JAX implementation of compute_dir_couplers_matrix.
    """
    M_self = jnp.array(couplers_params.gamma_samelayer_rgb) * couplers_params.inhibition_samelayer
    M_self = jnp.diag(M_self)
    
    M_inter = jnp.zeros((3, 3))
    # We construct the interlayer part manually using JAX-compatible updates.
    # Note: in JAX we cannot mutate elements directly like M[0,1] = x, but we can do M_inter = M_inter.at[0,1].set(x).
    M_inter = M_inter.at[0, 1].set(couplers_params.gamma_interlayer_r_to_gb[0])
    M_inter = M_inter.at[0, 2].set(couplers_params.gamma_interlayer_r_to_gb[1])
    M_inter = M_inter.at[1, 0].set(couplers_params.gamma_interlayer_g_to_rb[0])
    M_inter = M_inter.at[1, 2].set(couplers_params.gamma_interlayer_g_to_rb[1])
    M_inter = M_inter.at[2, 0].set(couplers_params.gamma_interlayer_b_to_rg[0])
    M_inter = M_inter.at[2, 1].set(couplers_params.gamma_interlayer_b_to_rg[1])
    
    M_inter *= couplers_params.inhibition_interlayer
    return M_self + M_inter

def compute_exposure_correction_dir_couplers(log_raw, density_cmy, density_max,
                                             dir_couplers_matrix,
                                             diffusion_size_pixel,
                                             diffusion_tail_size_pixel=0.0,
                                             diffusion_exp_tail_weight=0.0,
                                             high_exposure_couplers_shift=0.0,
                                             positive=False):
    """
    JAX implementation of compute_exposure_correction_dir_couplers.
    """
    if positive:
        density_silver = density_max - density_cmy
    else:
        density_silver = jnp.copy(density_cmy)
        
    density_silver += high_exposure_couplers_shift * density_silver**2
    log_raw_correction = jnp.einsum('ijk, km->ijm', density_silver, dir_couplers_matrix)
    
    if diffusion_size_pixel > 0:
        core = jax_gaussian_filter(log_raw_correction, diffusion_size_pixel)
        tail = jax_exponential_filter(log_raw_correction, diffusion_tail_size_pixel)
        log_raw_correction = (1 - diffusion_exp_tail_weight) * core + tail * diffusion_exp_tail_weight
        
    log_raw_corrected = log_raw - log_raw_correction
    return log_raw_corrected

def apply_density_correction_dir_couplers(
    density_cmy,
    log_raw,
    pixel_size_um,
    log_exposure,
    density_curves,
    dir_couplers,
    profile_type,
    gamma_factor=1.0,
):
    if not dir_couplers.active:
        return density_cmy

    positive = profile_type == 'positive'
    
    couplers_matrix = compute_dir_couplers_matrix(dir_couplers)
    couplers_matrix *= dir_couplers.amount
    
    density_curves_0 = compute_density_curves_before_dir_couplers(
        density_curves,
        log_exposure,
        couplers_matrix,
        positive=positive,
    )
    density_max = jnp.nanmax(density_curves, axis=0)
    
    if dir_couplers.diffusion_size_um > 0:
        diffusion_size_pixel = dir_couplers.diffusion_size_um / pixel_size_um
        diffusion_tail_size_pixel = dir_couplers.diffusion_tail_um / pixel_size_um
    else:
        diffusion_size_pixel = 0
        diffusion_tail_size_pixel = 0
        
    diffusion_tail_weight = dir_couplers.diffusion_tail_weight
    log_raw_0 = compute_exposure_correction_dir_couplers(
        log_raw,
        density_cmy,
        density_max,
        couplers_matrix,
        diffusion_size_pixel,
        diffusion_tail_size_pixel,
        diffusion_tail_weight,
        positive=positive,
    )
    return interpolate_exposure_to_density(log_raw_0, density_curves_0, log_exposure, gamma_factor)
