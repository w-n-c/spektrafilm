import jax.numpy as jnp
import jax.random as jrand
from spektrafilm.jax_model.density_curves import interp_density_cmy_layers
from spektrafilm.runtime.params_schema import GrainParams
from spektrafilm.jax_model.utils_filter import jax_gaussian_filter

def jax_layer_particle_model(density,
                             density_max=2.2,
                             n_particles_per_pixel=10,
                             grain_uniformity=0.98,
                             key=None,
                             blur_particle=0.0,
                             method='poisson_binomial'):
    """
    JAX version of layer_particle_model.
    """
    if key is None:
        key = jrand.PRNGKey(42)
        
    probability_of_development = density / density_max
    probability_of_development = jnp.clip(probability_of_development, 1e-6, 1.0 - 1e-6)
    od_particle = density_max / n_particles_per_pixel
    
    key1, key2 = jrand.split(key)
    
    if method == 'gamma_beta':
        alpha_gamma = n_particles_per_pixel / (1.0 - grain_uniformity + 1e-6)
        seeds = jrand.gamma(key1, alpha_gamma, shape=density.shape) * (1.0 - grain_uniformity + 1e-6)
        
        a_beta = probability_of_development * n_particles_per_pixel
        b_beta = (1.0 - probability_of_development) * n_particles_per_pixel
        grain = jrand.beta(key2, a_beta, b_beta, shape=density.shape) * seeds * od_particle
        
    elif method == 'poisson_binomial':
        saturation = 1.0 - probability_of_development * grain_uniformity * (1.0 - 1e-6)
        lam = n_particles_per_pixel / saturation
        seeds = jrand.poisson(key1, lam, shape=density.shape)
        
        # JAX binomial needs integer trials and float success probabilities
        grain = jrand.binomial(key2, seeds.astype(jnp.int32), probability_of_development)
        grain = grain.astype(jnp.float64) * od_particle * saturation
    else:
        grain = jnp.zeros_like(density)
        
    if blur_particle > 0:
        grain = jax_gaussian_filter(grain, blur_particle * jnp.sqrt(od_particle))
        
    return grain

def add_micro_structure(density_cmy_out, micro_structure, pixel_size_um, key=None):
    """
    JAX version of add_micro_structure.
    """
    grain_micro_structure_blur_pixel = micro_structure[0] / pixel_size_um
    grain_micro_structure_sigma = micro_structure[1] * 0.001 / pixel_size_um
    
    if grain_micro_structure_sigma > 0.05:
        if key is None:
            key = jrand.PRNGKey(12345)
            
        m = 1.0
        s = grain_micro_structure_sigma
        var = s**2
        mu = jnp.log(m / jnp.sqrt(1.0 + var / m**2))
        sigma_ln = jnp.sqrt(jnp.log(1.0 + var / m**2))
        
        normal_samples = jrand.normal(key, shape=density_cmy_out.shape)
        clumping = jnp.exp(normal_samples * sigma_ln + mu)
        
        if grain_micro_structure_blur_pixel > 0.4:
            clumping = jax_gaussian_filter(clumping, grain_micro_structure_blur_pixel)
        density_cmy_out = density_cmy_out * clumping
        
    return density_cmy_out

def apply_grain_to_density(density_cmy,
                           pixel_size_um=10,
                           particle_area_um2=0.2,
                           particle_scale=[1,0.8,3],
                           density_min=[0.03,0.06,0.04],
                           density_max_curves=[2.2,2.2,2.2],
                           grain_uniformity=[0.98,0.98,0.98],
                           grain_blur=1.0,
                           n_sub_layers=1,
                           fixed_seed=None,
                           ):
    """
    JAX version of apply_grain_to_density.
    """
    density_min = jnp.array(density_min)
    density_max = density_max_curves + density_min
    pixel_area_um2 = pixel_size_um**2
    particle_area_um2 = particle_area_um2 * jnp.array(particle_scale)
    n_particles_per_pixel = pixel_area_um2 / particle_area_um2
    sigma_blur_pixel = grain_blur
    
    base_seed = 42 if fixed_seed is None else fixed_seed
    root_key = jrand.PRNGKey(base_seed)
    
    if n_sub_layers > 1:
        n_particles_per_pixel = n_particles_per_pixel / n_sub_layers
        
    density_cmy = density_cmy + density_min
    keys = jrand.split(root_key, 3 * n_sub_layers)
    
    res_channels = []
    for ch in range(3):
        ch_out = jnp.zeros_like(density_cmy[:, :, ch])
        for sl in range(n_sub_layers):
            key_idx = ch * n_sub_layers + sl
            ch_out += jax_layer_particle_model(
                density_cmy[:, :, ch],
                density_max=density_max[ch],
                n_particles_per_pixel=n_particles_per_pixel[ch],
                grain_uniformity=grain_uniformity[ch],
                key=keys[key_idx]
            )
        res_channels.append(ch_out)
        
    density_cmy_out = jnp.stack(res_channels, axis=-1)
    density_cmy_out /= n_sub_layers
    density_cmy_out -= density_min
    
    if sigma_blur_pixel > 0.4:
        density_cmy_out = jax_gaussian_filter(density_cmy_out, sigma_blur_pixel)
        
    return density_cmy_out

def apply_grain_to_density_layers(density_cmy_layers,
                                  density_max_layers,
                                  pixel_size_um=10,
                                  particle_area_um2=0.2,
                                  particle_scale=[1,0.8,3],
                                  particle_scale_layers=[3,1,0.3],
                                  density_min=[0.03,0.06,0.04],
                                  grain_uniformity=[0.98,0.98,0.98],
                                  grain_blur=1.0,
                                  grain_blur_dye_clouds_um=1.0,
                                  grain_micro_structure=(0.1, 30),
                                  fixed_seed=None,
                                  use_fast_stats=False,
                                  ):
    """
    JAX version of apply_grain_to_density_layers.
    """
    density_max_total = jnp.sum(density_max_layers, axis=0)
    density_max_fractions = density_max_layers / density_max_total[None, :]
    density_min_layers = density_max_fractions * jnp.array(density_min)[None, :]
    density_max_layers = density_max_layers + density_min_layers
    
    pixel_area_um2 = pixel_size_um**2
    particle_area_um2_layers = (
        particle_area_um2 * 
        jnp.array(particle_scale)[None, :] * 
        jnp.array(particle_scale_layers)[:, None]
    )
    n_particles_per_pixel = pixel_area_um2 * density_max_fractions / particle_area_um2_layers

    base_seed = 42 if fixed_seed is None else fixed_seed
    root_key = jrand.PRNGKey(base_seed)
    
    # Split keys for 3 channels * 3 sublayers, plus 1 key for micro-structure
    sub_keys = jrand.split(root_key, 10)
    
    density_cmy_layers = density_cmy_layers + density_min_layers
    
    # We aggregate density_cmy_out (shape H, W, 3)
    res_channels = []
    for ch in range(3):
        ch_out = jnp.zeros(density_cmy_layers.shape[0:2])
        for sl in range(3):
            key_idx = ch * 3 + sl
            ch_out += jax_layer_particle_model(
                density_cmy_layers[:, :, sl, ch],
                density_max=density_max_layers[sl, ch],
                n_particles_per_pixel=n_particles_per_pixel[sl, ch],
                grain_uniformity=grain_uniformity[ch],
                key=sub_keys[key_idx],
                blur_particle=grain_blur_dye_clouds_um
            )
        res_channels.append(ch_out)
        
    density_cmy_out = jnp.stack(res_channels, axis=-1)
    
    # Apply micro-structure
    density_cmy_out = add_micro_structure(density_cmy_out, grain_micro_structure, pixel_size_um, key=sub_keys[9])
    
    density_cmy_out -= jnp.array(density_min)
    
    if grain_blur > 0:
        density_cmy_out = jax_gaussian_filter(density_cmy_out, grain_blur)
        
    return density_cmy_out

def apply_grain(
    density_cmy,
    pixel_size_um,
    grain: GrainParams,
    density_curves,
    density_curves_layers,
    profile_type,
    bypass_grain=False,
    use_fast_stats=False,
):
    if not grain.active or bypass_grain:
        return density_cmy

    if not grain.sublayers_active:
        density_max = jnp.nanmax(density_curves, axis=0)
        return apply_grain_to_density(
            density_cmy,
            pixel_size_um=pixel_size_um,
            particle_area_um2=grain.particle_area_um2,
            particle_scale=grain.particle_scale,
            density_min=grain.density_min,
            density_max_curves=density_max,
            grain_uniformity=grain.uniformity,
            grain_blur=grain.blur,
            n_sub_layers=grain.n_sub_layers,
        )

    density_cmy_layers = interp_density_cmy_layers(
        density_cmy,
        density_curves,
        density_curves_layers,
        positive_film=profile_type == 'positive',
    )
    density_max_layers = jnp.nanmax(density_curves_layers, axis=0)
    return apply_grain_to_density_layers(
        density_cmy_layers,
        density_max_layers=density_max_layers,
        pixel_size_um=pixel_size_um,
        particle_area_um2=grain.particle_area_um2,
        particle_scale=grain.particle_scale,
        particle_scale_layers=grain.particle_scale_layers,
        density_min=grain.density_min,
        grain_uniformity=grain.uniformity,
        grain_blur=grain.blur,
        grain_blur_dye_clouds_um=grain.blur_dye_clouds_um,
        grain_micro_structure=grain.micro_structure,
        use_fast_stats=use_fast_stats,
    )
