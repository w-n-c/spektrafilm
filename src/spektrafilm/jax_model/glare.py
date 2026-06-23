import jax.numpy as jnp
import jax.random as jrand
from spektrafilm.jax_model.utils_filter import jax_gaussian_filter

def add_glare(xyz: jnp.ndarray, illuminant_xyz: jnp.ndarray, glare, key=None) -> jnp.ndarray:
    """
    JAX version of add_glare.
    """
    if glare is not None and glare.active and glare.percent > 0:
        if key is None:
            key = jrand.PRNGKey(9999)
        glare_amount = compute_random_glare_amount(
            glare.percent,
            glare.roughness,
            glare.blur,
            xyz.shape[:2],
            key=key
        )
        xyz = xyz + glare_amount[:, :, None] * jnp.asarray(illuminant_xyz)[None, None, :]
    return xyz

def compute_random_glare_amount(amount, roughness, blur, shape, key):
    mean_arr = amount * jnp.ones(shape)
    std_arr = roughness * amount * jnp.ones(shape)
    
    # Generate lognormal
    m = mean_arr
    s = std_arr
    var = s**2
    mu = jnp.log(m / jnp.sqrt(1.0 + var / m**2))
    sigma_ln = jnp.sqrt(jnp.log(1.0 + var / m**2))
    normal_samples = jrand.normal(key, shape=shape)
    random_glare = jnp.exp(normal_samples * sigma_ln + mu)
    
    random_glare = jax_gaussian_filter(random_glare, blur)
    random_glare /= 100.0
    return random_glare
