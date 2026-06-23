import jax.numpy as jnp
import jax.scipy.ndimage

_EXPONENTIAL_GAUSSIAN_FITS = {
    2: jnp.array([
        [0.6235, 0.9401],
        [0.3765, 2.5177],
    ]),
    3: jnp.array([
        [0.1633, 0.5360],
        [0.6496, 1.5236],
        [0.1870, 2.7684],
    ]),
}

def jax_gaussian_filter(image, sigma):
    """
    Apply a 2D Gaussian filter per-channel using JAX.
    Matches the signature and output of fast_gaussian_filter.
    """
    if image.ndim == 2:
        return jax.scipy.ndimage.gaussian_filter(image, float(sigma))
    
    # Per-channel sigmas
    c = image.shape[-1]
    if jnp.ndim(sigma) == 0:
        sigmas = [float(sigma)] * c
    else:
        sigmas = [float(s) for s in sigma]
        
    res_channels = [
        jax.scipy.ndimage.gaussian_filter(image[..., ch], sigmas[ch])
        for ch in range(c)
    ]
    return jnp.stack(res_channels, axis=-1)

def jax_exponential_filter(image, decay_constant, n_gaussians=3):
    """
    Apply a 2D exponential filter per-channel using a Gaussian mixture in JAX.
    """
    fit = _EXPONENTIAL_GAUSSIAN_FITS[n_gaussians]
    result = None
    for amplitude, sigma_ratio in fit:
        sigma_k = sigma_ratio * decay_constant
        component = jax_gaussian_filter(image, sigma_k)
        if result is None:
            result = amplitude * component
        else:
            result += amplitude * component
    return result
