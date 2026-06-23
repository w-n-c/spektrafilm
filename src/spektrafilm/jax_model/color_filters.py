import jax.numpy as jnp
import jax.scipy.special
from spektrafilm.config import SPECTRAL_SHAPE

def sigmoid_erf(x, center, width=1):
    """
    Sigmoid error function in JAX.
    """
    return jax.scipy.special.erf((x - center) / width) * 0.5 + 0.5

def compute_band_pass_filter(filter_uv=[1, 410, 8], filter_ir=[1, 675, 15]):
    """
    JAX version of compute_band_pass_filter.
    """
    amp_uv = filter_uv[0]
    wl_uv = filter_uv[1]
    width_uv = filter_uv[2]
    
    amp_ir = filter_ir[0]
    wl_ir = filter_ir[1]
    width_ir = filter_ir[2]
    
    amp_uv = jnp.clip(amp_uv, 0, 1)
    amp_ir = jnp.clip(amp_ir, 0, 1)
    
    wl = jnp.asarray(SPECTRAL_SHAPE.wavelengths)
    f_uv = 1.0 - amp_uv + amp_uv * sigmoid_erf(wl, wl_uv, width=width_uv)
    f_ir = 1.0 - amp_ir + amp_ir * sigmoid_erf(wl, wl_ir, width=-width_ir)
    band_pass_filter = f_uv * f_ir
    return band_pass_filter
