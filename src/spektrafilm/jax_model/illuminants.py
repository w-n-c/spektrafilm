import jax.numpy as jnp
from spektrafilm.model.illuminants import standard_illuminant as cpu_standard_illuminant

def standard_illuminant(type='D65', return_class=False):
    """
    JAX wrapper around standard_illuminant.
    """
    res = cpu_standard_illuminant(type, return_class=return_class)
    if return_class:
        return res
    return jnp.asarray(res)
