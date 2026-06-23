import jax.numpy as jnp

def density_to_light(density, light):
    """
    JAX version of density_to_light.
    """
    transmitted = 10.0**(-density)
    transmitted = transmitted * jnp.asarray(light)
    return jnp.nan_to_num(transmitted)
