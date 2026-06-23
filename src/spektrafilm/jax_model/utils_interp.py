import jax.numpy as jnp

def fast_interp(image, x_axis, y_vals):
    """
    Perform 1-D linear interpolation on an N-dimensional array using JAX.
    Matches the signature and semantics of the CPU fast_interp.
    """
    res_channels = [
        jnp.interp(image[..., c], x_axis if x_axis.ndim == 1 else x_axis[:, c], y_vals[:, c])
        for c in range(3)
    ]
    return jnp.stack(res_channels, axis=-1)
