import jax.numpy as jnp
import jax.scipy.ndimage

def apply_lut_cubic_2d(lut, image):
    """
    Applies a 2D LUT (shape: LxLxC) to an image (shape: HxWx2) using JAX cubic map_coordinates.
    """
    L = lut.shape[0]
    # Scale coordinates to [0, L-1]
    coords = jnp.stack([image[..., 0] * (L - 1), image[..., 1] * (L - 1)], axis=0)
    
    output_channels = []
    for c in range(lut.shape[2]):
        out_c = jax.scipy.ndimage.map_coordinates(
            lut[..., c],
            coords,
            order=3,
            mode='reflect'
        )
        output_channels.append(out_c)
    return jnp.stack(output_channels, axis=-1)
