import logging

logger = logging.getLogger("spektrafilm.backend")

JAX_AVAILABLE = False
GPU_AVAILABLE = False

try:
    import jax
    JAX_AVAILABLE = True
    try:
        # Check if GPU device exists
        gpu_devices = jax.devices("gpu")
        if len(gpu_devices) > 0:
            GPU_AVAILABLE = True
            logger.info("Running on GPU")
    except (RuntimeError, ValueError):
        pass
except ImportError:
    pass

def get_backend(requested_backend: str = "numpy") -> str:
    """
    Determine the backend to use based on requested backend and GPU/JAX availability.
    Returns either "jax" or "numpy".
    """
    if requested_backend == "jax":
        if not JAX_AVAILABLE:
            logger.warning("JAX requested but not installed. Falling back to CPU/NumPy backend.")
            return "numpy"
        if not GPU_AVAILABLE:
            logger.warning("JAX requested but GPU not detected. Falling back to CPU/NumPy backend.")
            return "numpy"
        return "jax"
    return "numpy"
