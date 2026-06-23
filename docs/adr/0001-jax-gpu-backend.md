# Dual JAX/GPU Backend with Mirrored Architecture

To address CPU performance bottlenecks in full-resolution image processing, we decided to implement an optional JAX-based GPU backend parallel to the existing NumPy/Numba backend. We will mirror the CPU code structure and signatures in a new `jax_model` module and enforce numerical equivalence via automated unit tests, ensuring easy updates when the CPU model changes. Dynamic fallback to the NumPy/Numba backend will be used if JAX is unavailable or if no GPU is detected.
