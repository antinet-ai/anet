"""GeForce Blackwell (SM12x) sparse-attention backend."""

from .kernel import make_kernel

__all__ = ["make_kernel"]
