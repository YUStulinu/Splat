"""
Splat's CUDA rasterizer and loss as differentiable operations of Anvil
(https://github.com/YUStulinu/Anvil), so 3D Gaussian splatting can be trained with Anvil's tensors,
autograd and AdamW.

    from splat_anvil import rasterize, photometric_loss, Dataset
    image = rasterize(means, log_scales, quats, opacities, sh_dc, sh_rest, camera, degree)
    loss = photometric_loss(image, target)
    loss.backward()

The rasterizer comes from the native library (splat_capi), which works on the device pointers of the
CuPy arrays inside Anvil tensors, on the same CUDA context and stream.
"""

from .lib import Dataset, lib
from .ops import Rasterize, PhotometricLoss, rasterize, photometric_loss, last_visibility

__all__ = ["Dataset", "lib", "Rasterize", "PhotometricLoss", "rasterize", "photometric_loss", "last_visibility"]
