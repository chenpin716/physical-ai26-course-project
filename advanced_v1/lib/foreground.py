"""Front RGB only, after Pi0.5's ordinary resize. No simulator segmentation."""

import torch
from torch.nn import functional as F


def expand(x, radius):
    x = F.max_pool2d(x, (1, 2 * radius + 1), 1, (0, radius))
    return F.max_pool2d(x, (2 * radius + 1, 1), 1, (radius, 0))


def foreground(front):
    # Work in RGB. Large smooth surfaces can fade. Keep contrast, color and local structure.
    rgb = (front.float() + 1) * 0.5
    lit = rgb.amax(1, keepdim=True)
    valid = lit.amax(-1, keepdim=True) > 0.04
    value = rgb.mean(1, keepdim=True)
    r, g, b = rgb.split(1, dim=1)
    marker = ((torch.minimum(g, b) - r > 0.375) & (torch.minimum(g, b) > 0.60)) | (
        (r > 0.775) & (b > 0.625) & (g < 0.4)
    )
    # Restrict any background fade to features with a credible foreground contour.
    detail = (expand(value, 1) + expand(-value, 1) > 0.075) & (
        -expand(-valid.float(), 1) > 0.5
    )
    chroma = (lit - rgb.amin(1, keepdim=True) > 0.32) | (g - r > 0.075) | (r - g > 0.16)
    salient = detail | chroma | marker
    close = -expand(-expand(salient.float(), 8), 8)
    area = close
    protected = torch.maximum(area, expand(marker.float(), 1))
    alpha = F.avg_pool2d(protected, 3, 1, 1, count_include_pad=False)
    alpha = torch.maximum(alpha, protected)
    cover = area.mean((2, 3), keepdim=True)
    reliable = (cover > 0.012) & (cover < 0.60)
    alpha = torch.where(valid & reliable, alpha, 1.0)
    # Retain a low-contrast view of the scene for continuity around missed edges.
    view = front * (0.28 + 0.72 * alpha)
    return view, alpha
