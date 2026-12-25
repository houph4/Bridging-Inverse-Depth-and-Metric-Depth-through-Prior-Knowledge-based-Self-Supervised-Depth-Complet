import torch
import torch.nn as nn
import torch.nn.functional as F


class HAM(nn.Module):
    def __init__(self, num_branches, channels, curvature=1.0):
        """
        Attention-enhanced Hyperbolic Affinity Module (AttentionHAM)

        Args:
            num_branches (int): Number of input branches.
            channels (int): Number of channels in each branch.
            curvature (float): Curvature value for hyperbolic space (default is 1.0).
        """
        super(HAM, self).__init__()
        self.num_branches = num_branches
        self.channels = channels
        if curvature <= 0:
            raise ValueError("Expected a positive curvature magnitude")
        self.curvature = curvature
        self.spatial_fusion = True

        # Channel attention module
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # Projection module
        self.projections = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
            for _ in range(num_branches)
        ])

        # Keep the original parameter names for strict checkpoint loading.
        self.hyperbolic_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

        # Final fusion layer
        self.fusion_layer = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def apply_attention(self, x):
        """Apply channel attention mechanism."""
        attention = self.channel_attention(x)
        return x * attention

    def project(self, x, eps=1e-6):
        """Map each channel vector into the open Poincaré ball."""
        radius = x.norm(p=2, dim=1, keepdim=True) * self.curvature**0.5
        return x * (radius.tanh().clamp_max(1 - eps) / (radius + eps))

    def hyperbolic_distance(self, u, v, eps=1e-6):
        """Poincaré distance between projected features, one value per pixel."""
        c = self.curvature
        du = (1 - c * u.square().sum(1, keepdim=True)).clamp_min(eps)
        dv = (1 - c * v.square().sum(1, keepdim=True)).clamp_min(eps)
        length = (u - v).norm(p=2, dim=1, keepdim=True)
        return 2 * torch.asinh(c**0.5 * length * torch.rsqrt(du * dv)) / c**0.5

    @staticmethod
    def spatial_weight(distance):
        """Mix 5% mean-one spatial attention into the unit gate, per image."""
        flat = distance.flatten(2)
        centered = flat - flat.mean(-1, keepdim=True)
        z = centered / torch.sqrt(centered.square().mean(-1, keepdim=True) + 0.01)
        prob = F.softmax(-z.tanh(), dim=-1)
        return (0.95 + 0.05 * prob * flat.shape[-1]).view_as(distance)

    def forward(self, *inputs):
        if len(inputs) != self.num_branches:
            raise ValueError("Number of input branches must match num_branches")
        features = [self.apply_attention(p(x)) for p, x in zip(self.projections, inputs)]
        fused = features[0]
        for other in features[1:]:
            if self.spatial_fusion:
                d = self.hyperbolic_distance(self.project(fused), self.project(other))
                fused = (fused + other) * self.spatial_weight(d)
            else:
                # Legacy checkpoints used a unit gate.
                fused = fused + other
        return self.fusion_layer(self.hyperbolic_conv(fused))
