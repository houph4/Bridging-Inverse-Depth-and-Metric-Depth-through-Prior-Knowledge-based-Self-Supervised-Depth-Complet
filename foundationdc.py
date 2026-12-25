import torch.nn as nn
import torch
from model_eff import DiffusionModel
from resnet_cbam import HAM
from jet import knn_outlier_removal_multiscale
from scaler import compute_scale_and_shift_theil_sen
import numpy as np

class DepthAlignmentWrapper(nn.Module):
    def __init__(self, knn_model, sample_size=200, inlier_threshold=0.6, k_size=5, threshold=0.01, num_scales=1):
        """
        A PyTorch Module to handle KNN outlier removal and affine alignment.

        Args:
            knn_model: Function for KNN outlier removal (e.g., knn_outlier_removal_multiscale).
            sample_size: Number of samples for affine alignment.
            inlier_threshold: Threshold for inlier ratio during affine alignment.
            k_size: Kernel size for KNN outlier removal.
            threshold: Threshold for KNN outlier detection.
            num_scales: Number of scales for multi-scale KNN.
        """
        super(DepthAlignmentWrapper, self).__init__()
        self.knn_model = knn_model
        self.sample_size = sample_size
        self.inlier_threshold = inlier_threshold
        self.k_size = k_size
        self.threshold = threshold
        self.num_scales = num_scales

    def forward(self, depth_predicted, sparse_depth, device, *, inverse=False, rng=None):
        """Fit the raw prior using only visible sparse measurements."""
        sparse = torch.as_tensor(sparse_depth, device=device, dtype=torch.float32)
        if sparse.ndim == 2:
            sparse = sparse[None, None]
        _, valid = self.knn_model(sparse, k_size=self.k_size, threshold=self.threshold,
                                  num_scales=self.num_scales)
        mask = valid.squeeze().cpu().numpy().astype(bool)
        x = depth_predicted.detach().squeeze().cpu().numpy()
        target = sparse.detach().squeeze().cpu().numpy()
        if inverse:
            target = np.divide(1., target, out=np.zeros_like(target), where=target > 0)

        scale, shift, inliers = compute_scale_and_shift_theil_sen(
            prediction=x, target=target, mask=mask, sample_size=self.sample_size,
            inlier_threshold=self.inlier_threshold, rng=rng
        )
        aligned = x * scale + shift
        high = float(sparse.max())
        if inverse:
            aligned = 1. / np.maximum(aligned, 1. / high)
        aligned = torch.as_tensor(aligned, device=device, dtype=torch.float32)
        return aligned.clamp(float(sparse.min()), high).reshape_as(sparse), inliers


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.RESnet = DiffusionModel()

    def forward(self, depth, est):
        residual, auxiliary = self.RESnet(depth, est)
        return residual + est, auxiliary


class Foundationdc(nn.Module):
    def __init__(self, prior=None):
        super().__init__()
        if prior not in (None, "da2", "da3"):
            raise ValueError("Expected da2, da3 or None (legacy)")
        self.prior = prior
        self.resnet = Net()
        # Legacy .pt models, including VOID, used equal fusion.
        for module in self.resnet.modules():
            if isinstance(module, HAM):
                module.spatial_fusion = prior is not None
        self.alignment = DepthAlignmentWrapper(
            knn_outlier_removal_multiscale, sample_size=20, inlier_threshold=1.0,
            k_size=3, threshold=1, num_scales=1
        )

    def forward(self, sparse_depth, estimated_depth, frame_indices=None, *, batch_alignment=False):
        device = sparse_depth.device
        if self.prior is None or batch_alignment:
            # The training loop and legacy models fit one transform per batch.
            aligned, _ = self.alignment(estimated_depth, sparse_depth, device,
                                        inverse=self.prior == "da2")
        else:
            if sparse_depth.shape != estimated_depth.shape or sparse_depth.ndim != 4 or sparse_depth.shape[1] != 1:
                raise ValueError("Expected matching [B, 1, H, W] inputs")
            if frame_indices is None:
                frame_indices = range(len(sparse_depth))
            if len(frame_indices) != len(sparse_depth):
                raise ValueError("Supply one frame index per image")
            # The calibration seed follows the image, not the batch.
            aligned = []
            for i, index in enumerate(frame_indices):
                z, _ = self.alignment(
                    estimated_depth[i:i + 1], sparse_depth[i:i + 1], device,
                    inverse=self.prior == "da2", rng=np.random.RandomState(10000019 + int(index))
                )
                aligned.append(z)
            aligned = torch.cat(aligned, dim=0)
        return self.resnet(sparse_depth, aligned)
