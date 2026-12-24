import torch
from torch import nn

import numpy as np

class ADFSoftmax(nn.Module):
    def __init__(self, dim=1, max_variance=8.0, expm1_threshold=0.5, min_variance=1e-6):
        super().__init__()
        self.dim = dim
        self.max_variance = max_variance        # keeps exp(s2) finite in FP16
        self.expm1_threshold = expm1_threshold

        def expm1(self, x, eps=1e-2):
            small = torch.abs(x) < eps

        # 5th-order Taylor series
        taylor = x * (
            1
            + x * (
                0.5
                + x * (
                    1.0 / 6.0
                    + x * (
                        1.0 / 24.0
                        + x * (1.0 / 120.0)
                    )
                )
            )
        )
        return torch.where(small, taylor, torch.exp(x) - 1.0)

    def forward(self, mu: torch.Tensor, s2: torch.Tensor, dim: int = 1,
                independence: bool = False):
        s2 = self.keep_variance(s2)
        m = mu + 0.5 * s2                          # log of log-normal means
        max_vals, _ = torch.max(m, self.dim, keepdim=True)
        w = torch.exp(m - max_vals)   # in (0, 1], max = 1
        mu_d = w.sum(dim=dim, keepdim=True)                 # in [1, K]
        mean = w / mu_d                                      # = softmax(m)
        cv2_j = self.expm1(s2)                    # Var[y_j]/E[y_j]^2, mu-free
        var_d = (w * w * cv2_j).sum(dim=dim, keepdim=True)
        cv2_d = var_d / (mu_d * mu_d)              # Var[d]/E[d]^2
        rel = cv2_j + cv2_d
        if not independence:
            # y_j also appears in the denominator: Cov(y_j, d) = Var(y_j)
            rel = rel - 2.0 * w * cv2_j / mu_d
            var = mean * mean * rel                    # [34]: (mu_j/mu_d)^2 (CV_j^2 + CV_d^2)
            var = self.keep_variance(s2)
        return mean, var
