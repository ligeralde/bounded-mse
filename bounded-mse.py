import torch
import torch.nn as nn
import torch.nn.functional as F

class BoundedMSELoss(nn.Module):
    """
    Bounded Mean Squared Error loss function.

    This loss ignores errors when predictions fall within
    allowed inequality bounds, e.g. for censored data such as:
      - y < some upper limit  → lt_mask=True
      - y > some lower limit  → gt_mask=True
    """

    def __init__(self, reduction: str = "mean"):
        """
        Args:
            reduction (str): 'mean', 'sum', or 'none' — like standard PyTorch losses.
        """
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        lt_mask: torch.Tensor = None,
        gt_mask: torch.Tensor = None,
        weights: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Compute bounded MSE loss.

        Args:
            preds (torch.Tensor): model predictions (N x d)
            targets (torch.Tensor): target values (N x d)
            lt_mask (torch.Tensor): boolean mask for "less than" censored data (same shape)
            gt_mask (torch.Tensor): boolean mask for "greater than" censored data (same shape)
            weights (torch.Tensor): optional weights for each target

        Returns:
            torch.Tensor: scalar or vector of loss values depending on reduction
        """
        if lt_mask is None:
            lt_mask = torch.zeros_like(targets, dtype=torch.bool)
        if gt_mask is None:
            gt_mask = torch.zeros_like(targets, dtype=torch.bool)

        # Apply censoring bounds:
        # - if prediction is below a "<" censored target → replace with target
        # - if prediction is above a ">" censored target → replace with target
        preds = torch.where((preds < targets) & lt_mask, targets, preds)
        preds = torch.where((preds > targets) & gt_mask, targets, preds)

        # Compute squared error
        loss = (preds - targets) ** 2

        # Optional weighting
        if weights is not None:
            loss = loss * weights

        # Reduction
        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        return loss

