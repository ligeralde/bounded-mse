import torch
from bounded_mse_loss import BoundedMSELoss

# Example data
preds = torch.tensor([0.5, 1.2, 3.0, 5.5])
targets = torch.tensor([1.0, 1.0, 3.0, 5.0])
lt_mask = torch.tensor([True, False, False, False])  # "<" censoring
gt_mask = torch.tensor([False, True, False, False])  # ">" censoring

criterion = BoundedMSELoss()
loss = criterion(preds, targets, lt_mask=lt_mask, gt_mask=gt_mask)
print(loss.item())
