import torch
from torch import nn
from torch.nn import functional as F

def physical_loss_fn(pred, target, eps=1e-6, w_lin=1.0, w_log=1.0, w_neg=10.0):

    t_pred, mass_fractions_pred, coverages_pred = pred
    t_target, mass_fractions_target, coverages_target = target
    pred = torch.cat([t_pred.unsqueeze(-1), mass_fractions_pred, coverages_pred], dim=-1)
    target = torch.cat([t_target.unsqueeze(-1), mass_fractions_target, coverages_target], dim=-1)
    lin = F.smooth_l1_loss(pred, target, beta=0.01)

    log = F.smooth_l1_loss(
        torch.log(pred.clamp_min(0) + eps),
        torch.log(target.clamp_min(0) + eps),
        beta=0.5,
    )

    neg = F.relu(-pred).pow(2).mean()
    return w_lin * lin + w_log * log + w_neg * neg

