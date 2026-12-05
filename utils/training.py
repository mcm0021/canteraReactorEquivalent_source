from torch import nn
from torch.nn import functional as F

def physical_loss_fn(predictions, targets):
    tp_predictions, species_predictions, coverages_predictions = predictions
    tp_targets, species_targets, coverages_targets = targets

    negative_coverage_penalty = min(1, F.relu(-coverages_predictions).pow(2).mean())
    upper_coverage_penalty = min(1, F.relu(coverages_predictions - 1.0).pow(2).mean())
    normalization_penalty = min(1, (coverages_predictions.sum(dim=-1) - 1.0).pow(2).mean())


    return F.relu(-coverages_predictions).square().mean() 


