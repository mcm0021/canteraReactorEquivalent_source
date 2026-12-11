import math
import torch
import torch.nn as nn
import numpy as np
from torch.nn import functional as F

from sklearn.preprocessing import FunctionTransformer


def preprocess_data(input_data,
                    output_data,
                    scalar_input_max_bounds,
                    scalar_input_min_bounds,
                    scalar_output_max_bounds,
                    scalar_output_min_bounds,
                    func=lambda x: x**0.5,
                    scalar_input_size=5,
                    scalar_output_size=2,
                    MinMax=True):
    """
    Preprocess the input data for the neural network.
    Returns:
    - A PyTorch tensor containing the preprocessed data.
    """

    if MinMax:
        # Min max scaling with provided bounds
        input_data[:, :scalar_input_size] = min_max_scaling(
            input_data[:, :scalar_input_size], scalar_input_min_bounds,
            scalar_input_max_bounds)
        output_data[:, :scalar_output_size] = min_max_scaling(
            output_data[:, :scalar_output_size], scalar_output_min_bounds,
            scalar_output_max_bounds)
    else:
        # Standardization (Z-score normalization)
        input_data[:, :scalar_input_size] = (
            input_data[:, :scalar_input_size] -
            np.mean(input_data[:, :scalar_input_size], axis=0)) / np.std(
                input_data[:, :scalar_input_size], axis=0)
        output_data[:, :scalar_output_size] = (
            output_data[:, :scalar_output_size] -
            np.mean(output_data[:, :scalar_output_size], axis=0)) / np.std(
                output_data[:, :scalar_output_size], axis=0)

    input_data[:, scalar_input_size:] = transform(
        input_data[:, scalar_input_size:], func)
    output_data[:, scalar_output_size:(scalar_output_size + 4)] = transform(
        output_data[:, scalar_output_size:(scalar_output_size + 4)], func)

    return input_data, output_data


def min_max_scaling(data, min_bounds, max_bounds):
    if torch.is_tensor(data):
        data = data.to(dtype=torch.float64)
        min_bounds = torch.as_tensor(min_bounds,
                                     dtype=data.dtype,
                                     device=data.device)
        max_bounds = torch.as_tensor(max_bounds,
                                     dtype=data.dtype,
                                     device=data.device)

        if min_bounds.shape != max_bounds.shape:
            raise ValueError(
                "min_bounds and max_bounds must have the same shape")
        if data.shape[-1] != min_bounds.numel():
            raise ValueError(
                "The number of data features must match the number of bounds")
        if not torch.isfinite(min_bounds).all() or not torch.isfinite(
                max_bounds).all():
            raise ValueError("Scaling bounds must contain only finite values")

        bounds_range = max_bounds - min_bounds
        if torch.any(bounds_range <= 0):
            raise ValueError(
                "Each max bound must be greater than its min bound")

        scaled_data = (data - min_bounds) / bounds_range
        if not torch.isfinite(scaled_data).all():
            raise ValueError("Min-max scaling produced non-finite values")
        return scaled_data

    data = np.asarray(data, dtype=np.float64)
    min_bounds = np.asarray(min_bounds, dtype=np.float64)
    max_bounds = np.asarray(max_bounds, dtype=np.float64)

    if min_bounds.shape != max_bounds.shape:
        raise ValueError("min_bounds and max_bounds must have the same shape")
    if data.shape[-1] != min_bounds.size:
        raise ValueError(
            "The number of data features must match the number of bounds")
    if not np.isfinite(min_bounds).all() or not np.isfinite(max_bounds).all():
        raise ValueError("Scaling bounds must contain only finite values")

    bounds_range = max_bounds - min_bounds
    if np.any(bounds_range <= 0):
        raise ValueError("Each max bound must be greater than its min bound")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scaled_data = (data - min_bounds) / bounds_range

    if not np.isfinite(scaled_data).all():
        raise ValueError("Min-max scaling produced non-finite values")
    return scaled_data


def transform(data, func):
    transform = FunctionTransformer(func=func, validate=True)
    return transform.fit_transform(data)


def denormalize_data_Min_Max(data, min_bounds, max_bounds):
    """
    Denormalize the data using the provided min and max bounds.
    """
    return data * (max_bounds - min_bounds) + min_bounds


def preprocess_reactor_data(input_train, input_val, cov_train, cov_val,
                            mass_fractions_train, mass_fractions_val, dT_train,
                            dT_val):

    input_train_feats = build_features(input_train, n_gas=4)
    input_val_feats = build_features(input_val, n_gas=4)

    mu, sd = input_train_feats.mean(0), input_train_feats.std(0)
    sd[sd < 1e-8] = 1.0
    input_train_feats = (input_train_feats - mu) / sd
    input_val_feats = (input_val_feats - mu) / sd

    mass_fractions_train = prepare_simplex(mass_fractions_train.reshape(-1, 4),
                                           floor=1e-20)
    coverages_train = prepare_simplex(cov_train, floor=1e-16)
    mass_fractions_val = prepare_simplex(mass_fractions_val.reshape(-1, 4),
                                         floor=1e-20)
    coverages_val = prepare_simplex(cov_val, floor=1e-16)

    dT_train = dT_train.reshape(-1)
    dT_val = dT_val.reshape(-1)

    z_train = np.arcsinh(dT_train)
    z_val = np.arcsinh(dT_val)

    mu_t, sd_t = z_train.mean(), max(z_train.std(), 1e-8)
    z_train = (z_train - mu_t) / sd_t
    z_val = (z_val - mu_t) / sd_t

    return (input_train_feats, input_val_feats, mass_fractions_train,
            mass_fractions_val, coverages_train, coverages_val, z_train, z_val,
            mu, sd, mu_t, sd_t)


def build_features(inputs, n_gas):
    T, P, por, t, A = (inputs[:, i] for i in range(5))
    mass_fractions = inputs[:, 5:5 + n_gas]
    coverages = inputs[:, 5 + n_gas:]
    return np.concatenate([
        np.stack([1000.0 / T,
                  np.log10(P), por,
                  np.log10(t),
                  np.log10(A)],
                 axis=1),
        np.log10(np.clip(mass_fractions, 1e-20, None)),
        np.log10(np.clip(coverages, 1e-16, None)),
        coverages,
    ],
                          axis=1)


def prepare_simplex(a, floor):
    a = np.clip(a, floor, None)
    return a / a.sum(axis=1, keepdims=True)


def loss_function(predictions,
                  targets,
                  w_t=1.0,
                  w_species=1.0,
                  w_coverages=1.0):
    tp_predictions, species_predictions, coverages_predictions = predictions
    tp_targets, species_targets, coverages_targets = targets

    loss_tp = F.smooth_l1_loss(tp_predictions, tp_targets, beta=1.0)
    loss_species = single_loss(species_predictions,
                               species_targets,
                               floor=1e-20)
    loss_coverages = single_loss(coverages_predictions,
                                 coverages_targets,
                                 floor=1e-16)

    total_loss = (w_t * loss_tp + w_species * loss_species +
                  w_coverages * loss_coverages)
    return total_loss  #, (loss_tp, loss_species, loss_coverages)


def single_loss(log_predictions, targets, floor, w_log=1.0, w_lin=10.0):
    loss_log = F.smooth_l1_loss(log_predictions.clamp_min(math.log(floor)),
                                torch.log(targets),
                                beta=0.5)
    loss_lin = F.smooth_l1_loss(log_predictions.exp(), targets, beta=0.01)
    return w_log * loss_log + w_lin * loss_lin


class Net(nn.Module):

    def __init__(self,
                 scalar_input_size,
                 species_size,
                 coverages_size,
                 scalar_output_size,
                 hidden_size=256,
                 depth=4):
        super(Net, self).__init__()

        layers, d = [], scalar_input_size + species_size + coverages_size
        for _ in range(depth):
            layers += [nn.Linear(d, hidden_size), nn.SiLU()]
            d = hidden_size

        self.shared_layers = nn.Sequential(*layers)
        self.tp_head = nn.Linear(hidden_size, scalar_output_size)
        self.species_head = nn.Sequential(nn.Linear(hidden_size, species_size))
        self.coverages_head = nn.Sequential(
            nn.Linear(hidden_size, coverages_size))

    def forward(self, x):
        shared_output = self.shared_layers(x)
        tp_output = self.tp_head(shared_output).squeeze(-1)
        log_species = F.log_softmax(self.species_head(shared_output), dim=-1)
        log_coverages = F.log_softmax(self.coverages_head(shared_output),
                                      dim=-1)

        return tp_output, log_species, log_coverages

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            tp_output, species_output, coverages_output = self.forward(x)
        return tp_output, species_output, coverages_output
