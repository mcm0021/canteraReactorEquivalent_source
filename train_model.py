import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.dataset_basic_numpy import BasicNpDataset
from nets.reactor_net import Net, loss_function, preprocess_reactor_data
from nets.stoichiometric_net import StoichiometricNet
from datasets.dataset_sotichiometry import StoichiometryDataset
from utils.preprocessing import preprocess_stoichiometry, preprocess_stoichiometry_output, reverse_scaling_torch_batch
from utils.training import physical_loss_fn

TRAIN_INPUT_DATA_PATH = "data/1000_samples/input_train.npy"
TRAIN_OUTPUT_DATA_PATH = "data/1000_samples/output_train.npy"
VALIDATION_INPUT_DATA_PATH = "data/1000_samples/input_val.npy"
VALIDATION_OUTPUT_DATA_PATH = "data/1000_samples/output_val.npy"


def train_stoichiometric_model(device, batch_size=256):
    train_data = StoichiometryDataset(
        TRAIN_INPUT_DATA_PATH,
        TRAIN_OUTPUT_DATA_PATH,
        Train=True,
        transform_input=preprocess_stoichiometry,
        transform_output=preprocess_stoichiometry_output,
        device=device)

    train_scalers = train_data.get_output_scalers()
    mean, std = train_data.get_output_mean_std()
    print("Output mean:", mean)
    print("Output std:", std)

    validation_data = StoichiometryDataset(
        VALIDATION_INPUT_DATA_PATH,
        VALIDATION_OUTPUT_DATA_PATH,
        Train=False,
        transform_input=preprocess_stoichiometry,
        transform_output=preprocess_stoichiometry_output,
        output_scalers=train_scalers,
        mean=mean,
        std=std,
        device=device)

    training_loader = DataLoader(train_data,
                                 batch_size=batch_size,
                                 shuffle=True)
    validation_loader = DataLoader(validation_data,
                                   batch_size=batch_size,
                                   shuffle=False)

    model = StoichiometricNet(14, 128, 6)
    return model, training_loader, validation_loader, train_scalers, mean, std


def train_model(epochs, model, training_loader, validation_loader, optimizer,
                scheduler, loss_fn):

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        num_samples = 0

        for inputs, targets in training_loader:
            optimizer.zero_grad()
            predictions = model(inputs)
            loss = loss_fn(predictions, targets)
            loss.backward()
            optimizer.step()

            batch_size = inputs.size(0)
            train_loss += loss.item() * batch_size
            num_samples += batch_size
        scheduler.step()

        if epoch % 100 == 0:
            model.eval()
            validation_loss = 0.0
            val_num_samples = 0
            with torch.no_grad():
                for batch in validation_loader:
                    inputs, targets = batch
                    predictions = model(inputs)
                    loss_v = loss_fn(predictions, targets)
                    batch_size = inputs.size(0)
                    validation_loss += loss_v.item() * batch_size
                    val_num_samples += batch_size

            epoch_train_loss = train_loss / num_samples
            epoch_validation_loss = validation_loss / val_num_samples
            print(f"Epoch {epoch}, Loss: {epoch_train_loss}")
            print(f"Validation Loss: {epoch_validation_loss}")

    torch.save(model.state_dict(), "model.pth")


def train_reactor_model(input_train,
                        input_val,
                        cov_tr,
                        cov_va,
                        mass_fractions_tr,
                        mass_fractions_va,
                        dT_tr,
                        dT_va,
                        device,
                        batch_size=256):

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_train_feats, input_val_feats, mass_fractions_tr, mass_fractions_va, coverages_tr, coverages_va, z_tr, z_va, mu, sd, mu_t, sd_t = preprocess_reactor_data(
        input_train, input_val, cov_tr, cov_va, mass_fractions_tr,
        mass_fractions_va, dT_tr, dT_va)

    train_dataset = BasicNpDataset(
        input_train_feats,
        np.concatenate([z_tr.reshape(-1, 1), mass_fractions_tr, coverages_tr],
                       axis=1), device)
    val_dataset = BasicNpDataset(
        input_val_feats,
        np.concatenate([z_va.reshape(-1, 1), mass_fractions_va, coverages_va],
                       axis=1), device)

    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = Net(10, species_size=4, coverages_size=5,
                scalar_output_size=1).to(dev)

    return model, train_loader, val_loader, mu, sd, mu_t, sd_t


def main():

    # Load the generated data
    data_path = "data/reactor_data.npz"

    d = np.load(data_path)
    input_train, input_val, cov_train, cov_val, mass_fractions_train, mass_fractions_val, dT_train, dT_val = (
        d[k].astype(np.float64)
        for k in ("input_train", "input_val", "cov_train", "cov_val",
                  "mass_fractions_train", "mass_fractions_val", "dT_train",
                  "dT_val"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("Using GPU for training")

    learning_rate = 1e-3
    epochs = 200
    batch_size = 256

    model, train_loader, validation_loader, mu, sd, mu_t, sd_t = train_reactor_model(
        input_train,
        input_val,
        cov_train,
        cov_val,
        mass_fractions_train,
        mass_fractions_val,
        dT_train,
        dT_val,
        device=device,
        batch_size=batch_size)

    model.to(device)

    opt = torch.optim.AdamW(model.parameters(),
                            lr=learning_rate,
                            weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_model(epochs, model, train_loader, validation_loader, opt, sched,
                loss_function)

    stoi_model, stoi_train_loader, stoi_validation_loader, stoi_scalers, stoi_mean, stoi_std = train_stoichiometric_model(
        device=device, batch_size=batch_size)

    stoi_model.to(device)
    opt_stoi = torch.optim.AdamW(stoi_model.parameters(),
                                 lr=learning_rate,
                                 weight_decay=1e-5)
    sched_stoi = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stoi,
                                                            T_max=epochs)
    train_model(epochs, stoi_model, stoi_train_loader, stoi_validation_loader,
                opt_stoi, sched_stoi, nn.MSELoss())


if __name__ == "__main__":
    main()
