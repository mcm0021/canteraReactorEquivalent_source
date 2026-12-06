from pathlib import Path
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torch.optim import Adam

from datasets.dataset_basic import BasicDataset
from nets.reactor_net import loss_function
from nets.stoichiometric_net import StoichiometricNet
from datasets.dataset_sotichiometry import StoichiometryDataset
from utils.preprocessing import preprocess_stoichiometry, preprocess_stoichiometry_output, reverse_scaling_torch_batch
from utils.training import physical_loss_fn

TRAIN_INPUT_DATA_PATH = "data/1000_samples/input_train.npy"
TRAIN_OUTPUT_DATA_PATH = "data/1000_samples/output_train.npy"
VALIDATION_INPUT_DATA_PATH = "data/1000_samples/input_val.npy"
VALIDATION_OUTPUT_DATA_PATH = "data/1000_samples/output_val.npy"
ACTUAL_TRAIN_OUTPUT_DATA_PATH = "data/1000_samples/actual_output_train.npy"
ACTUAL_VAL_OUTPUT_DATA_PATH = "data/1000_samples/actual_output_val.npy"

train_data = StoichiometryDataset(
    TRAIN_INPUT_DATA_PATH,
    TRAIN_OUTPUT_DATA_PATH,
    Train=True,
    transform_input=preprocess_stoichiometry,
    transform_output=preprocess_stoichiometry_output,
)

train_data_actual = BasicDataset(
    str(TRAIN_INPUT_DATA_PATH),
    str(ACTUAL_TRAIN_OUTPUT_DATA_PATH),
)

train_scalers = train_data.get_output_scalers()
mean, std = train_data.get_output_mean_std()
pca = train_data.get_pca()
print("Output mean:", mean)
print("Output std:", std)
print("PCA", pca.explained_variance_ratio_)

validation_data = StoichiometryDataset(
    VALIDATION_INPUT_DATA_PATH,
    VALIDATION_OUTPUT_DATA_PATH,
    Train=False,
    transform_input=preprocess_stoichiometry,
    transform_output=preprocess_stoichiometry_output,
    output_scalers=train_scalers,
    mean=mean,
    std=std,
    pca=pca,
)

val_data_actual = BasicDataset(
    str(VALIDATION_INPUT_DATA_PATH),
    str(ACTUAL_VAL_OUTPUT_DATA_PATH),
)

training_loader = DataLoader(train_data, batch_size=128, shuffle=False)
validation_loader = DataLoader(validation_data, batch_size=128, shuffle=False)

actual_training_loader = DataLoader(train_data_actual,
                                    batch_size=128,
                                    shuffle=False)
actual_validation_loader = DataLoader(val_data_actual,
                                      batch_size=128,
                                      shuffle=False)

model = StoichiometricNet(14, 128, 6)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
if device.type == "cuda":
    print("Using GPU for training")

epochs = 5000
optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
loss_fn = nn.MSELoss()

std = torch.tensor(std, device=device, dtype=torch.float32)
mean = torch.tensor(mean, device=device, dtype=torch.float32)

mechanism = Path(__file__).parent / "mechanisms" / "coOxidationRhAlumina.yaml"
model.initialize_prediction_variables(mechanism,
                                      device=device,
                                      dtype=torch.float32)

alpha = 10e-10

for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    num_samples = 0

    for (inputs, targets), (actual_inputs,
                            actual_targets) in zip(training_loader,
                                                   actual_training_loader):
        inputs = inputs.to(device=device, dtype=torch.float32)
        targets = targets.to(device=device, dtype=torch.float32)
        actual_inputs = actual_inputs.to(device=device, dtype=torch.float32)
        actual_targets = actual_targets.to(device=device, dtype=torch.float32)

        optimizer.zero_grad()
        coordinates = model(inputs)
        (mass_fractions, coverages,
         _), t = model.predict_real_from_batch(inputs,
                                               reverse_scaling_torch_batch,
                                               std, mean)
        if any(x is None for x in [mass_fractions, coverages, t]):
            physical_loss = torch.tensor(
                0.0, device=device)  # Assign zero loss if any output is None
        else:
            physical_loss = physical_loss_fn(
                (t, mass_fractions, coverages),
                (actual_targets[:, 1], actual_targets[:, 2:6],
                 actual_targets[:, 6:11]))

        loss = loss_fn(coordinates, targets) + alpha * physical_loss
        loss.backward()
        optimizer.step()

        batch_size = inputs.size(0)
        train_loss += loss.item() * batch_size
        num_samples += batch_size

    if epoch % 100 == 0:
        model.eval()
        validation_loss = 0.0
        val_num_samples = 0
        with torch.no_grad():
            for (inputs, targets), (actual_inputs, actual_targets) in zip(
                    validation_loader, actual_validation_loader):
                inputs = inputs.to(device=device, dtype=torch.float32)
                targets = targets.to(device=device, dtype=torch.float32)
                actual_inputs = actual_inputs.to(device=device,
                                                 dtype=torch.float32)
                actual_targets = actual_targets.to(device=device,
                                                   dtype=torch.float32)

                coordinates = model(inputs)
                (mass_fractions, coverages,
                 _), t = model.predict_real_from_batch(
                     inputs, reverse_scaling_torch_batch, std, mean)
                if any(x is None for x in [mass_fractions, coverages, t]):
                    print(
                        "Warning: Invalid physical state encountered during validation."
                    )
                    continue  # Skip this batch if any of the outputs are None
                physical_loss = physical_loss_fn(
                    (t, mass_fractions, coverages),
                    (actual_targets[:, 1], actual_targets[:, 2:6],
                     actual_targets[:, 6:11]))
                loss_v = loss_fn(coordinates, targets) + alpha * physical_loss

                batch_size = inputs.size(0)
                validation_loss += loss_v.item() * batch_size
                val_num_samples += batch_size

        epoch_train_loss = train_loss / num_samples
        epoch_validation_loss = validation_loss / val_num_samples
        print(f"Epoch {epoch}, Loss: {epoch_train_loss}")
        print(f"Validation Loss: {epoch_validation_loss}")

torch.save(model.state_dict(), "model.pth")
