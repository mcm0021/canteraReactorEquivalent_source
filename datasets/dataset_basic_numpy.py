import numpy as np
import torch

from torch.utils.data import Dataset


class BasicNpDataset(Dataset):

    def __init__(self,
                 input_data,
                 output_data,
                 device,
                 input_transform=None,
                 output_transform=None):
        self.input_transform = input_transform
        self.output_transform = output_transform

        self.input_data = input_data
        self.output_data = output_data
        self.device = device

    def __len__(self):
        return len(self.input_data)

    def __getitem__(self, idx):
        input = self.input_data[idx]
        target = self.output_data[idx]
        z_T = target[0]
        mass_fractions = target[1:5]
        coverages = target[5:]

        if self.input_transform:
            input = self.input_transform(input)
        if self.output_transform:
            target = self.output_transform(target)

        return torch.tensor(
            input, dtype=torch.float32,
            device=self.device), (torch.tensor(z_T,
                                               dtype=torch.float32,
                                               device=self.device),
                                  torch.tensor(mass_fractions,
                                               dtype=torch.float32,
                                               device=self.device),
                                  torch.tensor(coverages,
                                               dtype=torch.float32,
                                               device=self.device))
