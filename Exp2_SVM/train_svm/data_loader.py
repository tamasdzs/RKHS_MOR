#----------------------------------------------------------------------------
# Dataset loader for the BPS accelerometer data used to train the SVM FOM.
# (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
# E-mail: dozsa.tamas@sztaki.hu
#
# Last modified: 23.09.2026
#
# Refactored with the help of Claude Sonnet
#----------------------------------------------------------------------------

"""Dataset loader for the BPS accelerometer data used to train the SVM FOM."""

import scipy.io as sio
import torch
from torch.utils.data import Dataset


class BPSDataTorch(Dataset):
    """Loads the BPS accelerometer dataset (BPS.mat) as a torch Dataset.

    The .mat file stores `data.samples` with shape (channel, sample, time)
    and `data.labels1` with shape (sample, 1); both are converted here to
    torch tensors and reshaped/squeezed into the (sample, channel, time)
    convention expected by the rest of the pipeline. The dataset is shuffled
    once at load time so that a fixed-fraction train/test split is unbiased.
    """

    def __init__(self, path='data/BPS.mat', do_normalize=False, device=None):
        mat = sio.loadmat(path)
        self.samples = torch.tensor(
            mat['data']['samples'][0][0], device=device, dtype=torch.float32)
        self.labels = torch.tensor(
            mat['data']['labels1'][0][0], device=device, dtype=torch.float32)

        self.samples = self.samples.permute(1, 0, 2)
        self.labels = torch.squeeze(self.labels)

        if do_normalize:
            for k in range(self.samples.shape[0]):
                for j in range(self.samples[k].shape[1]):
                    sig = self.samples[k, j, :]
                    sig = (sig - torch.mean(sig)) / torch.std(sig)
                    self.samples[k, j, :] = sig

        perm = torch.randperm(self.samples.shape[0])
        self.samples = self.samples[perm, :, :]
        self.labels = self.labels[perm]

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        return self.samples[index, :, :], self.labels[index]
