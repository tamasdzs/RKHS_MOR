#----------------------------------------------------------------------------
# Feature-extraction helpers used to turn raw accelerometer windows into fixed-length feature vectors for the SVM classifier.
# (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
# E-mail: dozsa.tamas@sztaki.hu
#
# Last modified: 23.09.2026
#
# Refactored with the help of Claude Sonnet
#----------------------------------------------------------------------------

"""Feature-extraction helpers used to turn raw accelerometer windows into
fixed-length feature vectors for the SVM classifier.
"""

import numpy as np


def std_feature_transform(samples):
    """Reduce each windowed channel to its standard deviation.

    Parameters
    ----------
    samples : array-like of shape (n_samples, window_length, n_channels)

    Returns
    -------
    features : ndarray of shape (n_samples, n_channels)
    """
    n_samples, n_channels = samples.shape[0], samples[0].shape[1]
    features = np.zeros((n_samples, n_channels))
    for k in range(n_samples):
        for j in range(n_channels):
            features[k, j] = np.std(samples[k][:, j].numpy())
    return features
