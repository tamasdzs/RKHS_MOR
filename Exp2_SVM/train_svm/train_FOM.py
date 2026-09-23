#----------------------------------------------------------------------------
# Trains an RBF-kernel SVM classifier on the BPS accelerometer dataset and exports the FOM for the MATLAB MOR pipeline.
# (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
# E-mail: dozsa.tamas@sztaki.hu
#
# Last modified: 23.09.2026
#
# Refactored with the help of Claude Sonnet
#----------------------------------------------------------------------------

"""Train an RBF-kernel SVM classifier on the BPS accelerometer dataset.

The trained model (support vectors, dual coefficients, kernel parameters)
is exported both as a scikit-learn joblib file and as a .mat file, so it
can be loaded directly by the MATLAB model-order-reduction pipeline in
Exp2_SVM.m. The train/test split used to fit the model is also exported,
so the MATLAB postprocessing scripts can evaluate against exactly the same
data.
"""

import os
import random

import joblib
import numpy as np
import scipy.io
import torch
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC
from torch.utils.data import random_split

from data_loader import BPSDataTorch
from preproc_utils import std_feature_transform

# --- Paths (all resolved relative to this script, regardless of the
#     directory the script is launched from) -------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, os.pardir, "data")
MODEL_DIR = os.path.join(SCRIPT_DIR, "trained_model")
BPS_DATA_PATH = os.path.join(DATA_DIR, "BPS.mat")

# --- Training configuration -------------------------------------------
RANDOM_SEED = 0
TRAIN_FRACTION = 0.9   # fraction of the BPS dataset used for training
SVM_GAMMA = 50          # RBF kernel width of the SVM
CHANNELS = [0, 3]       # accelerometer channels used as SVM features
MAKE_DIAGNOSTIC_PLOT = False  # show a 2D support-vector plot after training


def set_all_seeds(seed):
    """Seed python/numpy/torch RNGs so a training run is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_support_vectors(model, train_samples, train_labels, make_plot=False):
    """Print diagnostics about the trained SVM's support vectors, and
    optionally plot them against the training data (2D features only)."""
    sv = model.support_vectors_
    sv_norms = np.linalg.norm(sv, axis=1)

    print(f"n_feat = {sv.shape[1]}, n_SV = {sv.shape[0]}")
    print(f"Support vector norms - min: {sv_norms.min():.4f}  "
          f"max: {sv_norms.max():.4f}  mean: {sv_norms.mean():.4f}")
    print(f"SVs outside unit disk: {np.sum(sv_norms > 1.0)} / {len(sv_norms)}")

    # RKHS norm of the SVM decision function: ||w||^2 = alpha^T K alpha
    dual = model.dual_coef_.squeeze()
    K = rbf_kernel(sv, gamma=model._gamma)
    w_norm = np.sqrt(dual @ K @ dual)
    print(f"||w||_RKHS = {w_norm:.6f}")

    if make_plot and sv.shape[1] == 2:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(train_samples[:, 0], train_samples[:, 1], c=train_labels,
                   cmap='coolwarm', alpha=0.3, s=15, label='Training data')
        ax.scatter(sv[:, 0], sv[:, 1], s=80, facecolors='none',
                   edgecolors='k', linewidths=1.5, label='Support vectors')
        circle = plt.Circle((0, 0), 1.0, color='g', fill=False,
                            linestyle='--', linewidth=1.5, label='Unit disk')
        ax.add_patch(circle)
        ax.set_aspect('equal')
        ax.grid(True)
        ax.axhline(0, color='grey', lw=0.5)
        ax.axvline(0, color='grey', lw=0.5)
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_title('Support vectors vs unit disk')
        ax.legend()
        plt.tight_layout()
        plt.show()


def load_train_test_split():
    """Load the BPS dataset, split it, and reduce each window to per-channel
    standard-deviation features on the two channels used by the SVM."""
    dset = BPSDataTorch(path=BPS_DATA_PATH)

    train_size = int(TRAIN_FRACTION * len(dset))
    test_size = len(dset) - train_size
    train_subset, test_subset = random_split(dset, [train_size, test_size])

    train_samples, train_labels = dset[train_subset.indices]
    test_samples, test_labels = dset[test_subset.indices]

    # Keep only the two channels used as SVM features, then move the time
    # axis before the channel axis so std_feature_transform sees
    # (n_samples, window_length, n_channels).
    train_samples = train_samples[:, CHANNELS, :].permute(0, 2, 1)
    test_samples = test_samples[:, CHANNELS, :].permute(0, 2, 1)

    train_samples = std_feature_transform(train_samples)
    test_samples = std_feature_transform(test_samples)

    train_labels = np.asarray(train_labels).ravel()
    test_labels = np.asarray(test_labels).ravel()

    print("train_samples:", train_samples.shape)
    print("test_samples :", test_samples.shape)
    print("train_labels :", train_labels.shape)
    print("test_labels  :", test_labels.shape)

    return dset, train_samples, train_labels, test_samples, test_labels


def train_svm_on_bps(make_plot=MAKE_DIAGNOSTIC_PLOT):
    """Train an RBF SVM on the BPS dataset and export the model and data
    splits used, so the MATLAB pipeline can reproduce this exact run."""
    set_all_seeds(RANDOM_SEED)

    dset, train_samples, train_labels, test_samples, test_labels = load_train_test_split()

    # Rescale by the largest training-sample norm so all features lie
    # roughly within the unit disk (train and test are scaled consistently).
    max_norm = np.max(np.linalg.norm(train_samples, axis=1))
    train_samples = train_samples / max_norm
    test_samples = test_samples / max_norm
    print(f"Rescaling by max_norm = {max_norm:.4f}")

    model = SVC(gamma=SVM_GAMMA, kernel='rbf', shrinking=False)
    model.fit(train_samples, train_labels)
    check_support_vectors(model, train_samples, train_labels, make_plot=make_plot)

    train_accuracy = model.score(train_samples, train_labels)
    test_accuracy = model.score(test_samples, test_labels)
    print(f"[RBF SVC classifier, BPS data, single split]\n"
          f"Accuracy on training set: {train_accuracy}\n"
          f"Accuracy on test set: {test_accuracy}")

    # Export the exact data splits used, for the MATLAB postprocessing scripts.
    os.makedirs(DATA_DIR, exist_ok=True)
    scipy.io.savemat(os.path.join(DATA_DIR, 'dataset.mat'), dset.__dict__)
    scipy.io.savemat(os.path.join(DATA_DIR, 'train_samples.mat'), {'train_samples': train_samples})
    scipy.io.savemat(os.path.join(DATA_DIR, 'train_labels.mat'), {'train_labels': train_labels})
    scipy.io.savemat(os.path.join(DATA_DIR, 'test_samples.mat'), {'test_samples': test_samples})
    scipy.io.savemat(os.path.join(DATA_DIR, 'test_labels.mat'), {'test_labels': test_labels})

    # Export the trained model, in a format MATLAB can load directly.
    test_predictions = model.predict(test_samples)
    os.makedirs(MODEL_DIR, exist_ok=True)
    mat_path = os.path.join(MODEL_DIR, 'FOM.mat')
    joblib_path = os.path.join(MODEL_DIR, 'svm_model_Overlap.joblib')
    scipy.io.savemat(mat_path, {
        'dual_coef':       model.dual_coef_,
        'support_vectors': model.support_vectors_,
        'intercept':       model.intercept_,
        'gamma_val':       model._gamma,
        'classes':         model.classes_,
        'te_samples':      test_samples,
        'te_labels':       test_labels,
        'te_predictions':  test_predictions,
        'dataset_name':    'BPS',
        'train_size_used': train_samples.shape[0],
        'test_size_used':  test_samples.shape[0],
        'random_state':    RANDOM_SEED,
        'train_accuracy':  train_accuracy,
        'test_accuracy':   test_accuracy,
        'preprocessing':   'std_feature_transform -> train max-norm scaling',
    })
    joblib.dump(model, joblib_path)
    print(f"Saved {mat_path} and {joblib_path}")


if __name__ == "__main__":
    train_svm_on_bps()
