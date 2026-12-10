"""Fit the reference subspace and reconstruct targets in relative dB.

Use sklearn's PCA object to hold learned parameters; no wrapper class or
model serialization is needed. All features use the shared log-frequency grid
and are already normalized per recording; do not standardize frequency bins.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.utils.validation import check_is_fitted

from src.audio import N_BINS, PCA_COMPONENTS, PCA_WHITEN


def train_pca(
    reference_spectra: NDArray[np.float64], n_components: int = PCA_COMPONENTS
) -> PCA:
    """Fit PCA on training-only features shaped (recordings, 256) in relative dB.

    Use PCA_COMPONENTS and PCA_WHITEN (False) by default. Require
    1 <= n_components <= min(recordings - 1, N_BINS), so the default needs
    at least three training recordings. Report an error for insufficient data.
    Require finite features produced with identical preprocessing. Let PCA
    center frequency features across recordings, without variance scaling.
    The returned model retains the reference mean, components, and variance.
    Reject a dataset with no between-recording variation, since its explained
    variance ratios would be undefined. The caller owns the dataset split.
    """
    if np.iscomplexobj(reference_spectra):
        raise ValueError("Reference spectra must contain real relative-dB values.")
    reference_spectra = np.asarray(reference_spectra, dtype=np.float64)
    if reference_spectra.ndim != 2 or reference_spectra.shape[1] != N_BINS:
        raise ValueError(f"Reference spectra must have shape (recordings, {N_BINS}).")
    if not np.all(np.isfinite(reference_spectra)):
        raise ValueError("Reference spectra contain NaN or infinite values.")
    if (
        not isinstance(n_components, (int, np.integer))
        or isinstance(n_components, (bool, np.bool_))
        or not 1 <= n_components <= N_BINS
    ):
        raise ValueError(f"n_components must be an integer between 1 and {N_BINS}.")

    recording_count = reference_spectra.shape[0]
    if recording_count < n_components + 1:
        raise ValueError(
            f"n_components={n_components} requires at least {n_components + 1} "
            f"training recordings; got {recording_count}."
        )
    if np.all(reference_spectra == reference_spectra[0]):
        raise ValueError("Reference recordings have no between-recording variation.")

    model = PCA(n_components=int(n_components), whiten=PCA_WHITEN)
    model.fit(reference_spectra)
    if not np.all(np.isfinite(model.explained_variance_ratio_)):
        raise ValueError("PCA produced undefined explained variance ratios.")
    return model


def project_spectrum(
    model: PCA, spectrum: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map one (256,) relative-dB feature to (K,) PCA coordinates in dB units.

    Require a fitted, unwhitened model with K components trained on the same
    grid and preprocessing. Transform a single-row view, then return a vector.
    This operation must not fit or update the model with evaluation audio.
    """
    check_is_fitted(model, attributes=["components_", "mean_", "n_features_in_"])
    if model.whiten:
        raise ValueError("MetalEQ requires an unwhitened PCA model.")
    if model.n_features_in_ != N_BINS:
        raise ValueError(f"PCA model must be trained on {N_BINS}-bin spectra.")
    if np.iscomplexobj(spectrum):
        raise ValueError("Spectrum must contain real relative-dB values.")
    spectrum = np.asarray(spectrum, dtype=np.float64)
    if spectrum.shape != (N_BINS,) or not np.all(np.isfinite(spectrum)):
        raise ValueError(f"Spectrum must be a finite ({N_BINS},) relative-dB array.")

    coordinates = model.transform(spectrum.reshape(1, -1))[0]
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("PCA projection produced nonfinite coordinates.")
    return coordinates


def reconstruct_spectrum(
    model: PCA, spectrum: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Project a (256,) input feature and return its (256,) target in relative dB.

    Use project_spectrum followed by the fitted model's inverse transform.
    The target is the input's projection onto the learned reference subspace,
    not a selected reference or necessarily the mean. Do not bound PCA
    coordinates; a linear subspace can extrapolate beyond observed tones.
    """
    coordinates = project_spectrum(model, spectrum)
    target = model.inverse_transform(coordinates.reshape(1, -1))[0]
    if not np.all(np.isfinite(target)):
        raise ValueError("PCA reconstruction produced a nonfinite target.")
    return target
