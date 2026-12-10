"""Corrective EQ curves and channel-preserving offline FIR filtering.

Curves use the shared 256-bin log-frequency grid. Offline convolution applies
one linear-phase FIR to every channel, followed by shared peak attenuation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve, firwin2

from src.audio import FIR_TAPS, MAX_GAIN_DB, MIN_GAIN_DB, N_BINS


def calculate_eq(
    input_spectrum: NDArray[np.float64], target_spectrum: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return target minus input as a (256,) corrective gain curve in dB.

    Both inputs are finite (256,) normalized, already-smoothed relative-dB
    spectra on the same grid. Positive values boost and negative values cut.
    Do not add a second smoothing pass or apply gain limits here.
    """
    if np.iscomplexobj(input_spectrum) or np.iscomplexobj(target_spectrum):
        raise ValueError("Spectra must contain real relative-dB values.")
    input_spectrum = np.asarray(input_spectrum, dtype=np.float64)
    target_spectrum = np.asarray(target_spectrum, dtype=np.float64)
    if input_spectrum.shape != (N_BINS,) or target_spectrum.shape != (N_BINS,):
        raise ValueError(f"Both spectra must have shape ({N_BINS},).")
    if not np.all(np.isfinite(input_spectrum)) or not np.all(np.isfinite(target_spectrum)):
        raise ValueError("Spectra contain NaN or infinite values.")
    return target_spectrum - input_spectrum


def limit_eq(
    eq_db: NDArray[np.float64],
    min_gain_db: float = MIN_GAIN_DB,
    max_gain_db: float = MAX_GAIN_DB,
) -> NDArray[np.float64]:
    """Clip a finite (256,) gain curve in dB to [-6, +6] dB by default.

    Return a (256,) curve in dB on the same grid. Require min_gain_db <=
    max_gain_db. Gain limiting does not guarantee unclipped output audio.
    """
    if np.iscomplexobj(eq_db):
        raise ValueError("EQ gains must contain real dB values.")
    eq_db = np.asarray(eq_db, dtype=np.float64)
    if eq_db.shape != (N_BINS,) or not np.all(np.isfinite(eq_db)):
        raise ValueError(f"EQ gains must be a finite ({N_BINS},) array in dB.")
    if (
        not np.isfinite(min_gain_db)
        or not np.isfinite(max_gain_db)
        or min_gain_db > max_gain_db
    ):
        raise ValueError("Gain limits must be finite, with min_gain_db <= max_gain_db.")
    return np.clip(eq_db, min_gain_db, max_gain_db)


def design_fir_filter(
    sr: int,
    log_freqs: NDArray[np.float64],
    eq_db: NDArray[np.float64],
    num_taps: int = FIR_TAPS,
) -> NDArray[np.float64]:
    """Return (num_taps,) linear-phase FIR coefficients; default length is 4097.

    sr is in Hz. log_freqs is the shared increasing (256,) grid in Hz, strictly
    between DC and Nyquist; eq_db is its already-limited (256,) gain in dB.
    Extend the curve to 0 dB at DC and Nyquist, convert with 10**(dB/20), and
    use scipy.signal.firwin2 with an odd tap count of at least three.
    Require gains within the shared MIN_GAIN_DB/MAX_GAIN_DB limits; reject
    unbounded curves rather than silently clipping here. Coefficients are unitless.
    The default group delay is 2048 samples. Expose coefficients so the
    notebook can inspect the actual response with scipy.signal.freqz.
    """
    if (
        not isinstance(sr, (int, np.integer))
        or isinstance(sr, (bool, np.bool_))
        or sr <= 0
    ):
        raise ValueError("Sample rate must be a positive integer in Hz.")
    if (
        not isinstance(num_taps, (int, np.integer))
        or isinstance(num_taps, (bool, np.bool_))
        or num_taps < 3
        or num_taps % 2 == 0
    ):
        raise ValueError("FIR tap count must be an odd integer of at least three.")
    if np.iscomplexobj(log_freqs) or np.iscomplexobj(eq_db):
        raise ValueError("Frequencies and EQ gains must be real-valued.")
    log_freqs = np.asarray(log_freqs, dtype=np.float64)
    eq_db = np.asarray(eq_db, dtype=np.float64)
    if log_freqs.shape != (N_BINS,) or eq_db.shape != (N_BINS,):
        raise ValueError(f"Frequencies and EQ gains must both have shape ({N_BINS},).")
    if not np.all(np.isfinite(log_freqs)) or not np.all(np.isfinite(eq_db)):
        raise ValueError("Frequencies and EQ gains must be finite.")
    if log_freqs[0] <= 0 or log_freqs[-1] >= sr / 2 or np.any(np.diff(log_freqs) <= 0):
        raise ValueError("Frequencies must increase strictly between DC and Nyquist.")
    if np.any(eq_db < MIN_GAIN_DB) or np.any(eq_db > MAX_GAIN_DB):
        raise ValueError(
            f"Limit EQ gains to [{MIN_GAIN_DB}, {MAX_GAIN_DB}] dB before FIR design."
        )

    filter_freqs = np.r_[0.0, log_freqs, sr / 2]
    filter_eq_db = np.r_[0.0, eq_db, 0.0]
    gains = 10.0 ** (filter_eq_db / 20.0)
    return firwin2(int(num_taps), filter_freqs, gains, fs=sr)


def attenuate_if_needed(
    audio: NDArray[np.float64], peak_limit: float = 0.99
) -> tuple[NDArray[np.float64], float]:
    """Return (safe audio, attenuation_db) using one gain for every channel.

    Audio is finite and nonempty, shaped (samples,) or (samples, channels),
    in full-scale amplitude units. Require 0 < peak_limit <= 1. Attenuate
    only when the global absolute peak exceeds peak_limit; never amplify.
    Preserve shape and stereo balance. attenuation_db is a nonnegative dB
    reduction (0 means unchanged); do not normalize channels independently.
    This function does not modify the input; quiet audio can be returned as-is.
    """
    if not np.isfinite(peak_limit) or not 0 < peak_limit <= 1:
        raise ValueError("Peak limit must be finite and in (0, 1].")
    audio = np.asarray(audio)
    if audio.ndim not in (1, 2) or audio.size == 0:
        raise ValueError("Audio must have shape (samples,) or (samples, channels).")
    if not np.issubdtype(audio.dtype, np.floating):
        raise ValueError("Audio must use floating-point full-scale amplitude units.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or infinite samples.")

    audio = audio.astype(np.float64, copy=False)
    peak = float(np.max(np.abs(audio)))
    if peak <= peak_limit:
        return audio, 0.0
    gain = peak_limit / peak
    attenuation_db = -20.0 * np.log10(gain)
    return audio * gain, float(attenuation_db)


def apply_eq(
    audio: NDArray[np.float64],
    sr: int,
    log_freqs: NDArray[np.float64],
    eq_db: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Return (filtered audio, attenuation_db), preserving sample/channel shape.

    Audio is (samples,) or (samples, channels), in full-scale amplitude units;
    sr is in Hz. log_freqs is (256,) in Hz and eq_db is an already-limited
    (256,) gain curve in dB. Design one FIR with design_fir_filter, then use
    scipy.signal.fftconvolve(mode='same') independently on each channel.
    Center the output to compensate nominal group delay and retain length,
    including clips shorter than the filter. Preserve the resampled input's
    channel count. Finish with attenuate_if_needed and report its nonnegative
    dB reduction. Do not replace FFT magnitudes or discard waveform phase.
    """
    audio = np.asarray(audio)
    if audio.ndim not in (1, 2) or audio.size == 0:
        raise ValueError("Audio must have shape (samples,) or (samples, channels).")
    if not np.issubdtype(audio.dtype, np.floating):
        raise ValueError("Audio must use floating-point full-scale amplitude units.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or infinite samples.")
    audio = audio.astype(np.float64, copy=False)
    fir = design_fir_filter(sr, log_freqs, eq_db)

    if audio.ndim == 1:
        output = fftconvolve(audio, fir, mode="same")
    else:
        output = np.column_stack([
            fftconvolve(audio[:, channel], fir, mode="same")
            for channel in range(audio.shape[1])
        ])
    return attenuate_if_needed(output)
