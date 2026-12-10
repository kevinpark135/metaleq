"""WAV I/O and one spectral feature vector per recording.

This module owns all shared README defaults. Samples use floating-point
full-scale amplitude units; spectra use relative power dB, not calibrated SPL
or a formally scaled power spectral density.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Union

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly


SAMPLE_RATE = 44100
FFT_SIZE = 8192
HOP_LENGTH = 4096
WINDOW = "hann"
F_MIN = 50
F_MAX = 12000
N_BINS = 256
SMOOTHING_SIGMA = 4.0
PCA_COMPONENTS = 2
PCA_WHITEN = False
MIN_GAIN_DB = -6.0
MAX_GAIN_DB = 6.0
FIR_TAPS = 4097


def load_audio(
    path: Union[str, Path], target_sr: int = SAMPLE_RATE
) -> tuple[NDArray[np.float64], int]:
    """Load a WAV and resample each channel to ``target_sr`` Hz if needed.

    Return (audio, sr), with float64 audio shaped (samples,) for mono or
    (samples, channels) otherwise, and sr in Hz. Convert integer PCM to
    full-scale amplitude units; retain floating-point WAV amplitude values.
    Preserve channel count, reject empty, silent, or nonfinite audio, and
    do not mix channels or normalize their peaks independently.
    """
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError("Only WAV files are supported.")
    if (
        not isinstance(target_sr, (int, np.integer))
        or isinstance(target_sr, (bool, np.bool_))
        or target_sr <= 0
    ):
        raise ValueError("Target sample rate must be a positive integer in Hz.")

    original_sr, samples = wavfile.read(path)
    if samples.ndim not in (1, 2) or samples.size == 0:
        raise ValueError(f"WAV must contain nonempty mono or multichannel audio: {path}")

    # SciPy returns 24-bit PCM left-justified in int32, so this also handles it.
    if samples.dtype == np.uint8:
        audio = (samples.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(samples.dtype, np.signedinteger):
        scale = float(-int(np.iinfo(samples.dtype).min))
        audio = samples.astype(np.float64) / scale
    elif np.issubdtype(samples.dtype, np.floating):
        audio = samples.astype(np.float64)
    else:
        raise ValueError(f"Unsupported WAV sample format: {samples.dtype}")

    if not np.all(np.isfinite(audio)):
        raise ValueError(f"WAV contains NaN or infinite samples: {path}")
    if not np.any(audio):
        raise ValueError(f"WAV is silent: {path}")
    if original_sr <= 0:
        raise ValueError(f"WAV sample rate must be positive: {path}")

    if original_sr != target_sr:
        divisor = gcd(int(original_sr), int(target_sr))
        audio = resample_poly(
            audio, target_sr // divisor, original_sr // divisor, axis=0
        )
        if not np.all(np.isfinite(audio)) or not np.any(audio):
            raise ValueError(f"Resampling produced invalid or silent audio: {path}")

    return audio, int(target_sr)


def get_log_frequencies() -> NDArray[np.float64]:
    """Return the shared (256,) log-frequency grid in Hz, from 50 to 12000.

    Include both endpoints. Use this identical grid for features, EQ, and
    evaluation; interpolation does not increase the underlying FFT resolution.
    """
    return np.geomspace(F_MIN, F_MAX, N_BINS)


def compute_frame_power_spectra(
    audio: NDArray[np.float64], sr: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (FFT frequencies, channel-averaged frame powers) for inspection.

    Input audio has shape (samples,) or (samples, channels), with full-scale
    amplitude units; sr must equal SAMPLE_RATE in Hz. Return frequencies
    shaped (4097,) in Hz and nonnegative linear powers shaped (frames, 4097),
    in squared windowed FFT amplitude units, without formal PSD scaling.

    Use 8192-sample Hann frames, a 4096-sample hop, np.fft.rfft, and
    np.fft.rfftfreq. Average channel powers, never channel waveforms.
    Center a short nonempty recording in one zero-padded frame; otherwise use
    complete frames and omit any incomplete trailing frame. Reject empty,
    silent, nonfinite, or invalid-shaped audio and analysis with no usable
    power. Use floating-point samples, not undecoded integer PCM values.
    """
    if sr != SAMPLE_RATE:
        raise ValueError(f"Spectral analysis requires {SAMPLE_RATE} Hz; use load_audio.")
    audio = np.asarray(audio)
    if audio.ndim not in (1, 2) or audio.size == 0:
        raise ValueError("Audio must have shape (samples,) or (samples, channels).")
    if not np.issubdtype(audio.dtype, np.floating):
        raise ValueError("Audio must use floating-point samples; decode WAV PCM first.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or infinite samples.")
    if not np.any(audio):
        raise ValueError("Cannot extract a spectrum from silent audio.")

    audio = audio.astype(np.float64, copy=False)
    if audio.ndim == 1:
        audio = audio[:, np.newaxis]
    if len(audio) < FFT_SIZE:
        padding = FFT_SIZE - len(audio)
        audio = np.pad(audio, ((padding // 2, padding - padding // 2), (0, 0)))

    frame_count = 1 + (len(audio) - FFT_SIZE) // HOP_LENGTH
    frame_powers = np.empty((frame_count, FFT_SIZE // 2 + 1), dtype=np.float64)
    window = np.hanning(FFT_SIZE)
    for frame_index in range(frame_count):
        start = frame_index * HOP_LENGTH
        frame = audio[start : start + FFT_SIZE]
        coefficients = np.fft.rfft(frame * window[:, np.newaxis], axis=0)
        # Average powers across channels; never average channel waveforms.
        frame_powers[frame_index] = np.mean(np.abs(coefficients) ** 2, axis=1)

    if not np.all(np.isfinite(frame_powers)) or not np.any(frame_powers > 0):
        raise ValueError("Windowed analysis produced no usable finite power.")
    frequencies = np.fft.rfftfreq(FFT_SIZE, d=1.0 / sr)
    return frequencies, frame_powers


def extract_spectrum(
    audio: NDArray[np.float64], sr: int, *, smooth: bool = True
) -> NDArray[np.float64]:
    """Return an unnormalized (256,) log-frequency power spectrum in dB.

    Input audio is (samples,) or (samples, channels), in full-scale amplitude
    units, at SAMPLE_RATE Hz. Use compute_frame_power_spectra, average linear
    powers across frames, and interpolate onto get_log_frequencies(). Apply
    10*log10 with a floor of max(interpolated_power)*1e-12; reject a zero
    in-band maximum instead of taking log(0).

    By default, smooth dB with Gaussian sigma=4 bins and mode='nearest'.
    ``smooth=False`` is an explicit notebook diagnostic only. This function
    does not subtract mean dB; call normalize_spectrum for PCA features.
    Use identical preprocessing for references, inputs, and processed audio.
    """
    fft_frequencies, frame_powers = compute_frame_power_spectra(audio, sr)
    mean_power = np.mean(frame_powers, axis=0)
    power_log = np.interp(get_log_frequencies(), fft_frequencies, mean_power)
    floor = float(np.max(power_log)) * 1e-12
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("Audio has no usable power in the analysis band.")

    spectrum_db = 10.0 * np.log10(np.maximum(power_log, floor))
    if smooth:
        spectrum_db = gaussian_filter1d(
            spectrum_db, sigma=SMOOTHING_SIGMA, mode="nearest"
        )
    return spectrum_db


def normalize_spectrum(spectrum_db: NDArray[np.float64]) -> NDArray[np.float64]:
    """Subtract mean dB from a finite (256,) spectrum; return (256,) relative dB.

    Each bin belongs to the shared log-frequency grid. This removes uniform
    level offsets within a recording, independently of PCA dataset centering.
    Do not scale frequency bins to unit variance.
    """
    if np.iscomplexobj(spectrum_db):
        raise ValueError("Spectrum must contain real dB values, not complex coefficients.")
    spectrum_db = np.asarray(spectrum_db, dtype=np.float64)
    if spectrum_db.shape != (N_BINS,) or not np.all(np.isfinite(spectrum_db)):
        raise ValueError(f"Spectrum must be a finite ({N_BINS},) array in dB.")
    return spectrum_db - np.mean(spectrum_db)


def save_audio(path: Union[str, Path], audio: NDArray[np.float64], sr: int) -> None:
    """Write a floating-point WAV at sr Hz, preserving samples and channels.

    Input audio has shape (samples,) or (samples, channels), in full-scale
    amplitude units. Require finite, nonempty audio with peaks at most 1.0;
    apply any shared clipping-prevention attenuation before calling this
    function. Do not resample or normalize channels while saving.
    """
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError("Only WAV files are supported.")
    if (
        not isinstance(sr, (int, np.integer))
        or isinstance(sr, (bool, np.bool_))
        or sr <= 0
    ):
        raise ValueError("Sample rate must be a positive integer in Hz.")
    audio = np.asarray(audio)
    if audio.ndim not in (1, 2) or audio.size == 0:
        raise ValueError("Audio must have shape (samples,) or (samples, channels).")
    if not np.issubdtype(audio.dtype, np.floating):
        raise ValueError("Audio must use floating-point full-scale amplitude units.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Cannot save NaN or infinite samples.")
    if np.max(np.abs(audio)) > 1.0:
        raise ValueError("Audio peak exceeds 1.0; apply shared attenuation before saving.")

    wavfile.write(path, int(sr), audio.astype(np.float64, copy=False))
