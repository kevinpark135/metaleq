"""Orchestrate WAV-to-WAV reference-subspace matching with README defaults.

Reuse src modules and fit a fresh PCA model for each PCA output. The caller must keep
related recording/session groups out of training when evaluating an input.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Union

import numpy as np
from numpy.typing import NDArray

from src.audio import (
    extract_spectrum,
    get_log_frequencies,
    load_audio,
    normalize_spectrum,
    save_audio,
)
from src.eq import apply_eq, calculate_eq, limit_eq
from src.pca import reconstruct_spectrum, train_pca


def build_reference_matrix(reference_dir: Union[str, Path]) -> NDArray[np.float64]:
    """Return training features shaped (reference_recordings, 256) in relative dB.

    Read immediate WAV files in deterministic filename order, accepting .wav
    case-insensitively. Exclude other formats; report missing/invalid training
    data clearly. Use src.audio loading, extraction, and normalization with
    shared defaults. The caller must supply training-only recordings and
    keep related clips from one recording/session in the same dataset split.
    """
    reference_dir = Path(reference_dir)
    if not reference_dir.is_dir():
        raise ValueError(f"Reference directory does not exist: {reference_dir}")
    reference_paths = sorted(
        path for path in reference_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not reference_paths:
        raise ValueError(f"No reference WAV files found in {reference_dir}.")

    spectra = []
    for path in reference_paths:
        try:
            audio, sr = load_audio(path)
            spectrum = normalize_spectrum(extract_spectrum(audio, sr))
        except (OSError, ValueError) as error:
            raise ValueError(f"Invalid reference WAV '{path}': {error}") from error
        spectra.append(spectrum)
    return np.stack(spectra)


def validate_pipeline_paths(
    reference_dir: Union[str, Path],
    input_path: Union[str, Path],
    output_path: Union[str, Path],
) -> tuple[Path, Path, Path]:
    """Resolve WAV paths and guard against training overlap or source overwrite."""
    reference_dir = Path(reference_dir).resolve()
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    if not reference_dir.is_dir():
        raise ValueError(f"Reference directory does not exist: {reference_dir}")
    reference_paths = {
        path.resolve() for path in reference_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".wav"
    }
    if input_path in reference_paths or (
        input_path.exists() and any(input_path.samefile(path) for path in reference_paths)
    ):
        raise ValueError("Input is a training reference; exclude its recording/session group first.")
    output_aliases_source = output_path.exists() and (
        (input_path.exists() and output_path.samefile(input_path))
        or any(output_path.samefile(path) for path in reference_paths)
    )
    if output_path == input_path or output_path in reference_paths or output_aliases_source:
        raise ValueError("Output must not overwrite the input or a reference WAV.")
    if output_path.is_relative_to(reference_dir):
        raise ValueError("Save output outside the reference directory to keep training data separate.")
    if output_path.suffix.lower() != ".wav":
        raise ValueError("Output path must end in .wav.")
    return reference_dir, input_path, output_path


def run_pipeline(
    reference_dir: Union[str, Path],
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    method: str = "pca",
) -> float:
    """Correct one input WAV with reference mean or PCA and return attenuation in dB.

    Build (N, 256) training features. Use their mean for method='reference',
    or fit fresh PCA for method='pca' (default). The output keeps the original
    channel count and the length of the input resampled to 44,100 Hz. Use
    training-only references when evaluating an input recording.
    """
    if method not in ("reference", "pca"):
        raise ValueError("Method must be 'reference' or 'pca'.")
    reference_dir, input_path, output_path = validate_pipeline_paths(
        reference_dir, input_path, output_path
    )

    audio, sr = load_audio(input_path)
    reference_spectra = build_reference_matrix(reference_dir)
    input_spectrum = normalize_spectrum(extract_spectrum(audio, sr))
    if method == "reference":
        target_spectrum = np.mean(reference_spectra, axis=0)
    else:
        model = train_pca(reference_spectra)
        target_spectrum = reconstruct_spectrum(model, input_spectrum)
    eq_db = limit_eq(calculate_eq(input_spectrum, target_spectrum))
    output, attenuation_db = apply_eq(audio, sr, get_log_frequencies(), eq_db)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(output_path, output, sr)
    return attenuation_db


def main() -> None:
    """Save only <input>_reference.wav and <input>_pca.wav by default.

    Process all WAVs in data/input, or only --input when supplied. Outputs go
    to data/output. Legacy --input/--output usage saves one PCA WAV to the
    requested path. --reference-dir defaults to data/reference. Do not export
    no-EQ copies, listening previews, plots, or reports from this command.
    """
    parser = argparse.ArgumentParser(description="PCA-based reference guitar tone matching.")
    parser.add_argument(
        "--reference-dir", type=Path, default=Path("data/reference"),
        help="Directory containing training reference WAV files (default: data/reference).",
    )
    parser.add_argument("--input", type=Path, help="One input WAV; otherwise process all WAVs in data/input.")
    parser.add_argument("--output", type=Path, help="Save only one PCA WAV here; requires --input.")
    arguments = parser.parse_args()
    if arguments.output is not None and arguments.input is None:
        parser.error("--output requires --input.")
    try:
        if arguments.output is not None:
            attenuation_db = run_pipeline(
                arguments.reference_dir, arguments.input, arguments.output
            )
            print(f"Saved corrected WAV: {arguments.output}")
            print(f"Global attenuation: {attenuation_db:.6f} dB")
            return
        input_dir = Path("data/input")
        if arguments.input is not None:
            input_paths = [arguments.input]
        else:
            input_paths = sorted(
                path for path in input_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".wav"
            )
        if not input_paths:
            raise ValueError("No input WAV files found in data/input.")
        for input_path in input_paths:
            for method in ("reference", "pca"):
                output_path = Path("data/output") / f"{input_path.stem}_{method}.wav"
                attenuation_db = run_pipeline(
                    arguments.reference_dir, input_path, output_path, method=method
                )
                print(f"Saved {output_path}; attenuation={attenuation_db:.6f} dB")
    except (OSError, ValueError) as error:
        parser.exit(1, f"MetalEQ: {error}\n")


if __name__ == "__main__":
    main()
