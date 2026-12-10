# MetalEQ

**PAT 463/563 — Music and AI**

PCA-based reference tone matching for distorted metal rhythm guitar recordings.

## 1. Project Overview

MetalEQ uses Principal Component Analysis (PCA) to learn the spectral characteristics of reference metal rhythm guitar recordings. Given a new guitar WAV file, the system projects its spectral representation onto the learned reference subspace, reconstructs a target spectrum, and computes a corrective EQ curve that is applied to the original audio.

The objective is to investigate whether a lightweight unsupervised learning method can bring an unseen guitar recording closer to the spectral characteristics of a reference dataset while preserving its musical content.

**Research question:** Can PCA learn a useful spectral representation of distorted metal rhythm guitar tones and guide automatic corrective equalization on unseen recordings?

### Scope

- Distorted, post-amp rhythm guitar WAV recordings, predominantly in the lower register.
- Offline audio processing, not real-time processing.
- PCA for unsupervised learning and DSP for applying EQ.
- No synthetic EQ augmentation, synthetic labels, supervised EQ restoration, or neural network in the initial implementation.
- The target is the learned reference subspace, not an individually selected reference WAV or necessarily the mean reference spectrum.
- Keep the implementation minimal and suitable for a course project.

## 2. Directory Structure

```text
MetalEQ/
├── data/
│   ├── reference/        # Reference guitar WAV files
│   ├── input/            # Guitar WAV files to process
│   └── output/           # Processed WAV files
├── src/
│   ├── audio.py          # Audio I/O and spectral feature extraction
│   ├── pca.py            # PCA fitting and target reconstruction
│   └── eq.py             # EQ calculation and audio filtering
├── main.py              # End-to-end execution
├── experiment.ipynb     # Visualization, experiments, and listening tests
├── requirements.txt
├── README.md
└── .gitignore
```

Do not introduce additional modules, configuration frameworks, or training infrastructure unless needed. Keep reusable implementation in Python modules; the notebook should import these modules rather than duplicate their logic.

## 3. Dependencies

```text
numpy
scipy
scikit-learn
matplotlib
jupyter
```

- NumPy: FFT, array operations, spectral averaging, interpolation.
- SciPy: WAV I/O, resampling, smoothing, and digital filtering.
- Scikit-learn: PCA fitting, transformation, and inverse transformation.
- Matplotlib: spectral and PCA visualizations.
- Jupyter: interactive experiments and WAV playback.

PyTorch is not required for PCA. Only introduce it if a later experiment explicitly requires differentiable EQ or gradient-based optimization. Do not add a neural network merely to use PyTorch.

Suggested local setup (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

## 4. Initial Hyperparameters

| Parameter | Current default |
|---|---|
| Sample rate | 44,100 Hz |
| Channels | Preserve original; average channel powers for analysis |
| FFT size / frame length | 8192 samples |
| Hop length | 4096 samples |
| Overlap | 50% |
| Window | Hann |
| Spectrum averaging | Arithmetic mean of linear power spectra |
| Frequency scale | Logarithmic |
| Minimum frequency | 50 Hz |
| Maximum frequency | 12,000 Hz |
| Feature dimension | 256 |
| Level normalization | Subtract mean dB across log-frequency bins |
| Gaussian spectral smoothing | sigma = 4 log-frequency bins |
| PCA components | 2 |
| PCA whitening | False |
| EQ gain limits | -6 to +6 dB |
| EQ filter | Linear-phase FIR, 4097 taps |
| Filtering | FFT convolution, centered output |
| Pitch compensation | None |
| EQ augmentation | None |

These are the working experiment settings. Use the same settings for reference and input audio.

## 5. Audio Feature Extraction — `src/audio.py`

Suggested functions:

```python
load_audio(path, target_sr=44100)
extract_spectrum(audio, sr)
normalize_spectrum(spectrum_db)
save_audio(path, audio, sr)
```

### Processing steps

1. Load WAV audio as floating-point samples. Resample to 44.1 kHz if needed. Preserve the original channel count. Use channel-wise power spectra for analysis rather than summing waveforms to mono, which can cause phase cancellation.
2. Divide audio into overlapping frames of 8192 samples with a hop of 4096 samples. Handle short clips explicitly (e.g., zero-pad a short nonempty clip). Reject empty or silent recordings with a clear error.
3. Apply a Hann window to each frame.
4. Compute the real FFT with `np.fft.rfft()` and frequencies with `np.fft.rfftfreq()`.
5. Compute the power spectrum of each frame and average the power spectra in the linear domain, including an arithmetic mean across channels.
6. Interpolate the mean power spectrum onto 256 logarithmically spaced frequencies between 50 Hz and 12 kHz.
7. Convert power to dB using `10 * log10(power)` with a numerical floor.
8. Apply Gaussian smoothing in log-frequency space with sigma = 4 bins and nearest-edge handling.
9. Subtract the mean dB across the 256 frequency bins to remove global level differences.

At 44.1 kHz, an 8192-point FFT has a frequency bin spacing of approximately 5.38 Hz and a frame duration of approximately 185.8 ms. This is a reasonable starting point because overall spectral shape matters more than temporal resolution for this project.

### Welch-style spectral averaging

For windowed frames with FFT coefficients `X_m[k]`, calculate:

```text
P[k] = (1 / M) * sum_m |X_m[k]|^2
```

This is a simplified Welch-style mean power spectrum. A formal one-sided PSD additionally requires appropriate window-energy, sample-rate, and one-sided scaling. Use consistent scaling for every recording. Prefer implementing the framing and FFT explicitly with NumPy to demonstrate concepts covered in class. `scipy.signal.welch` can serve as a comparison.

Average **linear power before converting to dB**, not the individual dB spectra.

### Log-frequency representation and relative dB

```python
log_freqs = np.geomspace(50, 12000, 256)
power_log = np.interp(log_freqs, fft_freqs, mean_power)
# Use a relative floor to avoid log(0) while retaining gain invariance.
floor = np.max(power_log) * 1e-12
spectrum_db = 10 * np.log10(np.maximum(power_log, floor))
from scipy.ndimage import gaussian_filter1d
spectrum_smooth = gaussian_filter1d(spectrum_db, sigma=4.0, mode="nearest")
spectrum_rel = spectrum_smooth - np.mean(spectrum_smooth)
```

For stereo, calculate left and right powers independently and average them: `P_avg = (P_L + P_R) / 2`. For mono, use its single power spectrum. This yields one 256-dimensional feature vector per recording. Gaussian smoothing reduces sensitivity to individual harmonic peaks and emphasizes the spectral envelope. With this grid, sigma = 4 corresponds to a Gaussian full width at half maximum of approximately 0.29 octave. Use identical preprocessing for reference, input, and output evaluation. Mean subtraction removes a constant dB offset caused by uniform gain changes while preserving the relative spectral shape. It is distinct from PCA's feature-wise centering across the reference dataset.

Log-frequency interpolation is a representation choice, not an increase in the underlying FFT resolution. Keep the frequency grid identical for all recordings.

## 6. PCA Model — `src/pca.py`

Suggested functions:

```python
train_pca(reference_spectra, n_components=2)
project_spectrum(model, spectrum)
reconstruct_spectrum(model, spectrum)
```

Construct a matrix `X_ref` with shape `(n_reference_recordings, 256)`, using one normalized spectral vector per reference recording. Approximately 20–30 recordings were discussed as an initial dataset goal; use the actual available dataset size.

The default fit is `sklearn.decomposition.PCA(n_components=2, whiten=False)`. It learns the mean reference spectrum and principal directions without scaling frequency features to unit variance.

Let `mu` be the mean reference spectrum and `W` the matrix of retained orthonormal principal directions, arranged as columns.

```text
z_input = W.T @ (s_input - mu)
s_target = mu + W @ z_input
```

Equivalently:

```python
z_input = model.transform(s_input.reshape(1, -1))
s_target = model.inverse_transform(z_input)[0]
```

The reconstructed spectrum is the projection of the input onto the learned reference subspace. This preserves the variation that can be represented by the retained principal components while discarding orthogonal variation.

The working default retains two components. Fewer components retain less input variation, which can increase the amount of correction. Compare K = 2, 5, and 10 using explained variance, held-out experiments, and listening results. Use at least three training recordings for K = 2. The effective number of nonzero centered components cannot exceed `min(n_reference_recordings - 1, 256)`. Fit PCA using training recordings only.

**Important:** PCA is a linear subspace model, not a bounded model of the distribution of good tones. A projection can extrapolate beyond observed reference tones and does not inherently guarantee perceptual improvement.

## 7. Corrective EQ — `src/eq.py`

Suggested functions:

```python
calculate_eq(input_spectrum, target_spectrum)
limit_eq(eq_db)
apply_eq(audio, sr, log_freqs, eq_db)
```

Calculate the difference in the relative dB domain:

```python
eq_db = target_spectrum - input_spectrum
```

A positive value represents a boost and a negative value represents a cut. Because both spectra are represented in dB, the difference describes the desired filter magnitude response in dB.

The input and target features are already smoothed during feature extraction. Do not apply a second Gaussian smoothing pass by default. Limit the corrective curve to +/-6 dB using `np.clip(eq_db, -6.0, 6.0)`. This bounds excessive correction and noise amplification in regions with little input energy; +6 dB is approximately twice the amplitude. EQ cannot create missing frequency content. The gain limit does not itself prevent waveform clipping.

When converting the EQ curve to a linear amplitude response:

```python
gain = 10 ** (eq_db / 20)
```

### FIR filter implementation

Use a 4097-tap linear-phase FIR filter designed with `scipy.signal.firwin2`, followed by `scipy.signal.fftconvolve`. This avoids fitting a separate parametric EQ and directly approximates the desired magnitude response. The processing is offline, so centered convolution can compensate for the nominal group delay of 2048 samples (approximately 46.4 ms at 44.1 kHz).

```python
from scipy.signal import firwin2, fftconvolve

# Extend the limited curve to unity gain at DC and Nyquist.
filter_freqs = np.r_[0.0, log_freqs, sr / 2]
filter_eq_db = np.r_[0.0, eq_db, 0.0]
fir = firwin2(4097, filter_freqs, 10 ** (filter_eq_db / 20), fs=sr)

# audio is either (samples,) or (samples, channels).
if audio.ndim == 1:
    output = fftconvolve(audio, fir, mode="same")
else:
    output = np.column_stack([
        fftconvolve(audio[:, c], fir, mode="same")
        for c in range(audio.shape[1])
    ])
```

Here `eq_db` is the already limited curve. The endpoint extension is a simple initial implementation: it interpolates toward 0 dB at DC and Nyquist rather than forcing unity immediately outside the analysis band. Preserve channel count and sample length; apply the same filter independently to each channel to retain stereo balance. Check the actual filter response with `scipy.signal.freqz` and inspect transient pre-ringing and boundary artifacts. Prevent output clipping by applying a single global attenuation across all channels if needed (for example, to a peak of 0.99); record any attenuation. Do not independently normalize channels. Do not replace FFT magnitudes or discard phase.

## 8. End-to-End Pipeline — `main.py`

```text
Reference WAV files
    -> Audio feature extraction
    -> Reference feature matrix
    -> Fit PCA

Input WAV file
    -> Audio feature extraction
    -> PCA projection and reconstruction
    -> Target spectrum - Input spectrum
    -> Limit corrective EQ (features already smoothed)
    -> Apply EQ to original audio
    -> Save corrected WAV
```

Keep `main.py` responsible for orchestration. Start with fitting PCA from the reference directory on each run; model serialization is optional and not necessary for the first version.

## 9. Experiments — `experiment.ipynb`

Open the notebook from the project root with training WAVs in `data/reference` and correction inputs in `data/input`. Run the five numbered code cells in order. Each step starts with a short explanation.

0. **Setup:** import the project modules and set the folder paths.
1. **Training:** compute the reference mean and fit one PCA model for the batch.
2. **Correction:** apply both methods to every input WAV and save the two corrected versions in `data/output`.
3. **Playback:** set `sample_name` to an input filename and compare the original and both corrections at matched RMS levels. The first input is selected by default.
4. **Graphs and results:** view the selected recording's spectra and compare spectral RMSE across all inputs. The plots and table show before and after errors to each method's target and errors to the shared reference mean.

After changing `sample_name`, rerun steps 3 and 4. After changing the reference set, rerun from step 1. Core logic is also callable from regular Python scripts.

## 10. Evaluation and Limitations

### Evaluation

- Use unseen guitar recordings to evaluate the model. If multiple clips originate from the same recording or session, keep related clips together when splitting the dataset.
- Compare the distance between the input spectrum and target spectrum with the distance between the processed spectrum and the same target spectrum (e.g., RMSE in relative dB).
- Inspect the actual EQ response and listen for tonal improvement or artifacts.
- Compare the original, mean-reference matching, and PCA matching on the same held-out recordings. Apply identical preprocessing and EQ constraints to both correction methods. Report listening results and spectral errors against both a common criterion and each method's own target. Use the common criterion for comparisons across methods.
- Evaluate musical quality separately from reconstruction error. A lower spectral error alone does not establish better tone quality.

### Limitations

- The project assumes distorted rhythm guitar recordings predominantly in the lower register. Pitch, tuning, harmonic content, and playing technique still influence the spectrum.
- No pitch compensation or harmonic separation is planned. Spectral averaging and EQ smoothing may reduce sensitivity to these differences, but cannot eliminate them.
- An observed guitar spectrum reflects the source performance as well as the recording chain. It is not a direct measurement of the EQ filter originally used on that guitar.
- PCA learns statistical spectral variation, not a perceptual definition of good tone. A small or biased reference dataset may limit generalization.
- The method focuses on isolated guitar tone, not full-mix context, amp simulation, or distortion modeling.
- Reference audio usage rights should be checked before redistributing the dataset.

## 11. Implementation Roadmap

- [x] Create the minimal directory structure, dependencies, and `.gitignore`.
- [x] Implement `src/audio.py` and validate WAV loading and feature extraction.
- [x] Create `experiment.ipynb` and overlay reference spectra before fitting PCA.
- [x] Implement `src/pca.py` and examine explained variance and reconstructed spectra.
- [x] Implement `src/eq.py` and validate filtering on a sample recording.
- [x] Integrate the complete pipeline in `main.py`.
- [ ] Evaluate held-out recordings and compare original and corrected audio.
- [x] Document experiment settings, findings, and limitations.

The code and comparison/listening interface are implemented. Verified session-held-out evaluation and human listening judgments remain unfinished; the file-excluded diagnostic in Section 13 does not complete that empirical evaluation.

### Guidance for Codex

Start with environment setup, `src/audio.py`, and the initial visualization sections of `experiment.ipynb`. Do not implement the entire system before verifying that spectral features behave as expected on real reference WAVs.

Keep functions small and readable. Use NumPy FFT and Scikit-learn PCA rather than introducing unnecessary ML infrastructure. Verify dimensions, consistent sample rates, numerical stability, and gain normalization. Check stereo channel preservation, filter response, output length, and clipping prevention. Test gain invariance by comparing features from a recording and a uniformly scaled copy; this is a diagnostic test, not training augmentation.

Do not invent dataset files, claim experiments have been run when they have not, or silently modify the project objective. Report missing recordings and unresolved design choices. Keep raw audio and generated output out of Git by default unless explicitly intended for distribution; track the notebook and source code.

## 12. Default Configuration and Remaining Experiments

The working defaults live in `src/audio.py`.

```python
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
```

Preserve original channels, average channel powers for analysis, and use one shared EQ response for all channels. Use Jupyter for visualization and listening, with reusable logic in Python modules. No EQ augmentation, pitch compensation, or neural network is planned.

The project now uses K = 2 as a working setting. A comparison on the four current inputs found that K = 2 requested larger average EQ changes than K = 5 or K = 10. Establish an independent evaluation split and collect matched-level listening results to compare the settings across recording sessions.

## 13. Running the Implementation and Initial Results

Run from the project root after installing `requirements.txt`:

```bash
python3 main.py
```

This processes all WAV files in `data/input` and saves exactly two full-length outputs per input in `data/output`:

```text
sample_reference.wav   # Match the mean reference spectrum
sample_pca.wav         # Match the PCA-reconstructed target
```

Use `python3 main.py --input data/input/sample.wav` to process just one input with the same two-output policy. `--reference-dir` defaults to `data/reference`; select a training-only directory when needed. Legacy `--input ... --output ...` usage remains available to save just one PCA WAV at an explicit path.

Reference matching uses the arithmetic mean of the normalized training spectra. PCA matching fits a fresh two-component model. Both use the same feature preprocessing, gain limits, FIR design, and shared clipping-prevention attenuation. Original channel count and resampled input length are preserved. The CLI reports attenuation in dB and rejects input/reference overwrites. Use recording provenance to establish session independence.

The CLI and notebook write only corrected WAVs to `data/output`. Cell 3 builds RMS-matched players in memory from the original and two corrected WAVs. Saving executed notebook outputs can embed the selected audio in the notebook. Clear cell outputs before sharing a notebook that uses private recordings. Cell 4 displays the graphs inline.

### Measured file-excluded diagnostic

There are 30 reference WAVs and one excluded FLAC. No separate input WAV or recording/session grouping was supplied. The initial comparison used `33_ElecGtr.wav` as a diagnostic input, excluded it before fitting, and trained on the remaining 29 WAVs. Earlier descriptive PCA plots using all 30 files are separate from this experiment. Session independence is unknown; these measurements are not verified group-held-out performance results.

This earlier diagnostic used K = 5. RMSE values below use the 256-bin relative-dB representation, re-extracted from saved waveforms.

| Method | Output RMSE to common training mean (dB) | Input RMSE to own target (dB) | Output RMSE to same target (dB) |
|---|---:|---:|---:|
| No EQ | 4.078961 | N/A | N/A |
| Mean-reference matching | 1.261117 | 4.078961 | 1.261117 |
| PCA matching, K=5 | 3.557589 | 1.967699 | 0.693684 |

The common training-mean criterion permits a shared spectral comparison but favors mean matching by construction; it is not perceptual ground truth. Each method's own-target columns measure correction accuracy, and their values must not be used to rank different targets. All methods required 0 dB headroom attenuation in this historical diagnostic. The original experiment used 15-second listening previews; these are no longer exported under the simplified output policy. No human listening judgments have been recorded.

Earlier validation covered PCM conversion, resampling, gain invariance, phase-safe channel power averaging, PCA projection identities, gain limits, FIR response, direct-versus-FFT convolution, centered output lengths including very short clips, stereo balance, shared attenuation, WAV roundtrips, CLI execution, and clear invalid-data errors. Synthetic signals were temporary validation fixtures. On NumPy 2.0.2 with Apple Accelerate, finite matrix operations sometimes emitted warnings while agreeing with independent numerical checks.

Finite FIR approximation and boundary effects remain relevant. In an earlier training-recording filter diagnostic, the maximum requested-versus-measured anchor error was approximately 1.086 dB at 50 Hz. The measured DC response was approximately +0.504 dB for a 0 dB design anchor. Centered convolution compensates nominal delay while retaining pre-ringing and file-boundary truncation. Recording/session provenance, independent-recording evaluation, and perceived tone remain open work.
