# Buried Signals

*how quiet can a signal get before a detector gives up on it?*

**Research and experiments:** November 2026 · **First public GitHub release:** December 2026

I used **real LIGO Hanford (H1) noise** and injected **synthetic chirp-like signals** at different strengths. Then I compared a small matched-filter bank, logistic regression, random forest and a compact spectrogram CNN.

The question wasn't just which model performs best. I wanted to see **how each method fails**, especially when the waveform no longer looks like what it expects.

![Measured recovery fraction versus SNR](figures/detection_efficiency.svg)

## Results at a glance

At nominal injected **SNR 8**:

| Detector | Recovery | False-positive fraction on held-out noise |
|---|---:|---:|
| Matched filter | **83.9%** | 9.6% |
| CNN | **72.6%** | 8.5% |
| Random forest | **51.7%** | 5.4% |
| Logistic regression | **30.4%** | 7.8% |

When I switched to **longer, unfamiliar chirps** at SNR 8, the matched filter dropped from **83.9% to 59.8%** and the CNN from **72.6% to 43.0%**.

*note to self: the physics-based method had assumptions too. it wasn't just the machine learning models.*

Those false-alarm values are **fractions of noise-only two-second windows**, not astronomical false-alarm rates. The models' false-alarm rates differ, so these recovery numbers are **not a matched-FAR comparison**.

![Unfamiliar-waveform recovery](figures/unfamiliar_waveforms.svg)

## The notebook

Open [the guided notebook](buried_signals_experiment.ipynb) or inspect [the full experiment script](scripts/buried_signals.py). Running the script generates the original higher-resolution diagnostic PNGs.

## Experiment

1. Load public H1 strain sampled at 4096 Hz. Exclude bad-quality intervals and the known GW150914 event vicinity.
2. Downsample, bandpass, and whiten using estimates derived from the training noise.
3. Split independent 8-second noise blocks into training, calibration, and held-out test sets.
4. Inject tapered synthetic frequency-sweeping chirps at nominal SNR **4, 6, 8, 10, 12 and 16**.
5. Fit four detectors and calibrate thresholds on a separate noise set.
6. Measure recovery, window-level false alarms, and sensitivity to unseen chirp shapes.

The run used **900 training, 320 calibration and 460 held-out test noise windows**. The waveforms are **phenomenological simulations**, not full general-relativity merger templates.

## Reproduce

```bash
python -m venv .venv
# activate the virtual environment
pip install -r requirements.txt
python scripts/buried_signals.py
```

Download the 4096-second, 4096-Hz **H1 HDF5 file** from [GWOSC's GW150914 release](https://gwosc.org/events/GW150914/), and save it as `data/raw/H-H1_LOSC_4_V2-1126257414-4096.hdf5`. You can also point `LIGO_H1` to another path.

Source: [Gravitational Wave Open Science Center](https://gwosc.org/). Noise comes from the detector; injections are synthetic. **This is a method benchmark, not a new merger detection.**

**Stack:** Python · SciPy · NumPy · scikit-learn · PyTorch · h5py · Matplotlib
