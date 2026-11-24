# Four detection approaches

Benchmarked a compact matched-filter bank, logistic regression, random forest, and a small spectrogram CNN. Noise windows were split into independent training, calibration and held-out test groups.

The benchmark uses 900 training, 320 calibration and 460 held-out windows, with input processing shared across approaches.
