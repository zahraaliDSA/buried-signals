# Data provenance

Detector noise comes from the public [GWOSC GW150914 Hanford H1 release](https://gwosc.org/events/GW150914/).

- Input: 4,096 s of strain sampled at 4,096 Hz; downsampled to 1,024 Hz for analysis.
- The known GW150914 interval (and surrounding time) is excluded from the noise pool.
- Injected chirps are **synthetic phenomenological waveforms**, not physical binary-black-hole templates.
- Thresholds were calibrated separately, so the reported detection fractions are **not compared at identical held-out false-alarm fractions**.
- False alarms are reported per held-out **2-second noise window**, not as search-pipeline astrophysical FAR.
- The nominal SNR uses a specific whitened injection-amplitude definition.
- This is a detector-method benchmark, not an astrophysical discovery.
- The large HDF5 input is intentionally not committed.

*field note: i expected the models to struggle when the waveforms changed. the matched filter was not immune either.*
