# raw data (not in this repository)

Download the **4096-second, 4096-Hz Hanford H1 strain HDF5** for GW150914 from https://gwosc.org/events/GW150914/ .

Save it here as `H-H1_LOSC_4_V2-1126257414-4096.hdf5`.

This original large file is intentionally excluded from Git history. The analysis script loads it locally, excludes the event interval, and injects synthetic chirp-like signals into other real-noise segments.
