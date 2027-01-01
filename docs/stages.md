# All Stages

Each stage is a folder in [stages/](../stages), and each row below is a script in it.

| Stage | Question |
| --- | --- |
| 1 | Does fusing GPS and IMU beat either one alone? |
| 2 | Does physically derived process noise beat hand-tuned values? |
| 3 | What happens during a GPS outage? |
| 4 | Does the covariance stay mathematically valid? |
| 5 | Can the filter track sensor biases that drift? |
| 6.1, 6.2 | Can it reject GPS outliers without locking out good fixes? |
| 7.1 | Vehicle simulator: kinematic bicycle model with physical limits |
| 7.2 | IMU and GPS simulation |
| 7.3 | Asynchronous EKF with standard, adaptive and robust modes |
| 7.3.1 | Accuracy and consistency over 200 runs |
| 7.3.2 | One 5 s GPS outage in detail |
| 7.3.3 | Outages of 0, 2, 5 and 10 s over 200 runs |
| 7.3.4 | Slow drift, offsets, small outliers and noisier GPS over 100 runs |
| 7.4 | Final evaluation of all modes on unseen data, and the report |
| 8.1 | Real car data: are the axes, units, clocks and noise what we assume? |
| 8.2 | GPS positions computed from raw satellite data: how large are real errors? |
| 8.3 | The Stage 7 filter on real drives, unchanged: what breaks first? |
| 8.4 | Detect stops from the IMU and hold heading and speed while parked |
| 8.5 | Give each GPS fix its own error size, from its satellite quality |
| 8.6 | Replace the simulated IMU noise with the real sensor's datasheet values |
| 8.7 | Estimate the slope from the IMU and remove gravity from the accelerometer |
| 8.8 | Switch the five fixes on and off in all 32 combinations to separate the causes |
| 8.9 | Freeze all settings and write the rules for a test on new drives |
| 8.10 | Read the Hong Kong data and check it against its reference |
| 8.11 | The frozen test on Hong Kong, with verdicts by the rules |
| 8.12 | Why the best set failed on Hong Kong, after the fact |
| 8.13 | Speed and stops from Doppler, measured in Japan; not used by the filter |
| 9.1 | Run the filter on live data: late GPS, gaps, and no given start |

Stage 7.3 reads the datasets written by 7.2. The other 7.3.x scripts simulate
their own data. 7.3.3 takes 2 to 7 minutes and 7.3.4 and 7.4 up to 5 minutes; the rest
take under two minutes, except 8.8 with about 8.
`summary_figure.py` in the Stage 8 folder draws the figure of the README.
