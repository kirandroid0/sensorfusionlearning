# GPS + IMU Sensor Fusion

A 2D vehicle localisation project built in stages, from a basic extended Kalman
filter (EKF) to one that survives GPS outliers and outages. A 100 Hz IMU drives
the prediction and 1 Hz GPS corrects it. Everything is simulated.

## Setup

```bash
python -m pip install -r requirements.txt
```

Scripts can be run from any folder:

```bash
python stages/stage01_baseline/stage01_baseline.py
python -m unittest discover tests      # from the repository root
```

## Layout

```text
common/                 shared code
  ekf_math.py             GPS update, covariance discretisation, helpers
  ekf_core.py             simulation and EKF for stages 1-3
  ekf_van_loan.py         simulation, EKF and GPS gating for stages 4-6
  plotting.py, paths.py   figure helpers and repository paths
stages/                 one folder per stage, each script runnable
data/generated/stage07/ example datasets written by stage 7.2
results/                CSVs and figures, by stage
tests/                  quick checks of the math and the filter
```

## Stages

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

Stage 7.3 reads the datasets written by 7.2. The other 7.3.x scripts simulate
their own data. 7.3.3 takes 2 to 7 minutes and 7.3.4 about 4 minutes; the rest
take under a minute.

## Stage 7 results

Mean position RMSE. The three injected GPS outliers are 32 to 39 m.

| Case | Standard | Adaptive | Robust |
| --- | --- | --- | --- |
| No outage (7.3.1) | 5.60 m | 2.24 m | 2.26 m |
| 5 s outage, no outliers (7.3.3) | | 2.35 m | 2.45 m |
| 10 s outage, no outliers (7.3.3) | | 3.09 m | 3.35 m |
| 10 s outage, then an outlier (7.3.3) | | 22.04 m | 3.70 m |
| Diverged runs in that last case | | 40 of 200 | 0 of 200 |

**Why robust mode exists.** During a long outage the filter becomes so uncertain
that an outlier can pass the statistical gate. The adaptive filter then trusts a
wrong position and rejects almost every good fix that follows. Robust mode waits
for two fixes to agree when uncertainty is large, and restarts from GPS after
five rejections in a row.

**What it costs.** The first fix after a long outage is usually held for one
second, which is why robust mode is slightly worse in the outlier-free cases.

### Subtle GPS faults (7.3.4)

Mean position RMSE over the whole run, 100 runs per case:

| Fault | Standard | Adaptive | Robust |
| --- | --- | --- | --- |
| None | 2.15 m | 2.15 m | 2.16 m |
| Three 10 m outliers | 2.61 m | 2.48 m | 2.49 m |
| Three 20 m outliers | 3.66 m | 2.22 m | 2.25 m |
| Drift 0.5 m/s for 20 s | 4.07 m | 4.30 m | 4.24 m |
| Drift 1 m/s for 20 s | 7.26 m | 12.69 m | 8.79 m |
| Drift 2 m/s for 20 s | 14.10 m | 33.69 m | 18.29 m |
| 15 m offset for 10 s | 7.28 m | 15.50 m | 7.94 m |
| 4x noise for 20 s | 4.25 m | 9.32 m | 5.98 m |

- **No mode detects slow drift.** The filter follows the GPS away from the true
  position, and at 1 m/s only 2% of the drifting fixes are rejected.
- **Gating makes sustained faults worse.** When GPS suddenly becomes correct
  again, the good fixes look like outliers. The adaptive filter can stay locked
  out; robust mode restarts after 5 rejections. The standard filter has no gate
  and recovers fastest. If the drift fades out instead, all modes do equally well.
- **Gating pays off for isolated outliers** of about 10 m or more. It misses most
  10 m ones (17% rejected) and nearly all 5 m ones, which do little harm.

## Limitations

- Planar motion only: no roll, pitch, or gravity leaking into the IMU axes.
- No sensor misalignment, wheel slip, IMU saturation or timing delays.
- GPS faults are simple shapes (jumps, ramps, offsets, extra noise), not
  recorded multipath.
- Slow GPS drift goes unnoticed, because each fix is only checked on its own.
  Testing several fixes together, or adding another reference such as wheel
  speed or a map, might catch it. Neither has been tried.
- If GPS is consistently wrong for five or more fixes, robust mode will follow
  it. Two sources cannot show which one is at fault.
- Not validated on real vehicle data.
