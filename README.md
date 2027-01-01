# GPS + IMU Sensor Fusion

A 2D vehicle localisation project built in stages, from a basic extended Kalman
filter (EKF) to one that survives GPS outliers and outages. A 100 Hz IMU drives
the prediction and 1 Hz GPS corrects it. Stages 1 to 7 are simulated, Stage 8 uses
real drives, and Stage 9 runs the filter live as a ROS 2 node.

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
  gnss.py                 GPS positions from raw satellite measurements
  plotting.py, paths.py   figure helpers and repository paths
stages/                 one folder per stage, each script runnable
data/generated/stage07/ example datasets written by stage 7.2
data/raw/               downloaded datasets, not in Git
data/processed/ppc/     GPS fixes computed in stage 8.2
docs/                   the Stage 7 report and the rules of the Hong Kong test
results/                CSVs and figures, by stage
ros2/                   ROS 2 workspace with the live node; see its README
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
| 9.1 | Run the filter on live data: late GPS, gaps, and no given start |

Stage 7.3 reads the datasets written by 7.2. The other 7.3.x scripts simulate
their own data. 7.3.3 takes 2 to 7 minutes and 7.3.4 and 7.4 up to 5 minutes; the rest
take under two minutes, except 8.8 with about 8.

## Final results

Mean position RMSE on 100 datasets that no earlier stage used (Stage 7.4). Raw GPS
alone is off by 2.83 m, and the IMU alone drifts to 143 m.

| Scenario | Standard | Adaptive | Robust |
| --- | --- | --- | --- |
| Normal GPS | 2.16 m | 2.16 m | 2.19 m |
| Three large outliers | 5.62 m | 2.23 m | 2.29 m |
| 10 s outage | 2.99 m | 2.99 m | 3.23 m |
| 10 s outage ending on an outlier | 8.84 m | 22.07 m | 3.59 m |
| Drift 1 m/s for 20 s | 7.31 m | 12.92 m | 8.88 m |
| 15 m offset for 10 s | 7.20 m | 15.44 m | 7.88 m |
| Runs that never recovered (all 8 scenarios) | 0 of 800 | 42 of 800 | 0 of 800 |

- **Robust** is the best choice when outages and large outliers are the main risk.
- **Adaptive** can lock out good GPS for good after trusting one bad fix.
- **No mode** notices slow GPS drift, and there the plain EKF does best.

The [Stage 7 report](docs/stage07_report.md) has the maths, consistency checks,
failure analysis and full limitations.

## Real data (Stage 8, in progress)

Stage 8 uses the [PPC dataset](https://github.com/taroz/PPC-Dataset) (MIT
licence): six drives in Nagoya and Tokyo with a 100 Hz IMU, raw GNSS
measurements and an accurate reference trajectory. Download it from the link in
its README and unpack it into `data/raw/ppc/`, so that
`data/raw/ppc/nagoya/run1/imu.csv` exists.

Stage 8.1 compared the IMU with the reference:

- The axes are x forward, y left and z up. The dataset's README says y right and
  z down, but the data disagrees on every axis.
- Scale, units and clocks are right.
- Gravity is the main gap to the simulation. On slopes it adds up to 1.45 m/s² to
  the forward axis, which the planar filter would read as acceleration.

Stage 8.2 computes a position every second from the raw GPS, Galileo and QZSS
measurements (1 to 2 minutes for all drives) and compares it with the reference:

| Drive | Seconds with a fix | Median error | 95% of errors below | Over 10 m |
| --- | --- | --- | --- | --- |
| Nagoya 1 | 95% | 1.1 m | 16.7 m | 6% |
| Nagoya 2 | 98% | 1.2 m | 53.5 m | 22% |
| Nagoya 3 | 99% | 2.4 m | 25.4 m | 26% |
| Tokyo 1 | 86% | 2.0 m | 27.7 m | 15% |
| Tokyo 2 | 94% | 2.1 m | 8.7 m | 4% |
| Tokyo 3 | 94% | 2.6 m | 20.1 m | 10% |

- Typical fixes are as good as the simulated ones. The bad ones are far worse,
  up to 223 m.
- The bad fixes depend on the view of the sky: 36% are over 10 m off with 6 or 7
  satellites, and none with 13 or more.
- Errors are not independent. Each is strongly related to the one before
  (rank correlation 0.64 to 0.79), while a Kalman filter assumes no relation.

Stage 8.3 runs the Stage 7 filter on these drives with no setting changed. Median
position error, judged five times a second:

| Drive | Raw GPS, last fix held | Standard | Adaptive | Robust |
| --- | --- | --- | --- | --- |
| Nagoya 1 | 1.47 m | 1.67 m | 40.89 m | 1.34 m |
| Nagoya 2 | 1.94 m | 4.73 m | 73.71 m | 1.80 m |
| Nagoya 3 | 4.22 m | 3.87 m | 8.34 m | 3.26 m |
| Tokyo 1 | 4.12 m | 4.41 m | 185.57 m | 2.73 m |
| Tokyo 2 | 2.72 m | 2.27 m | 2.40 m | 2.21 m |
| Tokyo 3 | 3.18 m | 2.90 m | 3.38 m | 2.80 m |

These runs were given the true starting speed and heading; the default start
changes the standard and robust medians by at most 0.1 m.

- **Adaptive mode fails on every drive.** It locks out good GPS and its 95% error
  is at least 190 m.
- **Robust mode is the best of the three, but the gain is small.** It helps
  between fixes. At the fix times it is no better than raw GPS, and its worst
  errors still exceed 200 m on four of the six drives.
- **Bad GPS does most of the damage.** With ideal GPS on the same drives, robust
  mode's 95% error, averaged over drives, falls from 35 m to 7 m. Removing gravity
  only brings it to 32 m. Run with `--causes` to reproduce this.
- **The filter loses its heading when the car is parked.** Nothing shows which way
  a stationary car points, so GPS jitter turns the estimate. In robust mode the
  typical heading error grows from 1 to 5 degrees when stopping to 8 to 68 when
  driving off. The simulated car never stopped.

Stage 8.4 detects stops from the IMU alone and holds heading and speed until the
car moves; how GPS fixes are accepted is unchanged. The detector finds 74 to 94%
of the parked time and is never wrong above 0.8 m/s. Robust mode, before and after:

| Drive | Heading error driving off | Median position error | 95% of errors below |
| --- | --- | --- | --- |
| Nagoya 1 | 14.6 to 0.9 degrees | 1.34 to 1.28 m | 23.0 to 21.2 m |
| Nagoya 2 | 38.8 to 9.6 degrees | 1.80 to 1.55 m | 65.4 to 48.7 m |
| Nagoya 3 | 68.2 to 4.7 degrees | 3.26 to 2.90 m | 27.7 to 23.5 m |
| Tokyo 1 | 22.7 to 3.1 degrees | 2.73 to 2.71 m | 47.2 to 42.3 m |
| Tokyo 2 | 9.7 to 3.2 degrees | 2.21 to 2.22 m | 11.5 to 11.5 m |
| Tokyo 3 | 7.6 to 3.3 degrees | 2.80 to 2.80 m | 34.1 to 30.1 m |

- **Standard and adaptive mode do not gain reliably**, and are worse on some
  drives. Bad GPS while driving can turn their estimate around, and holding then
  keeps the wrong heading.
- **The parked heading did cause most adaptive lockouts.** With ideal GPS and
  level roads (`--ideal`), adaptive mode got lost on five of six drives before
  and on one after. With real GPS it still fails on all six.

Stage 8.5 replaces the fixed 2 m GPS error with a size for each fix, predicted
from the satellites used and excluded. The prediction is fitted on Nagoya 1 and
Tokyo 1. Averages over the other four drives:

| Mode | GPS error size | Median | 95% of errors below | RMSE |
| --- | --- | --- | --- | --- |
| Standard | same 2 m | 3.21 m | 29.9 m | 15.1 m |
| Standard | same 2.4 m | 3.31 m | 30.0 m | 14.8 m |
| Standard | by satellites | 2.73 m | 23.6 m | 11.8 m |
| Adaptive | same 2 m | 84.94 m | 1137 m | 557 m |
| Adaptive | same 2.4 m | 96.48 m | 1136 m | 577 m |
| Adaptive | by satellites | 2.81 m | 459 m | 202 m |
| Robust | same 2 m | 2.37 m | 28.5 m | 19.3 m |
| Robust | same 2.4 m | 2.42 m | 27.1 m | 19.0 m |
| Robust | by satellites | 2.57 m | 22.6 m | 17.7 m |

- **Large errors shrink, and satellite quality is the reason.** One larger size
  for all fixes, covering the same share of errors, barely helps.
- **Robust mode's median gets slightly worse**, mostly on Nagoya 2 and 3.
- **The simplest mode now has the lowest RMSE.** Once poor fixes carry less
  weight, accepting everything beats rejecting and restarting on that measure.
- **Adaptive mode still gets lost** on all three Tokyo drives.
- **The sizes are too small in Tokyo.** 80% of errors should be inside the claimed
  bound; on Tokyo 2 and 3 only 62% and 37% are. Errors there share an offset of
  about 2 m that the satellite count cannot show.

Stage 8.6 replaces the simulated IMU noise with values from the
[ADIS16505 datasheet](https://www.analog.com/media/en/technical-documentation/data-sheets/adis16505.pdf)
(Rev. C). One printed column there is shifted by a line; the script explains how
it was read. Averages over all six drives:

| Mode | IMU noise | Median | 95% of errors below | RMSE |
| --- | --- | --- | --- | --- |
| Standard | simulated | 2.62 m | 27.2 m | 13.0 m |
| Standard | datasheet, gyroscope only | 2.32 m | 20.0 m | 10.1 m |
| Standard | datasheet, both | 6.67 m | 56.8 m | 24.4 m |
| Robust | simulated | 2.36 m | 24.9 m | 16.3 m |
| Robust | datasheet, gyroscope only | 2.18 m | 20.5 m | 14.3 m |
| Robust | datasheet, both | 2.91 m | 26.8 m | 16.8 m |

- **The gyroscope values help** standard and robust mode, whose typical heading
  error while driving falls below 1 degree on every drive. Adaptive mode varies:
  it recovers on Tokyo 3 but now gets lost on Nagoya 2.
- **The accelerometer values hurt, because of hills.** The datasheet describes
  the sensor alone, while gravity on a slope adds far more. Adaptive mode gets
  lost on all six drives.
- **Hills matter more than Stage 8.3 suggested.** With gravity removed using the
  reference (`--level`), the full datasheet set is the best in every mode: the
  95% error is 14.7 m standard, 12.9 m adaptive and 15.7 m robust. The large
  simulated noise had been hiding this.
- **The filter is overconfident.** With datasheet values the true position is
  inside its 95% bound less than half of the time, even on a level road.

Stage 8.7 estimates the slope from the IMU alone. Every stop shows the direction
of gravity and the gyroscope biases; while driving, the gyroscopes turn that
direction with the car. This cuts 95% of the forward acceleration errors from
below 0.41 to 0.86 m/s² to below 0.10 to 0.15 m/s², as good as using the reference
slope. Averages over all six drives, as median / 95% position error:

| Slope from | Datasheet noise | Standard | Adaptive | Robust |
| --- | --- | --- | --- | --- |
| none | both sensors | 6.67 / 56.8 m | 1409 / 2159 m | 2.91 / 26.8 m |
| none | gyroscope only | 2.32 / 20.0 m | 97.7 / 905 m | 2.18 / 20.5 m |
| IMU | both sensors | 4.46 / 40.6 m | 410 / 621 m | 2.66 / 20.9 m |
| IMU | both, plus slope drift | 2.90 / 18.1 m | 172 / 402 m | 2.48 / 20.0 m |
| IMU | gyroscope only | 2.19 / 19.4 m | 1.99 / 117 m | 2.06 / 18.6 m |
| reference | both sensors | 2.11 / 14.7 m | 2.03 / 12.9 m | 2.00 / 15.7 m |

- **The correction helps with every choice of noise**, averaged over the drives.
- **The full datasheet noise is still too optimistic.** The small errors left in
  the slope last for many seconds, which the filter does not expect. The best
  practical choice keeps the large simulated noise for the accelerometer.
- **With that choice adaptive mode works on five of the six drives.** It still
  gets lost on Tokyo 1.

Stage 8.8 switches the five fixes on and off in all 32 combinations, 576 runs
in all (about 8 minutes; `--analyse` repeats only the analysis). The table gives
the change of the 95% error, as a geometric mean over the six drives, and in
brackets how many drives improved. The best set is every fix except the
accelerometer noise.

| Fix | Standard, alone | Standard, in best set | Robust, alone | Robust, in best set |
| --- | --- | --- | --- | --- |
| Parked hold | -6% (2) | -11% (4) | -12% (5) | -17% (3) |
| GPS quality | -2% (3) | -20% (6) | -11% (6) | -17% (4) |
| Gyroscope noise | -38% (6) | -32% (6) | -10% (4) | -19% (5) |
| Accelerometer noise | +267% (0) | +120% (0) | +16% (1) | +16% (1) |
| Slope from IMU | +5% (1) | -4% (6) | -16% (5) | -10% (6) |

- **One cause can hide another, but it depends on the filter.** In standard mode
  the slope fix changes nothing while the accelerometer noise is large, and
  removes 35% of the error once it is small (five of six drives). Robust mode
  shows no such link, and adaptive mode varies too much between drives to tell.
- **The accelerometer's datasheet noise hurts in every setting** of the other
  fixes, in every mode, as long as the slope comes from the IMU.
- **The best set is the same in every mode**, but it was picked on these six
  drives, so it needs a test on new data.

Stage 8.9 prepares that test, on UrbanNav Hong Kong: another city, car, IMU and GPS
receiver. The [test rules](docs/hong_kong_test_rules.md) and all settings were fixed
before downloading any of it. Only what describes the IMU changes, by its datasheet.
In a rehearsal, noise was added to the six old drives to match the new IMU:

- **The stop detector needs a higher limit.** The old one would find only 1 to 2% of
  the stops, because the new gyroscope's noise alone exceeds it. Raised by the extra
  noise that the datasheet predicts, it finds 77 to 94%, about as many as before.
- **The best set still helps**, with 45% lower large errors in standard mode and 41%
  in robust mode, on average over the drives it was chosen on.

Stage 8.10 reads that data and repeats the checks of Stage 8.1. Axes, units and clocks
are right on all three drives. GPS is harder there than in Japan:

| Drive | Seconds with a fix | Median error | 95% of errors below |
| --- | --- | --- | --- |
| Medium-Urban-1 | 86% | 4.5 m | 26.1 m |
| Deep-Urban-1 | 74% | 3.3 m | 27.1 m |
| Harsh-Urban-1 | 83% | 8.1 m | 60.3 m |

Stage 8.11 is the test itself, run once with the settings and rules fixed beforehand.
**The best set from Japan did not carry over.** Ratios below 1 mean a lower 95% error:

| Question | Mode | Average | Medium | Deep | Harsh | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Best set against no fixes | robust | 1.13 | 0.72 | 2.27 | 0.87 | not confirmed |
| 2. Best set against no fixes | standard | 1.42 | 3.65 | 0.75 | 1.05 | not confirmed |
| 3. Datasheet accelerometer noise does harm | robust | 0.97 | 1.24 | 0.87 | 0.83 | not confirmed |
| 3. Datasheet accelerometer noise does harm | standard | 7.06 | 2.49 | 19.80 | 7.13 | confirmed |
| 4. Slope fix hardly depends on that noise | robust | 0.87 | 0.91 | 0.81 | 0.91 | confirmed |
| 4. Slope fix gains more with that noise | standard | 2.05 | 1.58 | 1.93 | 2.83 | not confirmed |

Question 5, whether the filter is too sure of itself, is confirmed: the true position is
inside its own 95% bound 33% of the time in robust mode and 14% in standard mode.

The stop detector found only 4 to 6% of the time spent standing still, with no false
alarms. The parked hold and the slope estimate both depend on it, so they were tested
with very few detected stops. In robust mode the slope fix raised the 95% error of the
best set on all three drives.
Giving Harsh-Urban-1 its earlier IMU data changed little (99.3 m to 98.4 m, robust).

Stage 8.12 looks for the cause. It was done **after seeing the result** and changes no
verdict. Parts of the input are replaced by the truth, with all settings left frozen.
95% error, geometric mean over the three drives:

| Run | Standard | Robust |
| --- | --- | --- |
| No fixes | 51.6 m | 64.0 m |
| Best set, as tested | 73.5 m | 72.1 m |
| Best set without the slope fix | 55.3 m | 42.2 m |
| Best set, true stops | 33.7 m | 32.1 m |
| Best set, ideal GPS and true stops | 3.1 m | 5.0 m |

- **The missed stops are the main cause.** Given the true stops, the best set beats no
  fixes on every drive in both modes. This is an upper limit: no detector is perfect.
- **Why they were missed:** at a stop this car shakes sideways by 0.37 to 0.39 m/s², against
  0.02 in Nagoya and 0.17 to 0.25 in Tokyo. The detector's accelerometer signal is then
  0.019 to 0.020, just over its limit of 0.015. The limit for the gyroscope, adapted from
  the datasheet, is also too tight: on its own it passes only about half the time.
- **Why that hurts:** between stops the slope estimate drifts. Its error reached 0.7 to
  1.7 m/s², while ignoring the slope costs 0.1 to 0.4.
- **Adaptive mode** loses the car on two of the three drives even with the true stops.
- **GPS causes most of what is left.** The error sizes fitted in Japan are too small here.

A detector that copes with this vibration must be tested on new drives: these three have
now been looked at.

## Live filter and ROS 2 node (Stage 9)

Stage 9.1 feeds the best set of Stage 8.8 one sample at a time, as in a car. A late
GPS fix is applied at the time it was measured, and the IMU samples since then are
run again. The [ROS 2 node](ros2/README.md) is a thin layer on top.

- **It gives the same result as the offline filter.** With the same start and GPS
  0.2 s late, positions are identical on all six drives. What is known at the moment
  itself, before the late fix arrives, has a 95% error at most 0.7 m larger.
- **It can start without the reference.** It waits until five fixes in a row lie on
  a straight line at driving speed, which took 20 to 148 s. From there its errors
  are nearly those of the filter that was given the start.

## Limitations

These apply to the simulated stages (1 to 7).

- Planar motion only: no roll, pitch, or gravity leaking into the IMU axes.
- No sensor misalignment, wheel slip, IMU saturation or timing delays.
- GPS faults are simple shapes (jumps, ramps, offsets, extra noise), not
  recorded multipath.
- Slow GPS drift goes unnoticed, because each fix is only checked on its own.
  Testing several fixes together, or adding another reference such as wheel
  speed or a map, might catch it. Neither has been tried.
- If GPS is consistently wrong for five or more fixes, robust mode will follow
  it. Two sources cannot show which one is at fault.
- The car never stops, which hides the heading problem found in Stage 8.3.
