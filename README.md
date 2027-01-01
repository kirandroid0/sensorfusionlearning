# Standstill: GPS + IMU sensor fusion

How well can a car know where it is from one GPS position a second and a motion
sensor (IMU)? This project builds an extended Kalman filter in Python from the
ground up, tests it in simulation and on nine real drives in three cities, and runs it
live as a ROS 2 node.

The name comes from the main finding: in a new city the filter failed mostly because it
did not notice when the car stood still.

## Main result

Five fixes were tried on six drives in Japan. The best set of four cut large position
errors by 43% in robust mode and 50% in standard mode. Then all settings and the pass
criteria were written down **before** downloading three drives from another city, car and
sensor.

**The gain did not carry over.** In Hong Kong the same set made large errors 13%
and 42% worse on average.

![95% position errors in Japan and Hong Kong, without the fixes and with the best set](results/stage08/summary.png)

The main cause was found afterwards. That car vibrates more when it stands, so the
filter noticed only 4 to 6% of the time it stood still, and the slope correction drifted.
Told when the car stands, the same filter beats the one without fixes on all three
drives, in both modes. That last step used the answer, so it explains the failure but is not a fair test.

The figure shows a geometric mean over the drives. Details: [test
rules](docs/hong_kong_test_rules.md) and [every step on real drives](docs/stage08_real_drives.md).

## What is in it

| Part | What it does |
| --- | --- |
| Filter | Position, speed, heading and two sensor biases, at 100 Hz |
| Three ways to treat bad GPS | Accept all (standard), weigh down (adaptive), check and restart (robust) |
| GPS solver | Positions from raw GPS, Galileo and QZSS measurements |
| Real-drive fixes | Stop detection, GPS error sizes, datasheet noise, slope correction |
| Live node | Handles late GPS and gaps, and finds its own start; see [ros2/](ros2/README.md) |

## Results in simulation

Mean position error (RMSE) on 100 new datasets. Raw GPS alone is off by 2.83 m.

| Scenario | Standard | Adaptive | Robust |
| --- | --- | --- | --- |
| Normal GPS | 2.16 m | 2.16 m | 2.19 m |
| Three large outliers | 5.62 m | 2.23 m | 2.29 m |
| 10 s outage ending on an outlier | 8.84 m | 22.07 m | 3.59 m |
| Drift 1 m/s for 20 s | 7.31 m | 12.92 m | 8.88 m |

Robust mode is the safest choice against outages and large outliers. No mode notices slow
GPS drift. The [Stage 7 report](docs/stage07_report.md) has the maths and all scenarios.

## Limits

- **In Hong Kong the tested filter was worse than no filter.** Keeping the last GPS fix until
  the next one gives a 95% error of 49 m, against 72 to 73 m. In Japan the filter halved it,
  from 35 to 17 m.
- **The filter is too sure of itself.** In Hong Kong the true position was inside its own
  95% bound only 14 to 33% of the time.
- **Bad GPS between tall buildings** causes most of the error that is left.
- **Adaptive mode is not safe.** It lost the car on all three Hong Kong drives.
- The filter works on a flat map: no height, and slopes only as a correction.
- It has not been compared with an established method yet.

## Run it

```bash
python -m pip install -r requirements.txt
python -m unittest discover tests      # about a minute
python stages/stage01_baseline/stage01_baseline.py
```

Scripts run from any folder. Stages 1 to 7 simulate their own data. Stage 8 needs two
public datasets, which are not in this repository: [PPC](https://github.com/taroz/PPC-Dataset)
for Japan and [UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset) for Hong Kong.
Stages 8.1 and 8.10 say where to put the files.

```text
common/     shared code: filter maths, GPS solver, helpers
stages/     one folder per stage, each script runnable
docs/       the stages, the reports and the rules of the Hong Kong test
results/    tables and figures, by stage
data/       generated datasets and computed GPS positions
ros2/       the live node
tests/      quick checks of the maths and the filter
```

[All stages](docs/stages.md) lists what each script asks, from the first filter (1) to the
live node (9).
