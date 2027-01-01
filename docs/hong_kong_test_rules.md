# Test rules: UrbanNav Hong Kong

Written on 31 December 2026, before any of this data was downloaded. Until then
only the dataset's web pages, its paper's summary, its issue tracker, its small
settings files and the sizes of its files had been read. The commit that adds this
file shows its date. Later changes go under [Changes](#changes), never into the
rules themselves.

**Why.** The best set of fixes was picked on the same six drives it was judged on
(Stage 8.8). This is its first test on drives that played no part in that choice.

## Data

Source: [UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset) (MIT licence).

| Drive | Date | Used |
| --- | --- | --- |
| Medium-Urban-1 | 17 May 2021 | whole drive |
| Deep-Urban-1 | 21 May 2021 | whole drive |
| Harsh-Urban-1 | 18 May 2021 | the part with a reference |

- **Tunnel-1 is left out.** Its reference is itself mostly estimated from an IMU.
- **Satellite data:** the receiver `ublox.f9p.splitter`, which shares the antenna
  of the reference system. If a drive's file has L1 pseudoranges for less than half
  of its seconds, `novatel.flexpak6` replaces it for that drive.
- **Orbits:** the merged broadcast file of the IGS for each day.
- **IMU:** the Xsens CSV files, not the phone's.
- **A drive is dropped only** if a file is missing or unreadable, or if its clocks
  cannot be matched. This is decided before the filter runs, and reported.

## Conversion

These steps change the format, not the method.

- IMU from 400 to 100 Hz by averaging each four samples. Axes from right, forward,
  up to forward, left, up.
- Satellite epochs within 0.05 s of a whole second count as that second. This
  receiver stamps them some milliseconds off, and the reader expects exact ones.
- The reference is judged at its own 1 Hz points, and interpolated only where the
  code needs a value in between. Its position is not moved to the antenna or IMU,
  as before. This may add about half a metre.
- Before any filter runs, the checks of Stage 8.1 confirm axes, signs, units and
  clocks against the reference. Only errors of conversion may be corrected here.

## Settings

Everything in `FROZEN` in
[`stage08_9_frozen_settings.py`](../stages/stage08_real_vehicle_data/stage08_9_frozen_settings.py)
stays as it is; a test compares that list with the code. The GPS error model keeps
the coefficients fitted on Nagoya 1 and Tokyo 1. The start uses the reference's
speed and heading, as in all of Stage 8.

Only what describes the IMU itself changes, by rules fixed here:

| | Old IMU | Xsens MTi 10-series |
| --- | --- | --- |
| Gyroscope noise density | 0.0046 °/s/√Hz | 0.03 °/s/√Hz |
| Gyroscope bias stability | 1.6 °/h | 18 °/h |
| Accelerometer noise density | 167 µm/s²/√Hz | 60 µg/√Hz (588 µm/s²/√Hz) |
| Accelerometer bias stability | 26.5 µm/s² | 15 µg (147 µm/s²) |
| Stop detector, gyroscope limit | 0.040 °/s | 0.0885 °/s |

- Values are from the manufacturer's leaflet (MTi 10-series, Rev. D, 2017). The
  noise measured by the dataset's authors is not used.
- The detector's limit covers the car's motion plus sensor noise, so it rises by
  the extra sensor noise. The old limit would find only 2% of the stops with an IMU
  this noisy. This rule was chosen on the six old drives, with noise added to them.

## Runs

All 32 combinations of the five fixes, in all three modes, on every drive: 288 runs.
All are published, whatever they show. "Best set" means parked hold, GPS quality,
gyroscope noise and slope, without the accelerometer noise.

## Questions and what counts as an answer

The measure is the 95% position error. Averages over drives are geometric means of
the ratio between two settings.

**1. Main question: does the best set beat no fixes in robust mode?**

| Result | Verdict |
| --- | --- |
| Lower error on every drive | confirmed |
| Lower on all but one drive, and on average | partly confirmed |
| Anything else | not confirmed |

**2. Does the best set also beat no fixes in standard mode?** Same table.

**3. Does the accelerometer's datasheet noise do harm?** Expected: adding it to the
best set raises the error, in standard and in robust mode. Same table, with
"higher".

**4. Does one cause hide another only in standard mode?** Expected, averaged over
the other three fixes:
- Standard: the slope fix helps more with the datasheet accelerometer noise than
  with the simulated one. Same table, with "helps more".
- Robust: the two ratios of the slope fix differ by less than a factor of 1.25 on
  average.

**5. Is the filter still too sure of itself?** Expected: with the best set, the true
position is inside the filter's own 95% bound less than 90% of the time, on every
drive, in standard and in robust mode.

**Also reported, without a verdict:** adaptive mode, with the number of drives on
which it gets lost (95% error above 100 m); whether the best set is still the best
of the 32; median errors; GPS errors; the share of stops found; how many stops there
are; and the best set with the old detector limit.

## Limits known in advance

- Three drives can support or weaken the result. They cannot prove it, and no
  statistical significance will be claimed.
- The hold and the slope fix need stops. How often these drives stop is not known.
  With few stops the best set may gain little, which would count against it.
- The GPS error model was fitted to another receiver in other cities.
- The old six drives remain the drives the best set was chosen on. Results of old
  and new drives are never averaged together.

## After the data has been seen

- An error in the code may be corrected. The change, its reason, and the results
  before and after are all reported under Changes.
- Nothing is retuned to these drives. Any further idea tried on them is labelled as
  exploration and does not change a verdict.

## Changes

### 31 December 2026, before any of the data was downloaded

A review of the rules found four gaps. Where these points differ from the rules
above, these points apply.

1. **Smallest gain that counts (questions 1 and 2).** "Confirmed" also needs an
   error at least 10% lower on average. Lower on every drive, but by less than 10%
   on average, is "partly confirmed". Before, any gain, however small, would have
   been enough.
2. **Dropped drives.** With two drives left, a question judged by the table is at
   best "partly confirmed", and only if both drives show the expected result;
   otherwise it is "not confirmed". With one drive left, no question gets a verdict.
3. **Holes in the reference.** Errors are judged only at points the reference
   really has. It is never interpolated between points more than 1 s apart. The
   filter runs on through a hole, but nothing is judged there. Each drive starts at
   its first GPS fix that has a reference point at the same second.
4. **One more frozen setting.** The greatest age of the satellite orbits, 2 hours
   for GPS and QZSS and 4 hours for Galileo, was missing from `FROZEN`. Its value
   has not changed.

### 1 January 2027, after the download and before any filter run

The data was downloaded and checked against the reference (Stage 8.10), and the GPS
errors were seen. No filter had run on it. All three drives are kept. Reading the
files needed four decisions that the rules left open:

1. **Exact satellite times.** The receiver's epochs are up to 6 ms off the whole
   second, in which a satellite moves over 20 m. The position is solved at the exact
   time; only the finished fix counts as that second.
2. **Ionosphere.** The merged orbit files (`BRDC00WRD_R`) leave out the GPS
   ionosphere coefficients that the solver needs. They come from the header of
   another merged IGS file of the same day, `BRDM00DLR_S`.
3. **Harsh-Urban-1 starts while moving.** Its IMU began 7.5 minutes before the
   reference. "The part with a reference" is applied to the IMU too, so the slope
   and gyroscope bias estimates get no head start.
4. **Clock.** The IMU is 10 ms late on all three drives. That is one sample, and it is
   left as it is.

One report is added, without a verdict: the best set on Harsh-Urban-1 in all three
modes, with the earlier 7.5 minutes of IMU data given to the stop detector and the
slope estimate. It shows what point 3 costs. It cannot change any verdict, whatever
it shows.

The code that runs the test and decides the verdicts (Stage 8.11) was also written
before the first run.
