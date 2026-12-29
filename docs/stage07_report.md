# Stage 7 Report: GPS + IMU Vehicle Localisation

Stage 7 estimates the position, speed and heading of a simulated car from a
100 Hz IMU and 1 Hz GPS. It compares three ways of handling bad GPS. This report
covers the method, the final results, where each mode fails, and what the results
do not show.

## Summary

- **Fusion works.** With normal GPS the filter's error at the fix times is
  1.82 m, against 2.83 m for the raw GPS. The IMU alone drifts to 143 m.
- **Robust mode is the best default when outages and large outliers are the main
  risk.** It is the only mode whose mean RMSE stays below 4 m in all five scenarios
  with normal GPS, outliers or outages. It costs 0.03 m with normal GPS and 0.24 m after a clean 10 s outage.
- **Adaptive mode is not safe on its own.** In 42 of 800 runs it got lost and had
  not recovered by the end. The other two modes always recovered.
- **No mode handles sustained GPS faults well.** With slow drift, a constant
  offset or much noisier GPS, the plain EKF has the lowest error, and all three
  modes are far too confident.

## Method

### State and motion model

The state is position, speed, heading and the two IMU biases:

$$\mathbf{x} = [x,\ y,\ v,\ \psi,\ b_a,\ b_g]^T$$

With measured acceleration $\tilde a$, measured yaw rate $\tilde\omega$ and
$a = \tilde a - b_a$, each step of $\Delta t = 0.01$ s is:

$$
\begin{aligned}
d &= v\,\Delta t + \tfrac12 a\,\Delta t^2 \\
x &\leftarrow x + d\cos\psi, \qquad y \leftarrow y + d\sin\psi \\
v &\leftarrow v + a\,\Delta t, \qquad \psi \leftarrow \psi + (\tilde\omega - b_g)\,\Delta t
\end{aligned}
$$

The biases are modelled as random walks, so the prediction leaves them unchanged.

### Covariance prediction

$$P \leftarrow F P F^T + Q$$

$F$ is the Jacobian of the motion model. $Q$ has three parts:

- **Accelerometer noise** $\sigma_a$ enters position and speed together:
  $\sigma_a^2\, g g^T$ with
  $g = [\tfrac12\Delta t^2\cos\psi,\ \tfrac12\Delta t^2\sin\psi,\ \Delta t,\ 0, 0, 0]^T$.
- **Gyroscope noise** adds $(\sigma_g \Delta t)^2$ to heading.
- **Bias random walks** add $\sigma_{ba}^2\Delta t$ and $\sigma_{bg}^2\Delta t$.

| Parameter | Value |
| --- | --- |
| Accelerometer noise $\sigma_a$ (per sample) | 0.15 m/s² |
| Gyroscope noise $\sigma_g$ (per sample) | 0.01 rad/s |
| Accelerometer bias walk $\sigma_{ba}$ | 0.025 m/s²/√s |
| Gyroscope bias walk $\sigma_{bg}$ | 0.0025 rad/s/√s |
| GPS noise, per axis | 2 m |

The simulator uses the same values, so the filter's noise model is exactly right
unless a GPS fault is injected. Real sensors will not match this well.

### GPS correction

GPS measures position, so $H$ picks out $x$ and $y$, and $R = (2\text{ m})^2 I$:

$$
\nu = z - H\mathbf{x}, \qquad S = H P H^T + R, \qquad K = P H^T S^{-1}
$$

$$
\mathbf{x} \leftarrow \mathbf{x} + K\nu, \qquad
P \leftarrow (I - KH)\,P\,(I - KH)^T + K R K^T
$$

The second form of the covariance update (Joseph form) keeps $P$ symmetric and
valid under rounding.

### Three ways to treat a fix

The normalised innovation squared, $\text{NIS} = \nu^T S^{-1} \nu$, says how
surprising a fix is given the filter's own uncertainty.

| Mode | Rule |
| --- | --- |
| Standard | Use every fix. |
| Adaptive | Use the fix if NIS ≤ 11.83. Reject it if NIS ≥ 25. In between, use it with $R$ scaled by NIS / 11.83. |
| Robust | Adaptive, plus the two rules below. |

1. **Confirmation.** If one fix could move the filter by more than 20 m
   ($\sqrt{25\,\lambda_{max}(S)} > 20$ m), it must agree with the previous fix,
   which must be at most 3 s old. Otherwise it is held and not used.
2. **Restart.** After 5 rejections in a row, the filter restarts from a straight
   line fitted through the rejected fixes.

## Final evaluation

100 datasets (25 for each of four manoeuvres), 8 scenarios and 3 modes. All modes
saw the same data. The seeds were not used in any earlier stage, and no setting
was changed after seeing these results.

![Accuracy and consistency by scenario](../results/stage07/final_evaluation/final_evaluation.png)

Mean position RMSE over the 60 s run, with the 95% interval of the mean:

| Scenario | Standard | Adaptive | Robust |
| --- | --- | --- | --- |
| Normal GPS | 2.16 (2.10–2.21) | 2.16 (2.10–2.21) | 2.19 (2.12–2.26) |
| Three large outliers | 5.62 (5.55–5.69) | 2.23 (2.17–2.29) | 2.29 (2.21–2.37) |
| 5 s outage | 2.35 (2.27–2.43) | 2.35 (2.27–2.43) | 2.44 (2.35–2.55) |
| 10 s outage | 2.99 (2.82–3.17) | 2.99 (2.82–3.17) | 3.23 (3.01–3.46) |
| 10 s outage ending on an outlier | 8.84 (8.65–9.04) | 22.07 (14.88–29.86) | **3.59** (3.32–3.86) |
| Drift 1 m/s for 20 s | **7.31** (7.17–7.45) | 12.92 (11.65–14.28) | 8.88 (8.59–9.15) |
| 15 m offset for 10 s | **7.20** (7.07–7.32) | 15.44 (12.84–18.49) | 7.88 (7.57–8.18) |
| 4x GPS noise for 20 s | **4.18** (4.05–4.31) | 8.49 (6.36–11.00) | 5.78 (5.18–6.41) |

Bold marks a mode that beats both others, judged on paired differences.

### Consistency

A useful filter also knows how wrong it is. Two standard checks:

- **NIS** compares GPS fixes with the prediction. Its mean should be 2, with 95%
  of values below 5.99.
- **NEES** compares the full state with the truth. Its mean should be 6, with 95%
  of values below 12.59.

| Scenario | NIS mean (S / A / R) | NEES mean (S / A / R) | NEES inside 95% bound (S / A / R) |
| --- | --- | --- | --- |
| Normal GPS | 1.95 / 1.95 / 1.95 | 6.1 / 6.1 / 6.3 | 93 / 93 / 93% |
| Three large outliers | 6.94 / 1.95 / 1.95 | 36 / 6.2 / 6.4 | 33 / 93 / 93% |
| 5 s outage | 1.94 / 1.94 / 1.94 | 6.1 / 6.1 / 6.3 | 94 / 94 / 93% |
| 10 s outage | 1.94 / 1.94 / 1.94 | 6.2 / 6.2 / 6.3 | 93 / 93 / 93% |
| 10 s outage + outlier | 12.7 / 1.97 / 1.94 | 133 / 184 / 6.4 | 28 / 84 / 93% |
| Drift 1 m/s | 5.63 / 3.66 / 3.30 | 95 / 114 / 85 | 42 / 40 / 57% |
| 15 m offset | 4.75 / 3.38 / 3.25 | 88 / 93 / 64 | 46 / 44 / 64% |
| 4x GPS noise | 2.47 / 2.47 / 2.55 | 22 / 31 / 32 | 55 / 54 / 56% |

- With good GPS, and through outages, the filter is close to consistent.
- Under sustained faults the reported uncertainty cannot be trusted.
- **NIS alone can hide a failure.** It covers only good fixes that were used. A
  filter that rejects nearly everything still scores well: 1.97 for adaptive mode
  in the scenario where 19 of 100 runs got lost. On a real car there is no NEES,
  so the rejection rate has to be watched too.

## Failure cases

A run counts as not recovered if its RMSE over the last 5 s is above 10 m. By
then every fault has been over for at least 10 s.

| Scenario | Standard | Adaptive | Robust |
| --- | --- | --- | --- |
| 10 s outage ending on an outlier | 0 | 19 | 0 |
| Drift 1 m/s | 0 | 11 | 0 |
| 15 m offset | 0 | 6 | 0 |
| 4x GPS noise | 0 | 6 | 0 |
| The other four scenarios | 0 | 0 | 0 |

**1. Lockout (adaptive).** After a long outage the filter is so uncertain that a
39 m outlier can pass the gate. The filter then trusts a wrong position, and the
good fixes that follow look like outliers. In these 19 runs it rejected 28 or 29
of the later good fixes and ended about 190 to 280 m off. Robust mode avoids this,
because the outlier does not agree with the fix before or after it.

**2. Following a slow drift (all modes).** Each drifting fix is only slightly
different from the last, so none looks wrong. Only 2% were rejected. The estimate
moves with the GPS, up to 19 m off in Stage 7.3.4.

**3. Rejecting GPS when it comes back (adaptive and robust).** When a drift or
offset ends suddenly, the good fixes disagree with the misled filter. Adaptive
mode can stay lost. Robust mode restarts, which takes 5 fixes, so it does worse
than the standard filter, which starts correcting at once.

**4. Much noisier GPS (adaptive and robust).** The gate assumes 2 m noise. At 8 m
it rejects about 40% of the noisy fixes and loses useful information.

## Which mode to use

| Main risk | Mode |
| --- | --- |
| Outages and isolated large outliers | Robust |
| Slow drift, offsets or uncertain GPS noise | Standard, and do not trust its covariance |

Adaptive mode is kept to show why gating needs a way to recover.

## Assumptions and limitations

- **Simulation only.** Nothing has been tested on a real vehicle.
- **The filter knows the true noise levels.** For a real IMU, derive them from the
  noise densities in its datasheet.
- Motion is planar: no roll, pitch, or gravity leaking into the accelerometer.
- No sensor misalignment, wheel slip, IMU saturation or timing delays.
- GPS faults are simple shapes with chosen sizes and times, not recordings of
  multipath. The failure counts apply to these cases, not to real driving.
- The 10 s outage ends exactly on an outlier by design. It shows that the failure
  exists, not how common it is.
- If GPS is consistently wrong for 5 or more fixes, robust mode will follow it.
- Robust mode was designed after seeing the outage failure in Stage 7.3.3. The
  data here is new, but the type of fault is not.
- Drift might be caught by testing several fixes together, or by adding wheel
  speed or a map. Neither has been tried.

## Reproducing the results

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover tests
python stages/stage07_vehicle_sensor_fusion/stage07_4_final_evaluation.py
```

The evaluation takes 2 to 5 minutes and uses half of the CPU cores. It writes to
`results/stage07/final_evaluation/`:

| File | Contents |
| --- | --- |
| `summary.csv` | One row per scenario and mode |
| `paired_differences.csv` | RMSE differences between modes, with intervals |
| `per_run_results.csv` | All 2400 runs |
| `baselines.csv` | Raw GPS and IMU-only errors |
| `final_evaluation.png` | The figure above |

Supporting studies: 7.3.1 (Monte Carlo), 7.3.2 and 7.3.3 (outages) and 7.3.4 (GPS
degradation), in `stages/stage07_vehicle_sensor_fusion/`.
