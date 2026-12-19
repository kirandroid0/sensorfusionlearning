# GPS + IMU Sensor Fusion

Shared simulation and EKF code lives in `common/ekf_core.py`.



## Requirements

Python 3.10 or newer is recommended.

Install dependencies:

```bash
python -m pip install numpy scipy matplotlib
```


## Stage descriptions

### Stage 1: Baseline localization
Compares GPS-only zero-order hold, IMU-only dead reckoning, and EKF localization using the Van Loan covariance model.

### Stage 2: Monte Carlo Q comparison
Runs 50 seeds. For each seed, both covariance models receive the same generated GPS and IMU measurements:
- Original manually selected diagonal Q
- Van Loan-derived Qd

It reports mean, standard deviation, minimum, maximum, paired mean difference, and the number of seeds where Van Loan has lower RMSE.

### Stage 3: GPS outage
Compares normal GPS operation with a 10-second GPS outage from 15 s to 25 s. It plots actual position error and the EKF's combined position uncertainty indicator.

## Important modelling notes

1. The vehicle model is a simplified planar model with state `[x, y, v, heading, accelerometer_bias, gyro_bias]`.
2. The IMU model adds constant biases and independent Gaussian sample noise.
3. The bias random-walk spectral densities are currently zero because the simulated biases are constant.
4. The Van Loan implementation preserves the approximate noise-PSD conversion in the supplied script. It should not yet be treated as a calibrated physical IMU noise model.
5. The continuous-time Van Loan covariance discretization is paired here with an Euler-style nonlinear state prediction. A later stage should make the state transition and covariance discretization mathematically consistent.
6. GPS-only uses zero-order hold. IMU-only dead reckoning is initialized using the first GPS position and nominal speed and heading, so it is not fully independent of GPS initialization.



