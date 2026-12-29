"""
Fast checks of the math and the filter. Run from the repository root:
    python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "stages" / "stage07_vehicle_sensor_fusion"))
sys.path.insert(0, str(ROOT / "stages" / "stage08_real_vehicle_data"))

import ekf_math
import ekf_van_loan
import stage07_2_sensor_simulation as sensor_sim
import stage07_3_2_gps_outage as outage_test
import stage07_3_4_gps_degradation as degradation
import stage07_3_ekf as ekf
import stage07_4_final_evaluation as final
import stage08_1_data_check as real_data


class SharedMath(unittest.TestCase):
    def test_closed_form_matches_van_loan(self):
        qc = ekf_van_loan.QC_DYNAMIC_BIAS
        for v, heading, dt in ((5.0, 0.0, 0.1), (14.0, 2.5, 0.1), (9.0, -1.2, 1.0)):
            Phi, Qd = ekf_math.discretise(
                v, heading, dt, ekf_math.process_noise_block(qc, dt)
            )
            Phi_ref, Qd_ref = ekf_math.van_loan_reference(v, heading, dt, qc)
            np.testing.assert_allclose(Phi, Phi_ref, atol=1e-12)
            np.testing.assert_allclose(Qd, Qd_ref, atol=1e-12)


class Stage7Filter(unittest.TestCase):
    def test_prediction_jacobian(self):
        """With P = e e^T, F P F^T exposes F; compare with finite differences."""
        state = np.array([3.0, -2.0, 9.0, 0.7, 0.1, 0.01])
        base, Q = ekf.predict(state, np.zeros((6, 6)), 0.5, 0.05)
        eps = 1e-6
        for i in range(6):
            step = np.zeros(6)
            step[i] = eps
            column = (ekf.predict(state + step, np.zeros((6, 6)), 0.5, 0.05)[0]
                      - base) / eps
            unit = np.outer(step, step) / eps**2
            _, P = ekf.predict(state, unit, 0.5, 0.05)
            np.testing.assert_allclose(P - Q, np.outer(column, column), atol=1e-6)

    def test_known_results(self):
        """Guards refactoring: values recorded before the code was optimised."""
        truth, imu, gps = ekf.load_dataset("lane_change")
        for mode, expected in (("standard", 5.639423569643481),
                               ("adaptive", 2.345826533445825)):
            rmse = ekf.run_filter(truth, imu, gps, mode)["position_rmse"]
            self.assertAlmostEqual(rmse, expected, places=8)

    def test_covariance_stays_valid(self):
        data = sensor_sim.build_sensor_dataset("s_curve", 1)
        P = ekf.run_filter(
            data["truth"], data["imu"], data["gps"], "robust"
        )["covariances"]
        np.testing.assert_allclose(P, P.transpose(0, 2, 1), atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(P).min(), 0.0)


class RobustMode(unittest.TestCase):
    def test_outlier_after_outage(self):
        """A seed on which the adaptive filter accepts the outlier and diverges."""
        for seed in range(50):
            data = sensor_sim.build_sensor_dataset("straight", seed)
            gps, _ = outage_test.filter_gps_outage(data["gps"], 20.0, 30.0)
            adaptive = ekf.run_filter(data["truth"], data["imu"], gps, "adaptive")
            if adaptive["position_rmse"] > 10.0:
                break
        else:
            self.fail("No diverging seed found")
        robust = ekf.run_filter(data["truth"], data["imu"], gps, "robust")
        self.assertLess(robust["position_rmse"], 10.0)
        self.assertFalse(robust["gps_accepted"][3000])

    def test_restart_after_lockout(self):
        """Fixes that jump by 200 m for good must end in a restart, not lockout."""
        data = sensor_sim.build_sensor_dataset("straight", 0)
        gps = {key: values.copy() for key, values in data["gps"].items()}
        gps["x"][25:] += 200.0
        result = ekf.run_filter(data["truth"], data["imu"], gps, "robust")
        self.assertEqual(result["gps_restart"].sum(), 1)
        offset = result["position_error"][-1, 0]
        self.assertAlmostEqual(offset, 200.0, delta=10.0)


class GpsFaults(unittest.TestCase):
    def test_injected_error_sizes(self):
        """Faults must have the stated size and leave all other fixes alone."""
        gps = sensor_sim.build_sensor_dataset("straight", 3)["gps"]
        cases = {"No fault": {25: 0.0}, "Drift 1 m/s": {19: 0, 25: 5, 39: 19, 40: 0},
                 "Drift 1 m/s and return": {25: 5, 30: 10, 35: 5, 40: 0},
                 "Offset 15 m": {19: 0, 20: 15, 29: 15, 30: 0},
                 "Outliers 10 m": {12: 10, 13: 0, 30: 10, 45: 10}}
        for name, expected in cases.items():
            bad = degradation.degrade(gps, name, 3)
            size = np.hypot(bad["x"] - gps["x"], bad["y"] - gps["y"])
            for time, value in expected.items():
                self.assertAlmostEqual(size[time], value, places=9, msg=name)
            np.testing.assert_array_equal(bad["outlier"], size > 1e-9)

    def test_noise_scaling(self):
        gps = sensor_sim.build_sensor_dataset("straight", 3)["gps"]
        bad = degradation.degrade(gps, "Noise x4", 3)
        ratio = (bad["x"] - gps["x_true"]) / (gps["x"] - gps["x_true"])
        np.testing.assert_allclose(ratio[20:40], 4.0)
        np.testing.assert_allclose(np.delete(ratio, range(20, 40)), 1.0)


class FinalEvaluation(unittest.TestCase):
    def test_reproduces_saved_run(self):
        """One dataset, rerun from scratch, must match the committed results."""
        rows, _ = final.run_dataset(("straight", final.FIRST_SEED))
        saved = {
            (r["scenario"], r["mode"]): r["rmse_m"]
            for r in degradation.read_csv(final.OUTPUT_DIR / "per_run_results.csv")
            if r["seed"] == final.FIRST_SEED
        }
        self.assertEqual(len(rows), len(saved))
        for row in rows:
            self.assertAlmostEqual(
                row["rmse_m"], saved[row["scenario"], row["mode"]], places=6)


@unittest.skipUnless((real_data.DATA_DIR / "nagoya").exists(),
                     "PPC dataset not downloaded")
class RealData(unittest.TestCase):
    def test_imu_axes(self):
        """Forward, left and up are positive, in SI units, with aligned clocks."""
        row = real_data.check_drive("nagoya/run3")
        for key in ("gyro_z_per_yaw_rate", "accel_x_per_forward",
                    "accel_x_per_pitch", "accel_y_per_left", "accel_y_per_roll"):
            self.assertAlmostEqual(row[key], 1.0, delta=0.03, msg=key)
        self.assertAlmostEqual(row["accel_z_at_rest"], 9.8, delta=0.05)
        self.assertEqual(row["clock_offset_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
