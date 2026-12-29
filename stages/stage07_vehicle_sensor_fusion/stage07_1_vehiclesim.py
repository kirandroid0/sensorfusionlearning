"""
SENSOR FUSION LEARNING
STAGE 7.1: PHYSICALLY CONSTRAINED VEHICLE SIMULATOR

Kinematic bicycle model at 100 Hz for 60 s:
    dx/dt = v cos(heading),  dy/dt = v sin(heading)
    dv/dt = a,               dheading/dt = v / L * tan(steering)

Steering angle, steering rate, acceleration and lateral acceleration are all
limited, so every manoeuvre is one a real car could drive.
"""

from functools import lru_cache

import numpy as np

# -------------------- PARAMETERS --------------------

DT = 0.01
DURATION = 60.0
N = int(round(DURATION / DT)) + 1
TIME = np.arange(N) * DT

WHEELBASE = 2.7       # m
INITIAL_SPEED = 5.0   # m/s

MAX_STEERING = np.radians(25.0)
MAX_STEERING_RATE = np.radians(5.0)  # per second
MAX_ACCELERATION = 2.0
MAX_BRAKING = -3.0
MAX_LATERAL_ACCELERATION = 3.0

MANOEUVRES = ("straight", "constant_turn", "s_curve", "lane_change")


# -------------------- COMMAND PROFILES --------------------

def clamp(value, low, high):
    """Scalar clip; much faster than np.clip inside the time loop."""
    return min(max(value, low), high)


def smooth_transition(t, start, end, initial, final):
    """Cubic ease from initial to final with zero slope at both ends."""
    u = clamp((t - start) / (end - start), 0.0, 1.0)
    return initial + (final - initial) * (3.0 * u**2 - 2.0 * u**3)


def acceleration_profile(t):
    """Speed up until 10 s, cruise, brake from 15 s to 22 s, cruise."""
    if t < 2:
        return smooth_transition(t, 0, 2, 0.0, 1.5)
    if t < 8:
        return 1.5
    if t < 10:
        return smooth_transition(t, 8, 10, 1.5, 0.0)
    if t < 15:
        return 0.0
    if t < 17:
        return smooth_transition(t, 15, 17, 0.0, -2.0)
    if t < 20:
        return -2.0
    if t < 22:
        return smooth_transition(t, 20, 22, -2.0, 0.0)
    return 0.0


def lane_change_heading(t):
    """Steer 5 degrees towards the next lane, hold, then straighten."""
    if t < 15:
        return smooth_transition(t, 10, 12, 0.0, np.radians(5.0))
    return smooth_transition(t, 15, 18, np.radians(5.0), 0.0)


def s_curve_yaw_rate(t):
    """Left bend, then a mirrored right bend, then straight."""
    if t < 20:
        return smooth_transition(t, 10, 13, 0.0, 0.12)
    if t < 33:
        return smooth_transition(t, 20, 26, 0.12, -0.12)
    return smooth_transition(t, 33, 36, -0.12, 0.0)


def desired_yaw_rate(t, manoeuvre, heading, velocity):
    if manoeuvre == "straight":
        return 0.0
    if manoeuvre == "constant_turn":
        return 2.5 / max(velocity, 0.1)  # Holds 2.5 m/s^2 lateral acceleration.
    if manoeuvre == "s_curve":
        return s_curve_yaw_rate(t)
    if manoeuvre == "lane_change":
        return 1.5 * (lane_change_heading(t) - heading)  # Proportional control.
    raise ValueError(f"Unknown manoeuvre: {manoeuvre}")


# -------------------- VEHICLE SIMULATOR --------------------

@lru_cache(maxsize=None)
def simulate_vehicle(manoeuvre):
    """
    Ground truth for one manoeuvre.

    It has no random part, so it is computed once and reused by every seed.
    The arrays are read-only because all callers share them.
    """
    x, y, velocity, heading = np.zeros((4, N))
    acceleration, steering, yaw_rate, lateral_acceleration = np.zeros((4, N))
    velocity[0] = INITIAL_SPEED
    delta = 0.0  # Current steering angle, limited in how fast it can move.
    max_delta_change = MAX_STEERING_RATE * DT

    for k in range(N - 1):
        t = TIME[k] + DT / 2  # Midpoint of the step.

        # Longitudinal motion.
        a = clamp(acceleration_profile(t), MAX_BRAKING, MAX_ACCELERATION)
        v_next = max(0.0, velocity[k] + a * DT)
        v_mid = (velocity[k] + v_next) / 2
        v_safe = max(v_mid, 0.1)  # Avoids dividing by zero at standstill.

        # Wanted yaw rate, limited by grip, converted to a steering angle.
        max_yaw_rate = MAX_LATERAL_ACCELERATION / v_safe
        omega_target = clamp(
            desired_yaw_rate(t, manoeuvre, heading[k], v_mid),
            -max_yaw_rate, max_yaw_rate,
        )
        delta_target = clamp(
            np.arctan(WHEELBASE * omega_target / v_safe),
            -MAX_STEERING, MAX_STEERING,
        )
        delta = delta + clamp(
            delta_target - delta, -max_delta_change, max_delta_change
        )

        # What the car actually does with that steering angle.
        omega = (v_mid / WHEELBASE) * np.tan(delta)
        theta_mid = heading[k] + omega * DT / 2

        x[k + 1] = x[k] + v_mid * np.cos(theta_mid) * DT
        y[k + 1] = y[k] + v_mid * np.sin(theta_mid) * DT
        velocity[k + 1] = v_next
        heading[k + 1] = heading[k] + omega * DT

        # Signals at index k apply over the step from k to k + 1.
        acceleration[k] = a
        steering[k] = delta
        yaw_rate[k] = omega
        lateral_acceleration[k] = v_mid * omega

    for signal in (acceleration, steering, yaw_rate, lateral_acceleration):
        signal[-1] = signal[-2]

    data = {
        "time": TIME,
        "x": x,
        "y": y,
        "velocity": velocity,
        "heading": heading,
        "acceleration": acceleration,
        "steering": steering,
        "steering_rate": np.gradient(steering, DT),
        "yaw_rate": yaw_rate,
        "lateral_acceleration": lateral_acceleration,
    }
    for values in data.values():
        values.flags.writeable = False
    return data


# -------------------- VALIDATION --------------------

def validate(data, manoeuvre):
    """Print the extremes and check every physical limit."""
    peak = {key: np.max(np.abs(values)) for key, values in data.items()}
    final_heading = np.degrees(data["heading"][-1])

    print(f"\n========== {manoeuvre.upper()} ==========")
    print(f"Maximum speed: {peak['velocity']:.2f} m/s")
    print(f"Maximum steering: {np.degrees(peak['steering']):.2f} degrees")
    print(f"Maximum steering rate: "
          f"{np.degrees(peak['steering_rate']):.2f} degrees/s")
    print(f"Maximum yaw rate: {peak['yaw_rate']:.3f} rad/s")
    print(f"Maximum lateral acceleration: "
          f"{peak['lateral_acceleration']:.2f} m/s²")
    print(f"Final heading: {final_heading:.2f} degrees")

    assert all(np.all(np.isfinite(values)) for values in data.values())
    assert np.all(data["velocity"] >= 0)
    assert peak["steering"] <= MAX_STEERING + 1e-9
    assert peak["steering_rate"] <= MAX_STEERING_RATE + 1e-6
    assert peak["lateral_acceleration"] <= MAX_LATERAL_ACCELERATION + 1e-6
    if manoeuvre == "lane_change":
        assert abs(final_heading) < 0.5, "Car should end parallel to the road."
    print("Validation: PASSED")


# -------------------- PLOTTING --------------------

def plot_vehicle(data, manoeuvre):
    # Imported here so that filter runs do not pay for loading matplotlib.
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(15, 16), layout="constrained")
    fig.suptitle(f"Stage 7.1: {manoeuvre.replace('_', ' ').title()}")

    axes[0, 0].plot(data["x"], data["y"])
    axes[0, 0].set(title="Trajectory", xlabel="X (m)", ylabel="Y (m)")
    axes[0, 0].axis("equal")
    for ax, (key, title, unit, scale) in zip(axes.flat[1:], (
        ("velocity", "Velocity", "m/s", 1.0),
        ("acceleration", "Longitudinal acceleration", "m/s²", 1.0),
        ("steering", "Steering angle", "degrees", np.degrees(1.0)),
        ("yaw_rate", "Yaw rate", "rad/s", 1.0),
        ("lateral_acceleration", "Lateral acceleration", "m/s²", 1.0),
        ("steering_rate", "Steering rate", "degrees/s", np.degrees(1.0)),
        ("heading", "Heading", "degrees", np.degrees(1.0)),
    )):
        ax.plot(data["time"], data[key] * scale)
        ax.set(title=title, xlabel="Time (s)", ylabel=unit)
    for ax in axes.flat:
        ax.grid(True)


def main():
    import matplotlib.pyplot as plt

    for manoeuvre in MANOEUVRES:
        data = simulate_vehicle(manoeuvre)
        validate(data, manoeuvre)
        plot_vehicle(data, manoeuvre)
    plt.show()


if __name__ == "__main__":
    main()
