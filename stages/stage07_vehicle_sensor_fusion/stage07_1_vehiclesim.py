
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SENSOR FUSION LEARNING
# STAGE 7.1.2: PHYSICALLY CONSTRAINED VEHICLE SIMULATOR
# ============================================================

# -------------------- PARAMETERS ----------------------------

DT = 0.01
DURATION = 60.0
N = int(round(DURATION / DT)) + 1

TIME = np.arange(N) * DT

VEHICLE_RATE = 1.0 / DT

WHEELBASE = 2.7
INITIAL_SPEED = 5.0

MAX_STEERING = np.radians(25.0)
MAX_STEERING_RATE = np.radians(5.0)

MAX_ACCELERATION = 2.0
MAX_BRAKING = -3.0

MAX_LATERAL_ACCELERATION = 3.0

# -------------------- SMOOTH TRANSITION ----------------------

def smoothstep(t, start, end):

    if t <= start:
        return 0.0

    if t >= end:
        return 1.0

    u = (t - start) / (end - start)

    return 3.0 * u**2 - 2.0 * u**3


def smooth_transition(t, start, end, initial, final):

    s = smoothstep(t, start, end)

    return initial + (final - initial) * s


# -------------------- ACCELERATION PROFILE -------------------

def acceleration_profile(t):

    if t < 2:
        return smooth_transition(t, 0, 2, 0.0, 1.5)

    elif t < 8:
        return 1.5

    elif t < 10:
        return smooth_transition(t, 8, 10, 1.5, 0.0)

    elif t < 15:
        return 0.0

    elif t < 17:
        return smooth_transition(t, 15, 17, 0.0, -2.0)

    elif t < 20:
        return -2.0

    elif t < 22:
        return smooth_transition(t, 20, 22, -2.0, 0.0)

    return 0.0


# -------------------- DESIRED HEADING ------------------------

def desired_heading(t, manoeuvre):

    if manoeuvre != "lane_change":
        return 0.0

    if t < 10:
        return 0.0

    elif t < 12:
        return smooth_transition(
            t, 10, 12, 0.0, np.radians(5.0)
        )

    elif t < 15:
        return np.radians(5.0)

    elif t < 18:
        return smooth_transition(
            t, 15, 18, np.radians(5.0), 0.0
        )

    return 0.0


# -------------------- DESIRED YAW RATE -----------------------

def desired_yaw_rate(t, manoeuvre, heading, velocity):

    if manoeuvre == "straight":
        return 0.0

    if manoeuvre == "constant_turn":
        return 2.5 / max(velocity, 0.1)

    if manoeuvre == "s_curve":

        if t < 10:
            return 0.0

        elif t < 13:
            return smooth_transition(t, 10, 13, 0.0, 0.12)

        elif t < 20:
            return 0.12

        elif t < 26:
            return smooth_transition(t, 20, 26, 0.12, -0.12)

        elif t < 33:
            return -0.12

        elif t < 36:
            return smooth_transition(t, 33, 36, -0.12, 0.0)

        return 0.0

    if manoeuvre == "lane_change":

        target_heading = desired_heading(t, manoeuvre)

        heading_error = target_heading - heading

        # Heading feedback controller
        Kp = 1.5

        return Kp * heading_error

    raise ValueError(f"Unknown manoeuvre: {manoeuvre}")


# -------------------- VEHICLE SIMULATOR ----------------------

def simulate_vehicle(manoeuvre):

    x = np.zeros(N)
    y = np.zeros(N)

    velocity = np.zeros(N)
    heading = np.zeros(N)

    acceleration = np.zeros(N)
    steering = np.zeros(N)
    yaw_rate = np.zeros(N)

    lateral_acceleration = np.zeros(N)

    velocity[0] = INITIAL_SPEED

    # Persistent steering actuator state
    previous_delta = 0.0

    for k in range(N - 1):

        t = TIME[k] + DT / 2

        # ----------------------------------------------------
        # 1. LONGITUDINAL MOTION
        # ----------------------------------------------------

        a = acceleration_profile(t)

        a = np.clip(
            a,
            MAX_BRAKING,
            MAX_ACCELERATION
        )

        v_next = max(
            0.0,
            velocity[k] + a * DT
        )

        v_mid = (velocity[k] + v_next) / 2

        # ----------------------------------------------------
        # 2. DESIRED YAW RATE
        # ----------------------------------------------------

        omega_desired = desired_yaw_rate(
            t,
            manoeuvre,
            heading[k],
            v_mid
        )

        # ----------------------------------------------------
        # 3. LATERAL ACCELERATION LIMIT
        # ----------------------------------------------------

        maximum_yaw_rate = (
            MAX_LATERAL_ACCELERATION / max(v_mid, 0.1)
        )

        omega_target = np.clip(
            omega_desired,
            -maximum_yaw_rate,
            maximum_yaw_rate
        )

        # ----------------------------------------------------
        # 4. YAW RATE TO STEERING ANGLE
        # ----------------------------------------------------

        delta_target = np.arctan(
            WHEELBASE * omega_target / max(v_mid, 0.1)
        )

        delta_target = np.clip(
            delta_target,
            -MAX_STEERING,
            MAX_STEERING
        )

        # ----------------------------------------------------
        # 5. STEERING ACTUATOR RATE LIMIT
        # ----------------------------------------------------

        maximum_delta_change = (
            MAX_STEERING_RATE * DT
        )

        delta_change = np.clip(
            delta_target - previous_delta,
            -maximum_delta_change,
            maximum_delta_change
        )

        delta = previous_delta + delta_change

        # Update persistent actuator state
        previous_delta = delta

        # ----------------------------------------------------
        # 6. ACTUAL VEHICLE YAW RATE
        # ----------------------------------------------------

        omega = (
            v_mid / WHEELBASE
        ) * np.tan(delta)

        ay = v_mid * omega

        # ----------------------------------------------------
        # 7. MIDPOINT POSITION INTEGRATION
        # ----------------------------------------------------

        theta_mid = (
            heading[k] + omega * DT / 2
        )

        x[k + 1] = (
            x[k] + v_mid * np.cos(theta_mid) * DT
        )

        y[k + 1] = (
            y[k] + v_mid * np.sin(theta_mid) * DT
        )

        # ----------------------------------------------------
        # 8. UPDATE VEHICLE STATE
        # ----------------------------------------------------

        velocity[k + 1] = v_next

        heading[k + 1] = (
            heading[k] + omega * DT
        )

        # ----------------------------------------------------
        # 9. STORE SIGNALS
        # ----------------------------------------------------

        acceleration[k] = a
        steering[k] = delta
        yaw_rate[k] = omega
        lateral_acceleration[k] = ay

    # Final sample
    acceleration[-1] = acceleration[-2]
    steering[-1] = steering[-2]
    yaw_rate[-1] = yaw_rate[-2]
    lateral_acceleration[-1] = lateral_acceleration[-2]

    steering_rate = np.gradient(
        steering,
        DT
    )

    assert len(TIME) == 6001
    assert np.isclose(TIME[0], 0.0)
    assert np.isclose(TIME[-1], 60.0)
    assert np.allclose(np.diff(TIME), 0.01)


    return {
        "time": TIME,
        "x": x,
        "y": y,
        "velocity": velocity,
        "heading": heading,
        "acceleration": acceleration,
        "steering": steering,
        "steering_rate": steering_rate,
        "yaw_rate": yaw_rate,
        "lateral_acceleration": lateral_acceleration
    }


# -------------------- VALIDATION -----------------------------

def validate(data, manoeuvre):

    max_steering = np.max(
        np.abs(data["steering"])
    )

    max_steering_rate = np.max(
        np.abs(data["steering_rate"])
    )

    max_lateral_acceleration = np.max(
        np.abs(data["lateral_acceleration"])
    )

    final_heading = np.degrees(
        data["heading"][-1]
    )

    print(f"\n========== {manoeuvre.upper()} ==========")

    print(
        f"Maximum speed: "
        f"{np.max(data['velocity']):.2f} m/s"
    )

    print(
        f"Maximum steering: "
        f"{np.degrees(max_steering):.2f} degrees"
    )

    print(
        f"Maximum steering rate: "
        f"{np.degrees(max_steering_rate):.2f} degrees/s"
    )

    print(
        f"Maximum yaw rate: "
        f"{np.max(np.abs(data['yaw_rate'])):.3f} rad/s"
    )

    print(
        f"Maximum lateral acceleration: "
        f"{max_lateral_acceleration:.2f} m/s²"
    )

    print(
        f"Final heading: "
        f"{final_heading:.2f} degrees"
    )

    # Numerical validity
    assert np.all(np.isfinite(data["x"]))
    assert np.all(np.isfinite(data["y"]))
    assert np.all(np.isfinite(data["velocity"]))
    assert np.all(np.isfinite(data["heading"]))

    # Physical constraints
    assert np.all(data["velocity"] >= 0)

    assert max_steering <= MAX_STEERING + 1e-9

    assert max_steering_rate <= MAX_STEERING_RATE + 1e-6

    assert max_lateral_acceleration <= MAX_LATERAL_ACCELERATION + 1e-6

    if manoeuvre == "lane_change":

        assert abs(final_heading) < 0.5, (
            "Lane-change final heading exceeds tolerance."
        )

    print("Validation: PASSED")


# -------------------- PLOTTING -------------------------------

def plot_vehicle(data, manoeuvre):

    fig, axes = plt.subplots(
        4, 2,
        figsize=(15, 16)
    )

    fig.suptitle(
        f"Stage 7.1.2: {manoeuvre.replace('_', ' ').title()}",
        fontsize=15
    )

    axes[0, 0].plot(
        data["x"],
        data["y"]
    )

    axes[0, 0].set_title("Vehicle Trajectory")
    axes[0, 0].set_xlabel("X position (m)")
    axes[0, 0].set_ylabel("Y position (m)")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True)

    axes[0, 1].plot(
        data["time"],
        data["velocity"]
    )

    axes[0, 1].set_title("Velocity")
    axes[0, 1].set_ylabel("m/s")
    axes[0, 1].grid(True)

    axes[1, 0].plot(
        data["time"],
        data["acceleration"]
    )

    axes[1, 0].set_title("Longitudinal Acceleration")
    axes[1, 0].set_ylabel("m/s²")
    axes[1, 0].grid(True)

    axes[1, 1].plot(
        data["time"],
        np.degrees(data["steering"])
    )

    axes[1, 1].set_title("Steering Angle")
    axes[1, 1].set_ylabel("Degrees")
    axes[1, 1].grid(True)

    axes[2, 0].plot(
        data["time"],
        data["yaw_rate"]
    )

    axes[2, 0].set_title("Yaw Rate")
    axes[2, 0].set_ylabel("rad/s")
    axes[2, 0].grid(True)

    axes[2, 1].plot(
        data["time"],
        data["lateral_acceleration"]
    )

    axes[2, 1].set_title("Lateral Acceleration")
    axes[2, 1].set_ylabel("m/s²")
    axes[2, 1].grid(True)

    axes[3, 0].plot(
        data["time"],
        np.degrees(data["steering_rate"])
    )

    axes[3, 0].set_title("Steering Rate")
    axes[3, 0].set_ylabel("Degrees/s")
    axes[3, 0].set_xlabel("Time (s)")
    axes[3, 0].grid(True)

    axes[3, 1].plot(
        data["time"],
        np.degrees(data["heading"])
    )

    axes[3, 1].set_title("Vehicle Heading")
    axes[3, 1].set_ylabel("Degrees")
    axes[3, 1].set_xlabel("Time (s)")
    axes[3, 1].grid(True)

    plt.tight_layout()
    plt.show()


# -------------------- MAIN -----------------------------------

if __name__ == "__main__":

    manoeuvres = [
        "straight",
        "constant_turn",
        "s_curve",
        "lane_change"
    ]

    for manoeuvre in manoeuvres:

        data = simulate_vehicle(manoeuvre)

        validate(data, manoeuvre)

        plot_vehicle(data, manoeuvre)
