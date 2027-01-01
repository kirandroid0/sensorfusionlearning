"""
Position from raw satellite measurements (single point positioning).

A receiver measures a pseudorange to each satellite: the true distance plus its
own clock error, the satellite's clock error and atmospheric delay. Satellite
orbits and clocks come from the broadcast navigation message. With four or more
satellites, least squares gives position and receiver clock.

Uses the L1/E1 civil signal of GPS, QZSS (GPS-compatible, over Japan) and
Galileo. Follows the GPS interface specification IS-GPS-200 and RINEX 3.04.
"""

from datetime import datetime
import gzip
from math import atan2, cos, exp, floor, pi, sin, sqrt

import numpy as np

LIGHT_SPEED = 299_792_458.0
EARTH_ROTATION = 7.2921151467e-5   # rad/s
MU = {"G": 3.986005e14, "J": 3.986005e14, "E": 3.986004418e14}
SYSTEMS = "GJE"
WEEK = 604_800.0
GPS_EPOCH = datetime(1980, 1, 6)
MAX_EPHEMERIS_AGE = {"G": 7_200.0, "J": 7_200.0, "E": 14_400.0}  # s

# WGS84 ellipsoid.
SEMI_MAJOR = 6_378_137.0
ECCENTRICITY2 = 6.69437999014e-3

# Solver settings. Textbook values, not tuned against any reference.
MIN_ELEVATION = np.radians(15.0)
MIN_SIGNAL = 30.0                  # dB-Hz
MAX_HDOP = 10.0
FALSE_ALARM = 1e-3                 # For the test that the residuals make sense.

L1_WAVELENGTH = LIGHT_SPEED / 1_575.42e6  # m; the same for Galileo's E1
DOPPLER_SIGMA = 1.0 * L1_WAVELENGTH       # m/s at the zenith, for 1 Hz


# -------------------- COORDINATES --------------------

def geodetic(position):
    """Earth-centred position to latitude, longitude (rad) and height (m)."""
    x, y, z = position
    p = sqrt(x * x + y * y)
    lat = atan2(z, p * (1.0 - ECCENTRICITY2))
    for _ in range(5):
        n = SEMI_MAJOR / sqrt(1.0 - ECCENTRICITY2 * sin(lat) ** 2)
        lat = atan2(z + ECCENTRICITY2 * n * sin(lat), p)
    n = SEMI_MAJOR / sqrt(1.0 - ECCENTRICITY2 * sin(lat) ** 2)
    return lat, atan2(y, x), p * cos(lat) + z * sin(lat) - SEMI_MAJOR**2 / n


def earth_centred(lat, lon, height):
    """Inverse of geodetic()."""
    n = SEMI_MAJOR / sqrt(1.0 - ECCENTRICITY2 * sin(lat) ** 2)
    return np.array([
        (n + height) * cos(lat) * cos(lon), (n + height) * cos(lat) * sin(lon),
        (n * (1.0 - ECCENTRICITY2) + height) * sin(lat)])


def enu_rotation(lat, lon):
    """Rows are the east, north and up directions."""
    return np.array([
        [-sin(lon), cos(lon), 0.0],
        [-sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat)],
        [cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)],
    ])


# -------------------- RINEX FILES --------------------

def gps_seconds(fields):
    """Calendar fields to seconds since the GPS epoch."""
    year, month, day, hour, minute = (int(f) for f in fields[:5])
    whole = datetime(year, month, day, hour, minute) - GPS_EPOCH
    return whole.total_seconds() + float(fields[5])


def read_navigation(path):
    """Broadcast orbits per satellite, and the ionosphere coefficients."""
    def number(text):
        return float(text.replace("D", "E")) if text.strip() else 0.0

    ephemerides, ionosphere = {}, {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="ascii", errors="replace") as file:
        for line in file:
            if "IONOSPHERIC CORR" in line and line[:4] in ("GPSA", "GPSB"):
                ionosphere[line[3]] = [
                    number(line[5 + 12 * i:17 + 12 * i]) for i in range(4)]
            if "END OF HEADER" in line:
                break
        for line in file:
            system = line[0]
            if system == " ":
                continue  # Continuation of a system that is not used.
            if system not in SYSTEMS:
                continue
            v = [number(line[23 + 19 * i:42 + 19 * i]) for i in range(3)]
            for _ in range(7):
                row = next(file).rstrip("\n").ljust(80)
                v += [number(row[4 + 19 * i:23 + 19 * i]) for i in range(4)]
            # Galileo sends two message types; I/NAV matches the E1 signal.
            if system == "E" and not int(v[20]) & 0b101:
                continue
            if v[24] != 0:
                continue  # Marked unhealthy.
            ephemerides.setdefault(line[:3].replace(" ", "0"), []).append({
                "toc": gps_seconds(line[4:23].split()),
                "af": v[0:3],
                "crs": v[4], "delta_n": v[5], "m0": v[6],
                "cuc": v[7], "e": v[8], "cus": v[9], "sqrt_a": v[10],
                "toe": v[21] * WEEK + v[11], "toe_week_s": v[11],
                "cic": v[12], "omega0": v[13], "cis": v[14],
                "i0": v[15], "crc": v[16], "omega": v[17], "omega_dot": v[18],
                "i_dot": v[19],
                # Delay between the clock's reference signals and L1/E1.
                "group_delay": v[26] if system == "E" else v[25],
                "mu": MU[system],
            })
    return ephemerides, ionosphere


def read_observations(path, interval=1.0, tolerance=1e-4, field="C1C"):
    """
    Yield (time, {satellite: (pseudorange, signal strength)}) every `interval` s.

    Some receivers stamp their epochs a few milliseconds off; a larger tolerance
    accepts those. The time is always the receiver's own, never rounded, because
    a satellite moves about 4 m in a millisecond.

    With field="D1C" the Doppler shift (Hz) takes the place of the pseudorange.
    """
    columns = {}
    with open(path, encoding="ascii", errors="replace") as file:
        system = None
        types = {}
        for line in file:
            label = line[60:].strip()
            if label == "SYS / # / OBS TYPES":
                if line[0] != " ":
                    system = line[0]
                    types[system] = []
                types[system] += line[7:58].split()
            elif label == "END OF HEADER":
                break
        for system in SYSTEMS:
            if system in types:
                columns[system] = (3 + 16 * types[system].index(field),
                                   3 + 16 * types[system].index("S1C"))
        for line in file:
            if line[0] != ">":
                continue
            time = gps_seconds(line[1:29].split())
            count = int(line[32:35])
            # Flags above 1 mark events rather than measurements.
            wanted = (int(line[31]) <= 1
                      and abs(time - interval * round(time / interval)) < tolerance)
            satellites = {}
            for _ in range(count):
                row = next(file)
                if wanted and row[0] in columns:
                    code, strength = columns[row[0]]
                    pseudorange = row[code:code + 14].strip()
                    signal = row[strength:strength + 14].strip()
                    if pseudorange and signal:
                        satellites[row[:3].replace(" ", "0")] = (
                            float(pseudorange), float(signal))
            if wanted:
                yield time, satellites


# -------------------- SATELLITES --------------------

def pick_ephemeris(ephemerides, satellite, time):
    """The orbit message closest in time, or None if all are too old."""
    options = ephemerides.get(satellite)
    if not options:
        return None
    best = min(options, key=lambda eph: abs(time - eph["toe"]))
    age = abs(time - best["toe"])
    return best if age <= MAX_EPHEMERIS_AGE[satellite[0]] else None


def satellite_state(eph, time):
    """Position (Earth-fixed at `time`) and L1 clock error in seconds."""
    a = eph["sqrt_a"] ** 2
    e = eph["e"]
    tk = time - eph["toe"]
    mean = eph["m0"] + (sqrt(eph["mu"] / a**3) + eph["delta_n"]) * tk
    E = mean
    for _ in range(10):  # Kepler's equation, by Newton's method.
        step = (E - e * sin(E) - mean) / (1.0 - e * cos(E))
        E -= step
        if abs(step) < 1e-13:
            break

    phi = atan2(sqrt(1.0 - e * e) * sin(E), cos(E) - e) + eph["omega"]
    s2, c2 = sin(2.0 * phi), cos(2.0 * phi)
    u = phi + eph["cus"] * s2 + eph["cuc"] * c2
    r = a * (1.0 - e * cos(E)) + eph["crs"] * s2 + eph["crc"] * c2
    i = eph["i0"] + eph["i_dot"] * tk + eph["cis"] * s2 + eph["cic"] * c2
    node = (eph["omega0"] + (eph["omega_dot"] - EARTH_ROTATION) * tk
            - EARTH_ROTATION * eph["toe_week_s"])
    x, y = r * cos(u), r * sin(u)
    position = (x * cos(node) - y * cos(i) * sin(node),
                x * sin(node) + y * cos(i) * cos(node),
                y * sin(i))

    dt = time - eph["toc"]
    af0, af1, af2 = eph["af"]
    relativity = (-2.0 * sqrt(eph["mu"]) / LIGHT_SPEED**2
                  * e * eph["sqrt_a"] * sin(E))
    clock = af0 + af1 * dt + af2 * dt * dt + relativity - eph["group_delay"]
    return position, clock


# -------------------- ATMOSPHERE --------------------

def ionosphere_delay(coefficients, lat, lon, elevation, azimuth, time):
    """Klobuchar model: L1 delay in metres. Removes roughly half of it."""
    el = elevation / pi  # The model works in semicircles.
    psi = 0.0137 / (el + 0.11) - 0.022
    lat_i = min(0.416, max(-0.416, lat / pi + psi * cos(azimuth)))
    lon_i = lon / pi + psi * sin(azimuth) / cos(lat_i * pi)
    lat_m = lat_i + 0.064 * cos((lon_i - 1.617) * pi)
    local = (43_200.0 * lon_i + time) % 86_400.0
    amplitude = max(0.0, sum(
        a * lat_m**n for n, a in enumerate(coefficients["A"])))
    period = max(72_000.0, sum(
        b * lat_m**n for n, b in enumerate(coefficients["B"])))
    x = 2.0 * pi * (local - 50_400.0) / period
    slant = 1.0 + 16.0 * (0.53 - el) ** 3
    day = amplitude * (1.0 - x**2 / 2.0 + x**4 / 24.0) if abs(x) < 1.57 else 0.0
    return LIGHT_SPEED * slant * (5e-9 + day)


def troposphere_delay(lat, height, elevation):
    """Saastamoinen model with a standard atmosphere, in metres."""
    h = min(max(height, 0.0), 10_000.0)
    pressure = 1013.25 * (1.0 - 2.2557e-5 * h) ** 5.2568
    temperature = 288.15 - 6.5e-3 * h
    vapour = 6.108 * 0.7 * exp((17.15 * temperature - 4684.0)
                               / (temperature - 38.45))
    zenith = pi / 2.0 - elevation
    dry = 0.0022768 * pressure / (
        1.0 - 0.00266 * cos(2.0 * lat) - 0.00028 * h / 1000.0)
    wet = 0.002277 * (1255.0 / temperature + 0.05) * vapour
    return (dry + wet) / cos(zenith)


# -------------------- POSITION --------------------

def solve_position(time, observations, ephemerides, ionosphere, guess,
                   exclude=True):
    """
    Position from one epoch, or None if there are too few good satellites.

    `guess` only has to be within some tens of kilometres. With `exclude`, the
    satellite that fits worst is dropped until the rest agree; this catches
    signals that reached the antenna by reflection.
    """
    # Imported here, so that the ROS 2 node (Stage 9) runs without SciPy.
    from scipy.stats import chi2

    satellites, positions, ranges = [], [], []
    for satellite, (pseudorange, signal) in observations.items():
        eph = pick_ephemeris(ephemerides, satellite, time)
        if eph is None or signal < MIN_SIGNAL:
            continue
        # The pseudorange includes the receiver clock error, so this is the
        # true transmit time even if the receiver clock is off.
        sent = time - pseudorange / LIGHT_SPEED
        sent -= satellite_state(eph, sent)[1]
        position, clock = satellite_state(eph, sent)
        satellites.append(satellite)
        positions.append(position)
        ranges.append(pseudorange + LIGHT_SPEED * clock)
    if len(satellites) < 4:
        return None

    positions, ranges = np.array(positions), np.array(ranges)
    galileo = np.array([s[0] == "E" for s in satellites])
    usable = np.ones(len(satellites), dtype=bool)
    position = np.array(guess, dtype=float)
    clocks = np.zeros(2)  # Receiver clock, and Galileo's offset from GPS time.

    while True:
        for _ in range(10):
            lat, lon, height = geodetic(position)
            rotation = enu_rotation(lat, lon)
            # Earth turns while the signal travels.
            angle = EARTH_ROTATION * np.linalg.norm(
                positions - position, axis=1) / LIGHT_SPEED
            c, s = np.cos(angle), np.sin(angle)
            rotated = np.column_stack((
                c * positions[:, 0] + s * positions[:, 1],
                -s * positions[:, 0] + c * positions[:, 1], positions[:, 2]))
            line = rotated - position
            distance = np.linalg.norm(line, axis=1)
            line /= distance[:, None]
            east, north, up = rotation @ line.T
            elevation = np.arcsin(up)
            use = usable & (elevation > MIN_ELEVATION)
            has_offset = bool(np.any(use & galileo) and np.any(use & ~galileo))
            unknowns = 4 + has_offset
            if np.sum(use) < unknowns:
                return None

            safe = np.maximum(elevation, np.radians(5.0))
            azimuth = np.arctan2(east, north)
            delay = np.array([
                ionosphere_delay(ionosphere, lat, lon, el, az, time)
                + troposphere_delay(lat, height, el)
                for el, az in zip(safe, azimuth)])
            offset = clocks[0] + clocks[1] * galileo * has_offset
            residual = ranges - distance - delay - offset
            # 1 m for orbit and clock; 1 m at the zenith, growing towards the
            # horizon, for atmosphere, noise and reflections.
            sigma = np.sqrt(1.0 + 1.0 / np.sin(safe) ** 2)
            A = np.column_stack((-line, np.ones(len(ranges)), galileo))
            A = (A[:, :unknowns] / sigma[:, None])[use]
            b = (residual / sigma)[use]
            normal = A.T @ A
            if np.linalg.cond(normal) > 1e12:
                return None
            step = np.linalg.solve(normal, A.T @ b)
            position += step[:3]
            clocks[:unknowns - 3] += step[3:]
            if np.linalg.norm(step[:3]) < 1e-4:
                break

        covariance = np.linalg.inv(normal)
        fit = b - A @ step
        freedom = len(b) - unknowns
        consistent = (freedom < 1
                      or fit @ fit <= chi2.ppf(1.0 - FALSE_ALARM, freedom))
        # Finding the bad satellite needs at least two to spare.
        if consistent or not exclude or freedom < 2:
            break
        leverage = np.einsum("ij,jk,ik->i", A, covariance, A)
        score = np.abs(fit) / np.sqrt(np.maximum(1.0 - leverage, 1e-6))
        usable[np.flatnonzero(use)[np.argmax(score)]] = False

    # Dilution of precision uses geometry alone, without the weights.
    G = A * sigma[use][:, None]
    shape = np.linalg.inv(G.T @ G)[:3, :3]
    hdop = sqrt(np.trace((rotation @ shape @ rotation.T)[:2, :2]))
    if hdop > MAX_HDOP:
        return None
    return {
        "position": position,
        "covariance_enu": rotation @ covariance[:3, :3] @ rotation.T,
        "satellites": int(np.sum(use)),
        "excluded": int(np.sum(~usable)),
        "hdop": hdop,
        "consistent": bool(consistent),
    }


# -------------------- VELOCITY --------------------

def static_range(eph, time, position):
    """Distance to a receiver that does not move, minus the satellite's clock."""
    travel = 0.075
    for _ in range(3):
        (x, y, z), clock = satellite_state(eph, time - travel)
        angle = EARTH_ROTATION * travel
        line = np.array([cos(angle) * x + sin(angle) * y,
                         -sin(angle) * x + cos(angle) * y, z]) - position
        distance = np.linalg.norm(line)
        travel = distance / LIGHT_SPEED
    return distance - LIGHT_SPEED * clock, line / distance


def solve_velocity(time, observations, ephemerides, position, exclude=True):
    """
    Velocity from one epoch of Doppler shifts, or None without enough satellites.

    The Doppler shift tells how fast the distance to a satellite changes. What
    the satellite's own motion does not explain comes from the receiver: its
    velocity and the drift of its clock. `position` may be wrong by a few hundred
    metres, which changes the result by some centimetres per second. The worst
    satellite is dropped until the rest agree, as in solve_position().
    """
    from scipy.stats import chi2

    lines, rates = [], []
    rotation = enu_rotation(*geodetic(position)[:2])
    for satellite, (doppler, signal) in observations.items():
        eph = pick_ephemeris(ephemerides, satellite, time)
        if eph is None or signal < MIN_SIGNAL:
            continue
        line = static_range(eph, time, position)[1]
        if rotation[2] @ line <= sin(MIN_ELEVATION):
            continue
        expected = (static_range(eph, time + 0.5, position)[0]
                    - static_range(eph, time - 0.5, position)[0])
        lines.append(line)
        rates.append(-doppler * L1_WAVELENGTH - expected)
    if len(rates) < 4:
        return None

    lines, rates = np.array(lines) @ rotation.T, np.array(rates)
    sigma = DOPPLER_SIGMA * np.sqrt(0.5 * (1.0 + 1.0 / lines[:, 2] ** 2))
    A = np.column_stack((-lines, np.ones(len(rates)))) / sigma[:, None]
    b = rates / sigma
    use = np.ones(len(rates), dtype=bool)
    while True:
        normal = A[use].T @ A[use]
        if np.linalg.cond(normal) > 1e12:
            return None
        covariance = np.linalg.inv(normal)
        solution = covariance @ A[use].T @ b[use]
        fit = b[use] - A[use] @ solution
        freedom = int(np.sum(use)) - 4
        consistent = (freedom < 1
                      or fit @ fit <= chi2.ppf(1.0 - FALSE_ALARM, freedom))
        if consistent or not exclude or freedom < 2:
            break
        leverage = np.einsum("ij,jk,ik->i", A[use], covariance, A[use])
        score = np.abs(fit) / np.sqrt(np.maximum(1.0 - leverage, 1e-6))
        use[np.flatnonzero(use)[np.argmax(score)]] = False
    # As for positions: geometry alone, without the weights.
    G = A[use] * sigma[use][:, None]
    shape = np.linalg.inv(G.T @ G)
    if sqrt(shape[0, 0] + shape[1, 1]) > MAX_HDOP:
        return None
    return {
        "velocity_enu": solution[:3],
        "covariance_enu": covariance[:3, :3],
        "satellites": int(np.sum(use)),
        "excluded": int(np.sum(~use)),
        "consistent": bool(consistent),
    }
