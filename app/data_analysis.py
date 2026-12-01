import asyncio
import queue
import struct
import threading
import time

import numpy as np
import pandas as pd
from bleak import BleakClient, BleakScanner
from scipy import integrate
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

G = 9.81
MAX_ORIENTATION_DRIFT_DEG = 1.0   # orientation counts as settled if its tilt changes less while still (seen: <=0.1° ok, 4° not)
# t = sensor time (s, from 0), t_host = perf_counter() when the sample arrived (sync with the camera),
# q* = orientation sensor -> earth, a* (m/s², WITH gravity) and g* (rad/s) in the sensor's own axes
IMU_COLUMNS = ["t", "t_host", "ts_us", "qw", "qx", "qy", "qz", "ax", "ay", "az", "gx", "gy", "gz"]
SAMPLE_FIELDS = ["t_host", "ts_us", "qw", "qx", "qy", "qz", "ax", "ay", "az", "gx", "gy", "gz"]

# BLE characteristics; command = type 1, start 1 / stop 0, payload mode 26 (quaternion + acc + gyro)
MEASUREMENT_CHAR = "15172001-4947-11e9-8646-d663bd873d93"
LONG_PAYLOAD_CHAR = "15172002-4947-11e9-8646-d663bd873d93"
START_MEASUREMENT = b"\x01\x01\x1a"
STOP_MEASUREMENT = b"\x01\x00\x1a"


def parse_measurement(data):
    # Little endian: uint32 timestamp (µs), quaternion w x y z, acc x y z (m/s²), gyro x y z (deg/s)
    ts_us, qw, qx, qy, qz, ax, ay, az, gx, gy, gz = struct.unpack_from("<I10f", data, 0)
    return ts_us, qw, qx, qy, qz, ax, ay, az, np.radians(gx), np.radians(gy), np.radians(gz)


MOVELLA_COMPANY_ID = 0x0886   # Bluetooth company ID


def scan_dots(timeout=5.0):
    async def scan():
        return await BleakScanner.discover(timeout=timeout, return_adv=True)

    found = []
    for device, adv in asyncio.run(scan()).values():
        if not (device.name and "dot" in device.name.lower()):
            continue
        # The MAC is not readable on macOS, but the DOT sends it byte-reversed in its advertisement
        raw = adv.manufacturer_data.get(MOVELLA_COMPANY_ID, b"")
        mac = ":".join(f"{b:02X}" for b in reversed(raw[:6])) if len(raw) >= 6 else "?"
        found.append({"address": device.address, "mac": mac, "rssi": adv.rssi})
    return sorted(found, key=lambda d: d["rssi"], reverse=True)


class DotStreamer:
    # Bluetooth (asyncio) runs in its own thread so the GUI never blocks; samples go to a queue
    def __init__(self, address):
        self.address = address
        self.samples = queue.Queue()
        self.connected = threading.Event()
        self.error = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._stop.clear()
        self.connected.clear()
        self.error = None
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def samples_so_far(self):
        rows = []
        while True:
            try:
                rows.append(self.samples.get_nowait())
            except queue.Empty:
                return rows

    async def _run(self):
        try:
            async with BleakClient(self.address) as client:
                def on_data(_, data):
                    self.samples.put((time.perf_counter(), *parse_measurement(data)))

                await client.start_notify(LONG_PAYLOAD_CHAR, on_data)
                await client.write_gatt_char(MEASUREMENT_CHAR, START_MEASUREMENT, response=True)
                self.connected.set()
                while not self._stop.is_set():
                    await asyncio.sleep(0.05)
                await client.write_gatt_char(MEASUREMENT_CHAR, STOP_MEASUREMENT, response=True)
                await client.stop_notify(LONG_PAYLOAD_CHAR)
        except Exception as e:
            self.error = str(e) or type(e).__name__


def samples_to_dataframe(rows):
    df = pd.DataFrame(list(rows), columns=SAMPLE_FIELDS)
    ts = df["ts_us"].to_numpy(np.int64)
    if len(ts):
        ts = ts + np.concatenate([[0], np.cumsum(np.diff(ts) < 0)]) * 2**32   # uint32 wraps every ~71 min
        df["ts_us"] = ts
        df["t"] = (ts - ts[0]) / 1e6   # sensor time [s], starts at 0
    else:
        df["t"] = pd.Series(dtype=float)
    return df[IMU_COLUMNS].astype(float)


def load_imu(path):
    # The only place that knows the IMU file format; add new formats here
    raw = pd.read_csv(path)
    missing = [c for c in IMU_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Unknown IMU file format in {path}. Missing columns: {missing}")
    return raw[IMU_COLUMNS].astype(float)


def save_imu(df, path):
    df[IMU_COLUMNS].to_csv(path, index=False)


def orientation(df):
    # DOT sends w, x, y, z; scipy wants x, y, z, w
    return Rotation.from_quat(df[["qx", "qy", "qz", "qw"]].to_numpy(float))


def orientation_drift(df, t_still):
    # Tilt change of the DOT orientation while the sled is still (right after switching on it may still settle)
    still = still_mask(df["t"].to_numpy(), t_still)
    if still.sum() < 2:
        return 0.0
    g = orientation(df[still]).inv().apply([0.0, 0.0, 1.0])   # gravity direction in sensor axes
    return float(np.degrees(np.arccos(np.clip(g[0] @ g[-1], -1.0, 1.0))))


def estimate_gravity(df, t_still):
    # |a| at rest as THIS sensor reads it (scale error, e.g. 9.61 instead of 9.81)
    still = still_mask(df["t"].to_numpy(), t_still)
    if not still.any():
        return G
    return float(np.linalg.norm(df.loc[still, ["ax", "ay", "az"]].to_numpy(float), axis=1).mean())


def gravity_free(df, g=G):
    # Gravity rotated into the sensor axes per sample, so it stays correct while the sled tilts
    a = df[["ax", "ay", "az"]].to_numpy(float)
    return a - orientation(df).inv().apply([0.0, 0.0, g])


def resample_uniform(df, fs, columns=("ax", "ay", "az")):
    # BLE timestamps jitter; filters and integration need a constant dt
    t = np.arange(df["t"].iloc[0], df["t"].iloc[-1], 1.0 / fs)
    values = np.column_stack([np.interp(t, df["t"], df[c]) for c in columns])
    return t, values


def lowpass(y, fs, fc, order=4):
    b, a = butter(order, fc / (fs / 2), btype="low")
    return filtfilt(b, a, y, axis=0)   # forward + backward: no time shift


def still_mask(t, t_still):
    return (t >= t_still[0]) & (t <= t_still[1])


def direction_of_motion(acc, t, t_still, k=6.0):
    # Forward axis = main direction (SVD) of the acceleration while moving, sign = net acceleration forward
    still = still_mask(t, t_still)
    moving = np.linalg.norm(acc, axis=1) > k * np.linalg.norm(acc[still].std(axis=0))
    if moving.sum() < 2:
        raise ValueError("No movement found in the IMU data.")
    # Not mean-centred (unlike the course notebook): centring removes a steady push and the
    # direction then follows the noise (tested: up to ~90° off)
    _, _, vt = np.linalg.svd(acc[moving], full_matrices=False)
    direction = vt[0]
    if (acc[moving] @ direction).sum() < 0:
        direction = -direction
    return direction


def detect_start(a, t, t_still, k=6.0):
    sigma = a[still_mask(t, t_still)].std()
    above = (np.abs(a) > k * sigma) & (t > t_still[1])
    return int(np.argmax(above)) if above.any() else None


def integrate_from(a, t, i0):
    # v = x = 0 before the start; any constant error in a grows as b·t in v and ½·b·t² in x (drift)
    v = np.zeros_like(a)
    x = np.zeros_like(a)
    v[i0:] = integrate.cumulative_trapezoid(a[i0:], t[i0:], initial=0.0)
    x[i0:] = integrate.cumulative_trapezoid(v[i0:], t[i0:], initial=0.0)
    return v, x


def analyse_start(df, fs=60.0, t_still=(0.3, 1.8), k=6.0, fc=15.0):
    # Returns (DataFrame t, lx, ly, lz, a_fwd, a_filt, v, x; info dict)
    drift = orientation_drift(df, t_still)
    if drift <= MAX_ORIENTATION_DRIFT_DEG:
        g = estimate_gravity(df, t_still)
        scaled = df.copy()
        scaled[["ax", "ay", "az"]] *= G / g   # sensor scale error, measured at rest
        lin = gravity_free(scaled, G)
        frame = "sensor axes, gravity removed with the DOT orientation"
    else:
        # Orientation still settling: not used, the still-window mean below removes gravity too
        g = None
        lin = df[["ax", "ay", "az"]].to_numpy(float)
        frame = (f"orientation not settled ({drift:.1f}° change while still), not used: "
                 "still-window mean removed (tilt assumed constant)")
    t, acc = resample_uniform(pd.DataFrame({"t": df["t"], "lx": lin[:, 0], "ly": lin[:, 1],
                                            "lz": lin[:, 2]}), fs, ("lx", "ly", "lz"))
    still = still_mask(t, t_still)
    if not still.any():
        raise ValueError(f"No samples in the still window {t_still} s.")
    acc = acc - acc[still].mean(axis=0)   # remaining accelerometer bias per axis

    direction = direction_of_motion(acc, t, t_still, k)
    a_fwd = acc @ direction
    a_filt = lowpass(a_fwd, fs, fc=min(fc, 0.4 * fs))
    i0 = detect_start(a_filt, t, t_still, k)
    if i0 is None:
        raise ValueError("No start detected: acceleration never leaves the noise of the still window.")
    v, x = integrate_from(a_filt, t, i0)

    result = pd.DataFrame({"t": t, "lx": acc[:, 0], "ly": acc[:, 1], "lz": acc[:, 2],
                           "a_fwd": a_fwd, "a_filt": a_filt, "v": v, "x": x})
    info = {
        "frame": frame,
        "g": g,                   # gravity measured by this sensor at rest (m/s²), None if the orientation was not used
        "orientation_drift_deg": drift,   # tilt change of the DOT orientation while still
        "scale": G / g if g else None,   # factor applied to the acceleration
        "direction": direction,   # forward unit vector in the frame above
        "t_start": float(t[i0]),
        "i_start": i0,
        "v_end": float(v[-1]),    # sled still again at the end -> should be ~0; the rest is drift
    }
    return result, info
