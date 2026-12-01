import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter

from video_analysis import valid_frames

FS = 60.0              # common sample rate for the sync, Hz
HIGHPASS_HZ = 0.2      # removes IMU drift / position trend, keeps the movement (~0.4 Hz and faster)
MAX_SHIFT_S = 0.5      # largest sync correction that is searched
PROMINENCE = 0.2       # a push peak must stand out by 20 % of the movement range (tested 0.15-0.3: same result)
MIN_GAP_S = 1.0        # at least this much time between two pushes
MIN_PUSH_ACC = 1.0     # m/s², IMU forward acceleration that counts as a push (pushes seen: 1.6-7 m/s²)
DEFAULT_DIRECTION = -1 # forward direction in the image assumed without IMU sync (-x, as in the labelled recordings)


def _highpass(y, fs=FS):
    b, a = butter(2, HIGHPASS_HZ / (fs / 2), btype="high")
    return filtfilt(b, a, y)   # forward + backward: no time shift


def _zscore(y):
    return (y - y.mean()) / y.std()


def refine_offset(video, imu_result):
    # Slide the IMU position (m) over the video position (px) to find the extra time shift.
    # High-pass removes the IMU drift, z-score removes the px vs m scale. Both image directions
    # are tried; the one with the higher r is forward (+1 = +x, -1 = -x).
    # Returns (shift_s, r_without_shift, r_best, direction); shift > 0 = IMU moves later.
    video = video[valid_frames(video)]
    t = np.arange(max(video.t.min(), imu_result.t.min()), min(video.t.max(), imu_result.t.max()), 1 / FS)
    v = _zscore(_highpass(np.interp(t, video.t, video.x)))
    i = _zscore(_highpass(np.interp(t, imu_result.t, imu_result.x)))
    n = int(MAX_SHIFT_S * FS)
    shifts = np.arange(-n, n + 1)
    best = None
    for direction in (1, -1):
        r = np.array([np.corrcoef(direction * v[n:-n], np.roll(i, s)[n:-n])[0, 1] for s in shifts])   # ends cut: np.roll wraps
        k = int(np.argmax(r))
        if best is None or r[k] > best[2]:
            best = (shifts[k] / FS, float(r[n]), float(r[k]), direction)
    return best


def detect_pushes(t, x):
    # Movement range from the 5th-95th percentile, so single tracking jumps do not set the scale
    ok = ~np.isnan(x)
    t, x = np.asarray(t)[ok], np.asarray(x)[ok]
    if len(t) < 10:
        return np.array([])
    fps = (len(t) - 1) / (t[-1] - t[0])
    x_smooth = savgol_filter(x, 9, 2)   # ~0.3 s at 30 fps: removes pixel jitter, keeps the peaks
    span = np.percentile(x_smooth, 95) - np.percentile(x_smooth, 5)
    peaks, _ = find_peaks(x_smooth, prominence=PROMINENCE * span, distance=max(1, int(MIN_GAP_S * fps)))
    return t[peaks]


def stroke_end(t, x_forward, t_push, max_len_s=1.5):
    # Furthest forward position within max_len_s after the push.
    # None if the video ends (sled left the frame) while the sled is still moving forward.
    after = (t > t_push) & (t <= t_push + max_len_s)
    if not after.any():
        return None
    i = np.argmax(x_forward[after])
    if t[after][i] == t[-1] and t[-1] < t_push + max_len_s:
        return None
    return float(t[after][i])


def find_pushes(video, imu_result=None, direction=DEFAULT_DIRECTION):
    # A push starts at the BACK turning point of x (sled stops at the back, forward acceleration peaks).
    # Per push: t_video = turning point; t = IMU acceleration peak near it (else t_video);
    # imu_ok = IMU peak >= MIN_PUSH_ACC (None without IMU); t_end = end of the forward stroke;
    # speed = max forward IMU speed during the stroke (NaN without IMU);
    # rel = speed in % of the strongest push confirmed by the IMU.
    video = video.dropna(subset=["x"])   # detect on all tracked frames, then drop peaks on invalid frames
    t_video = video.t.to_numpy()
    x_forward = direction * video.x.to_numpy()   # grows when the sled moves forward
    x_smooth = savgol_filter(x_forward, 9, 2)
    if imu_result is not None:
        t_imu = imu_result.t.to_numpy()
        a_imu = imu_result.a_filt.to_numpy()
        speed_imu = _highpass(imu_result.v.to_numpy(), fs=1 / np.median(np.diff(t_imu)))

    pushes = []
    valid = valid_frames(video).to_numpy()
    for t_turn in detect_pushes(t_video, -x_forward):   # peaks of -x_forward = back turning points
        if not valid[np.argmin(np.abs(t_video - t_turn))]:
            continue   # peak on a frame with broken tracking (marker lost / other object): not a push
        p = {"t_video": float(t_turn), "t": float(t_turn), "imu_ok": None, "speed": np.nan,
             "t_end": stroke_end(t_video, x_smooth, t_turn)}
        end = p["t_end"] if p["t_end"] is not None else t_turn + 1.5
        if imu_result is not None:
            near = (t_imu >= t_turn - 0.3) & (t_imu <= t_turn + 0.5)
            if near.any():
                k = np.argmax(a_imu[near])
                p["t"] = float(t_imu[near][k])
                p["imu_ok"] = bool(a_imu[near][k] >= MIN_PUSH_ACC)
            else:
                p["imu_ok"] = False
            stroke = (t_imu >= p["t"]) & (t_imu <= end)
            if stroke.any():
                p["speed"] = float(speed_imu[stroke].max())
        pushes.append(p)

    reference = [p["speed"] for p in pushes if p["imu_ok"] is not False and np.isfinite(p["speed"])]
    best = max(reference) if reference else np.nan
    for p in pushes:
        p["rel"] = 100 * p["speed"] / best if best > 0 else np.nan
    return pushes
