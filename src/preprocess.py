import numpy as np
from collections import Counter

# Parametri identici al notebook di preparazione dataset
N_JOINTS = 32
PELVIS_IDX = 0
MAX_GAP_S = 0.25
WINDOW_S = 2.0
STEP_S = 0.2
SAMPLE_HZ = 10
N_SAMPLES = int(round(WINDOW_S * SAMPLE_HZ))  # 20 campioni per finestra


def parse_keypoints_file(filepath: str):
    """
    Legge keypoints.txt, filtra il body_id dominante e rimuove frame corrotti.
    Adatta gli indici di colonna (ts, body_id, coords) al formato esatto del tuo parser.
    """
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().replace(",", " ").split()
            if len(parts) < 2 + N_JOINTS * 3:
                continue
            try:
                # Esempio layout standard: [timestamp_s, body_id, x0, y0, z0, ..., x31, y31, z31]
                ts = float(parts[0])
                body_id = int(float(parts[1]))
                coords = np.array(parts[2 : 2 + N_JOINTS * 3], dtype=np.float64).reshape(N_JOINTS, 3)
            except ValueError:
                continue

            # Scarta frame con NaN/Inf o con almeno un giunto a (0, 0, 0)
            if not np.all(np.isfinite(coords)):
                continue
            if np.any(np.all(coords == 0.0, axis=-1)):
                continue

            records.append((ts, body_id, coords))

    if not records:
        return np.empty((0,), dtype=np.float64), np.empty((0, N_JOINTS, 3), dtype=np.float32)

    # Selezione del body_id dominante sull'intera registrazione offline
    dominant_id = Counter(r[1] for r in records).most_common(1)[0][0]
    filtered = [(r[0], r[2]) for r in records if r[1] == dominant_id]

    # Ordinamento cronologico e rimozione di eventuali timestamp duplicati
    filtered.sort(key=lambda x: x[0])
    timestamps = []
    joints_list = []
    last_ts = -np.inf
    for ts, coords in filtered:
        if ts > last_ts:
            timestamps.append(ts)
            joints_list.append(coords)
            last_ts = ts

    timestamps = np.array(timestamps, dtype=np.float64)
    joints = np.array(joints_list, dtype=np.float32)

    # Centratura sul bacino (giunto 0)
    joints -= joints[:, PELVIS_IDX : PELVIS_IDX + 1, :]
    return timestamps, joints


def build_inference_windows(timestamps: np.ndarray, joints: np.ndarray):
    """
    Estrae finestre scorrevoli da 2.0 s con passo 0.2 s ricampionate a 10 Hz.
    Restituisce:
      - X: float32 di shape (num_windows, 20, 32, 3)
      - bounds: float64 di shape (num_windows, 2) con [t_start, t_end] di ogni finestra
    """
    if len(timestamps) < 2 or (timestamps[-1] - timestamps[0]) < WINDOW_S:
        return np.empty((0, N_SAMPLES, N_JOINTS, 3), dtype=np.float32), np.empty((0, 2), dtype=np.float64)

    flat_joints = joints.reshape(len(timestamps), N_JOINTS * 3)
    dt = 1.0 / SAMPLE_HZ

    windows = []
    bounds = []

    t_start = timestamps[0]
    t_max = timestamps[-1] - WINDOW_S

    while t_start <= t_max + 1e-9:
        t_end = t_start + WINDOW_S
        t_grid = t_start + np.arange(N_SAMPLES, dtype=np.float64) * dt

        # Individua i frame che coprono [t_start, t_grid[-1]] senza estrapolare
        i0 = np.searchsorted(timestamps, t_start, side="right") - 1
        i1 = np.searchsorted(timestamps, t_grid[-1], side="left") + 1

        if i0 >= 0 and i1 <= len(timestamps):
            local_t = timestamps[i0:i1]
            # Verifica assenza di buchi superiori a MAX_GAP_S (0.25 s)
            if len(local_t) >= 2 and np.max(np.diff(local_t)) <= MAX_GAP_S:
                local_vals = flat_joints[i0:i1]
                resampled = np.column_stack([
                    np.interp(t_grid, local_t, local_vals[:, ch])
                    for ch in range(N_JOINTS * 3)
                ])
                windows.append(resampled.reshape(N_SAMPLES, N_JOINTS, 3))
                bounds.append((t_start, t_end))

        t_start = round(t_start + STEP_S, 6)

    if not windows:
        return np.empty((0, N_SAMPLES, N_JOINTS, 3), dtype=np.float32), np.empty((0, 2), dtype=np.float64)

    return np.asarray(windows, dtype=np.float32), np.asarray(bounds, dtype=np.float64)