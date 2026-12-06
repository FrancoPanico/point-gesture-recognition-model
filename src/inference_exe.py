from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter

import numpy as np
import onnxruntime as ort

N_JOINTS = 32
PELVIS_IDX = 0
MAX_GAP_S = 0.25
WINDOW_S = 2.0
STEP_S = 0.2
SAMPLE_HZ = 10
N_SAMPLES = int(round(WINDOW_S * SAMPLE_HZ))  # 20
SMOOTH_K = 3


def resource_path(relative_path: str) -> str:
    """Risolve il percorso delle risorse sia da script Python che dentro l'exe PyInstaller."""
    base_path = getattr(sys, "_MEIPASS", os.path.abspath("."))
    return os.path.join(base_path, relative_path)


def parse_keypoints_file(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Legge un file keypoints*.txt con righe nel formato:
    [body_id, timestamp_s, x0, y0, z0, ..., x31, y31, z31] (coordinate in mm).
    Filtra il body_id dominante, rimuove frame corrotti e centra sul bacino.
    """
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().replace(",", " ").split()
            if len(parts) < 2 + N_JOINTS * 3:
                continue
            try:
                body_id = int(float(parts[0]))
                ts = float(parts[1])
                coords = np.array(
                    parts[2 : 2 + N_JOINTS * 3], dtype=np.float64
                ).reshape(N_JOINTS, 3)
            except ValueError:
                continue

            if not np.all(np.isfinite(coords)):
                continue
            if np.any(np.all(coords == 0.0, axis=-1)):
                continue

            records.append((ts, body_id, coords))

    if not records:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0, N_JOINTS, 3), dtype=np.float32),
        )

    dominant_id = Counter(r[1] for r in records).most_common(1)[0][0]
    filtered = [(r[0], r[2]) for r in records if r[1] == dominant_id]
    filtered.sort(key=lambda x: x[0])

    timestamps, joints_list = [], []
    last_ts = -np.inf
    for ts, coords in filtered:
        if ts > last_ts:
            timestamps.append(ts)
            joints_list.append(coords)
            last_ts = ts

    timestamps_arr = np.array(timestamps, dtype=np.float64)
    joints_arr = np.array(joints_list, dtype=np.float32)

    # Centratura spaziale sul bacino (giunto 0)
    joints_arr -= joints_arr[:, PELVIS_IDX : PELVIS_IDX + 1, :]
    return timestamps_arr, joints_arr


def build_windows(
    timestamps: np.ndarray, joints: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estrae finestre da 2.0 s con passo 0.2 s ricampionate a 10 Hz -> (N, 20, 32, 3)."""
    if len(timestamps) < 2 or (timestamps[-1] - timestamps[0]) < WINDOW_S:
        return (
            np.empty((0, N_SAMPLES, N_JOINTS, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.float64),
        )

    flat_joints = joints.reshape(len(timestamps), N_JOINTS * 3)
    dt = 1.0 / SAMPLE_HZ
    windows, bounds = [], []

    t_start = timestamps[0]
    t_max = timestamps[-1] - WINDOW_S

    while t_start <= t_max + 1e-9:
        t_end = t_start + WINDOW_S
        t_grid = t_start + np.arange(N_SAMPLES, dtype=np.float64) * dt

        i0 = np.searchsorted(timestamps, t_start, side="right") - 1
        i1 = np.searchsorted(timestamps, t_grid[-1], side="left") + 1

        if i0 >= 0 and i1 <= len(timestamps):
            local_t = timestamps[i0:i1]
            if len(local_t) >= 2 and np.max(np.diff(local_t)) <= MAX_GAP_S:
                local_vals = flat_joints[i0:i1]
                resampled = np.column_stack(
                    [
                        np.interp(t_grid, local_t, local_vals[:, ch])
                        for ch in range(N_JOINTS * 3)
                    ]
                )
                windows.append(resampled.reshape(N_SAMPLES, N_JOINTS, 3))
                bounds.append((t_start, t_end))

        t_start = round(t_start + STEP_S, 6)

    if not windows:
        return (
            np.empty((0, N_SAMPLES, N_JOINTS, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.float64),
        )

    return np.asarray(windows, dtype=np.float32), np.asarray(bounds, dtype=np.float64)


def extract_features_batch(X_3d: np.ndarray) -> np.ndarray:
    """Converte (N, 20, 32, 3) -> (N, 20, 192) [posizione + velocità inter-frame]."""
    N, T, J, C = X_3d.shape
    pos = X_3d.reshape(N, T, J * C)
    vel = np.diff(pos, axis=1, prepend=pos[:, :1, :])
    return np.concatenate([pos, vel], axis=-1)


def median_filter_1d_nearest(probs: np.ndarray, k: int = 3) -> np.ndarray:
    """Filtro mediano 1D puro-NumPy equivalente a scipy.ndimage.median_filter(..., mode='nearest')."""
    if k <= 1 or len(probs) < k:
        return probs
    pad = k // 2
    padded = np.pad(probs, (pad, pad), mode="edge")
    stacked = np.stack([padded[i : i + len(probs)] for i in range(k)], axis=0)
    return np.median(stacked, axis=0)


def _split_segment_on_valleys(
    probs: np.ndarray, s: int, e: int, min_drop: float, min_windows: int
) -> list[tuple[int, int]]:
    """Divide ricorsivamente un intervallo [s, e) nel minimo locale più profondo."""
    if (e - s) < 2 * min_windows:
        return [(s, e)]

    best_m = None
    best_val = np.inf

    for m in range(s + min_windows, e - min_windows):
        if probs[m] <= probs[m - 1] and probs[m] <= probs[m + 1]:
            left_peak = float(probs[s:m].max())
            right_peak = float(probs[m + 1 : e].max())
            drop = min(left_peak, right_peak) - float(probs[m])
            if drop >= min_drop and probs[m] < best_val:
                best_val = float(probs[m])
                best_m = m

    if best_m is None:
        return [(s, e)]

    return _split_segment_on_valleys(
        probs, s, best_m, min_drop, min_windows
    ) + _split_segment_on_valleys(probs, best_m + 1, e, min_drop, min_windows)


def extract_events(
    probs: np.ndarray,
    bounds: np.ndarray,
    tau: float = 0.40,
    min_drop: float = 0.03,
    min_windows: int = 2,
) -> list[dict[str, float | int]]:
    """Estrae gli intervalli di pointing, filtrando micro-picchi e separando gesti consecutivi."""
    pred = (probs >= tau).astype(int)
    padded = np.pad(pred, (1, 1))
    starts = np.where(np.diff(padded) == 1)[0]
    ends = np.where(np.diff(padded) == -1)[0]

    events = []
    for s, e in zip(starts, ends):
        if (e - s) < min_windows:
            continue
        for seg_s, seg_e in _split_segment_on_valleys(
            probs, int(s), int(e), min_drop, min_windows
        ):
            if (seg_e - seg_s) < min_windows:
                continue
            events.append(
                {
                    "window_start_s": float(bounds[seg_s, 0]),
                    "window_end_s": float(bounds[seg_e - 1, 1]),
                    "core_start_s": float(bounds[seg_s, 0] + 0.8),
                    "core_end_s": float(bounds[seg_e - 1, 0] + 1.2),
                    "max_prob": float(probs[seg_s:seg_e].max()),
                    "num_windows": int(seg_e - seg_s),
                }
            )
    return events


def run_inference(
    keypoints_path: str,
    output_csv: str,
    tau: float | None = 0.40,
    min_drop: float = 0.03,
    min_windows: int = 2,
) -> list[dict[str, float | int]]:
    params = np.load(resource_path("norm_params.npz"))
    mean = params["mean"]  # (1, 192)
    std = params["std"]    # (1, 192)
    active_tau = float(tau) if tau is not None else float(params["tau"])

    session = ort.InferenceSession(
        resource_path("pointing_model.onnx"),
        providers=["CPUExecutionProvider"],
    )

    timestamps, joints = parse_keypoints_file(keypoints_path)
    if len(joints) == 0:
        print("Nessun frame valido trovato nel file.")
        return []

    # Allinea automaticamente l'unità di misura (mm -> m) alle statistiche del training set
    if float(np.median(std[0, :96])) <= 10.0:
        joints = joints / 1000.0

    X_3d, bounds = build_windows(timestamps, joints)
    if len(X_3d) == 0:
        print("Nessuna finestra valida estratta dal file.")
        return []

    feats = extract_features_batch(X_3d)
    feats_norm = ((feats - mean[None, :, :]) / std[None, :, :]).astype(np.float32)

    logits = session.run(["logits"], {"features": feats_norm})[0]
    probs = 1.0 / (1.0 + np.exp(-logits))
    probs = median_filter_1d_nearest(probs, k=SMOOTH_K)

    events = extract_events(
        probs, bounds, tau=active_tau, min_drop=min_drop, min_windows=min_windows
    )

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "event_id",
                "core_start_s",
                "core_end_s",
                "window_start_s",
                "window_end_s",
                "max_prob",
                "num_windows",
            ],
        )
        writer.writeheader()
        for idx, ev in enumerate(events, start=1):
            writer.writerow({"event_id": idx, **ev})

    print(
        f"Finestre analizzate: {len(X_3d)} | Gesti rilevati: {len(events)} "
        f"(tau={active_tau:.2f}, min_drop={min_drop:.2f}) -> {output_csv}"
    )
    return events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rilevamento offline di gesti di pointing da file keypoints Kinect."
    )
    parser.add_argument(
        "keypoints_txt",
        type=str,
        nargs="?",
        default=None,
        help="Percorso al file keypoints.txt (se omesso apre la finestra di selezione file)",
    )
    parser.add_argument(
        "-o", "--output", type=str, default="predictions.csv", help="File CSV di output"
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.40,
        help="Soglia di probabilità (default: 0.40)",
    )
    parser.add_argument(
        "--min_drop",
        type=float,
        default=0.03,
        help="Calo minimo della valle per separare gesti consecutivi (default: 0.03)",
    )
    parser.add_argument(
        "--min_windows",
        type=int,
        default=2,
        help="Numero minimo di finestre consecutive per validare un evento (default: 2)",
    )
    args = parser.parse_args()

    interactive = args.keypoints_txt is None
    if interactive:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Seleziona il file keypoints.txt",
            filetypes=[("Keypoints text files", "*.txt"), ("All files", "*.*")],
        )
        root.destroy()
        if not selected:
            print("Nessun file selezionato. Uscita.")
            sys.exit(0)
        args.keypoints_txt = selected
        if args.output == "predictions.csv":
            args.output = os.path.join(os.path.dirname(selected), "predictions.csv")

    try:
        run_inference(
            args.keypoints_txt,
            args.output,
            tau=args.tau,
            min_drop=args.min_drop,
            min_windows=args.min_windows,
        )
    except Exception as exc:
        print(f"Errore durante l'elaborazione: {exc}")
    finally:
        if interactive:
            input("\nPremi Invio per chiudere...")