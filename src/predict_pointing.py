import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
import torch
import torch.nn as nn


WINDOW_FRAMES = 20   # 2.0 s a 10 Hz
STEP_FRAMES = 2      # 0.2 s a 10 Hz
TARGET_FPS = 10.0


def resource_path(relative_path: str) -> Path:
    """Risolve il percorso sia in esecuzione normale sia dentro l'eseguibile PyInstaller."""
    base_path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base_path / relative_path


class PointingCNNBiGRU(nn.Module):
    def __init__(self, in_features: int = 192, hidden_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, 64),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        center_feat = h[:, 8:12, :].mean(dim=1)
        global_feat = h.mean(dim=1)
        return self.head(torch.cat([center_feat, global_feat], dim=-1)).squeeze(-1)


def extract_features_batch(X_3d: np.ndarray) -> np.ndarray:
    """Converte (N, 20, 32, 3) -> (N, 20, 192) [posizioni 3D + velocità inter-frame]."""
    N, T, J, C = X_3d.shape
    pos = X_3d.reshape(N, T, J * C)
    vel = np.diff(pos, axis=1, prepend=pos[:, :1, :])
    return np.concatenate([pos, vel], axis=-1)


def center_on_pelvis(seq_3d: np.ndarray) -> np.ndarray:
    """Centra lo scheletro (T, 32, 3) sul giunto 0 (PELVIS) se non già centrato."""
    pelvis = seq_3d[:, 0:1, :]
    if np.nanmean(np.abs(pelvis)) > 1e-3:
        seq_3d = seq_3d - pelvis
    return seq_3d


def resample_sequence(seq_3d: np.ndarray, timestamps: np.ndarray, target_fps: float = TARGET_FPS):
    """Ricampiona una sequenza irregolare o ad altra frequenza a 10 Hz uniformi."""
    t_start, t_end = float(timestamps[0]), float(timestamps[-1])
    duration = t_end - t_start
    if duration < (WINDOW_FRAMES / target_fps):
        raise ValueError(f"Registrazione troppo corta ({duration:.2f} s < 2.0 s).")

    n_target = int(np.floor(duration * target_fps)) + 1
    t_uniform = t_start + np.arange(n_target) / target_fps
    flat = seq_3d.reshape(len(timestamps), -1)

    # Rimuove eventuali timestamp duplicati
    uniq_t, uniq_idx = np.unique(timestamps, return_index=True)
    flat = flat[uniq_idx]

    interp_fn = interp1d(uniq_t, flat, axis=0, kind="linear", fill_value="extrapolate")
    resampled = interp_fn(t_uniform).reshape(n_target, 32, 3).astype(np.float32)
    return resampled, t_uniform


def sequence_to_windows(seq_3d: np.ndarray, timestamps: np.ndarray | None = None, fps: float = TARGET_FPS):
    """Trasforma una sequenza continua (T, 32, 3) in finestre (N, 20, 32, 3) e timestamp centrali."""
    # Interpola eventuali NaN lungo il tempo
    if np.isnan(seq_3d).any():
        df_tmp = pd.DataFrame(seq_3d.reshape(len(seq_3d), -1))
        seq_3d = df_tmp.interpolate(method="linear", limit_direction="both").to_numpy().reshape(seq_3d.shape)

    seq_3d = center_on_pelvis(seq_3d.astype(np.float32))

    if timestamps is not None:
        # Converte da millisecondi/microsecondi a secondi se necessario
        ts = np.asarray(timestamps, dtype=np.float64)
        if np.median(np.diff(ts)) > 10.0:
            ts = ts / 1000.0
        seq_10hz, t_uniform = resample_sequence(seq_3d, ts, TARGET_FPS)
    else:
        t_raw = np.arange(len(seq_3d), dtype=np.float64) / fps
        if abs(fps - TARGET_FPS) > 1e-2:
            seq_10hz, t_uniform = resample_sequence(seq_3d, t_raw, TARGET_FPS)
        else:
            seq_10hz, t_uniform = seq_3d, t_raw

    T = len(seq_10hz)
    if T < WINDOW_FRAMES:
        raise ValueError(f"Numero di frame insufficiente dopo ricampionamento ({T} < {WINDOW_FRAMES}).")

    starts = np.arange(0, T - WINDOW_FRAMES + 1, STEP_FRAMES)
    X_win = np.stack([seq_10hz[s : s + WINDOW_FRAMES] for s in starts], axis=0)
    # Il modello è addestrato sull'etichetta al centro della finestra (offset +1.0 s)
    center_times = t_uniform[starts + WINDOW_FRAMES // 2]
    return X_win, center_times


def load_keypoint_file(file_path: Path, default_fps: float = TARGET_FPS):
    """Carica un file di keypoint (.npz, .npy, .csv) e restituisce (X_win, center_times, rec_id)."""
    ext = file_path.suffix.lower()
    rec_id = file_path.stem

    if ext == ".npz":
        d = np.load(file_path, allow_pickle=True)
        if "recording_id" in d:
            rec_id = str(d["recording_id"].item())

        # Caso 1: file già finestrato (N, 20, 32, 3)
        if "X" in d and d["X"].ndim == 4 and d["X"].shape[1:] == (WINDOW_FRAMES, 32, 3):
            X_win = d["X"].astype(np.float32)
            if "window_times" in d:
                center_times = d["window_times"].astype(np.float64)
            elif "timestamps" in d and len(d["timestamps"]) == len(X_win):
                center_times = d["timestamps"].astype(np.float64)
            else:
                # Centro finestra a 1.0 s + step 0.2 s
                center_times = 1.0 + np.arange(len(X_win)) * (STEP_FRAMES / TARGET_FPS)
            return X_win, center_times, rec_id

        # Caso 2: sequenza continua salvata in .npz
        for key in ["keypoints", "joints", "skeleton", "X", "data"]:
            if key in d:
                arr = d[key].astype(np.float32)
                break
        else:
            raise KeyError(f"Chiave keypoint non riconosciuta in {file_path.name}: {list(d.keys())}")

        if arr.ndim == 2 and arr.shape[1] == 96:
            arr = arr.reshape(-1, 32, 3)
        ts = d["timestamps"] if "timestamps" in d else None
        fps = float(d["fps"].item()) if "fps" in d else default_fps
        X_win, center_times = sequence_to_windows(arr, timestamps=ts, fps=fps)
        return X_win, center_times, rec_id

    if ext == ".npy":
        arr = np.load(file_path).astype(np.float32)
        if arr.ndim == 4 and arr.shape[1:] == (WINDOW_FRAMES, 32, 3):
            center_times = 1.0 + np.arange(len(arr)) * (STEP_FRAMES / TARGET_FPS)
            return arr, center_times, rec_id
        if arr.ndim == 2 and arr.shape[1] == 96:
            arr = arr.reshape(-1, 32, 3)
        X_win, center_times = sequence_to_windows(arr, timestamps=None, fps=default_fps)
        return X_win, center_times, rec_id

    if ext == ".csv":
        df = pd.read_csv(file_path)
        num_df = df.select_dtypes(include=[np.number])
        ts = None
        time_cols = [c for c in num_df.columns if "time" in c.lower() or c.lower() in {"t", "ts", "timestamp"}]
        if time_cols:
            ts = num_df[time_cols[0]].to_numpy(dtype=np.float64)
            coord_df = num_df.drop(columns=time_cols)
        else:
            coord_df = num_df

        # Prende le 96 colonne coordinate (32 giunti x 3)
        if coord_df.shape[1] < 96:
            raise ValueError(f"{file_path.name}: attese almeno 96 colonne coordinate, trovate {coord_df.shape[1]}.")
        coords = coord_df.iloc[:, -96:].to_numpy(dtype=np.float32).reshape(-1, 32, 3)
        X_win, center_times = sequence_to_windows(coords, timestamps=ts, fps=default_fps)
        return X_win, center_times, rec_id

    raise ValueError(f"Formato file non supportato: {ext}")


def extract_pointing_events(probs: np.ndarray, center_times: np.ndarray, tau: float):
    """Estrae gli intervalli temporali continui con prob >= tau."""
    binary = (probs >= tau).astype(int)
    padded = np.pad(binary, (1, 1))
    starts = np.where(np.diff(padded) == 1)[0]
    ends = np.where(np.diff(padded) == -1)[0] - 1

    half_step = 0.5 * (STEP_FRAMES / TARGET_FPS)  # 0.10 s
    events = []
    for s, e in zip(starts, ends):
        t_start = max(0.0, float(center_times[s]) - half_step)
        t_end = float(center_times[e]) + half_step
        max_conf = float(probs[s : e + 1].max())
        events.append((t_start, t_end, t_end - t_start, max_conf))
    return events


def format_mmss(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:05.2f}"


@torch.no_grad()
def run_inference(input_paths: list[Path], output_txt: Path, model_path: Path, tau_override: float | None, fps: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    mean = ckpt["mean"]
    std = ckpt["std"]
    tau = float(tau_override) if tau_override is not None else float(ckpt.get("tau", 0.50))

    model = PointingCNNBiGRU(in_features=192).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    lines = [
        "====================================================================",
        "  PW2 POINTING GESTURE DETECTION REPORT (1D-CNN + BiGRU v3)",
        f"  Decision Threshold (tau): {tau:.2f} | Median Filter: k=3 | Device: {device}",
        "====================================================================\n",
    ]

    total_events = 0
    for fpath in input_paths:
        try:
            X_win, center_times, rec_id = load_keypoint_file(fpath, default_fps=fps)
            feats = (extract_features_batch(X_win) - mean[None, :, :]) / std[None, :, :]
            x_tensor = torch.from_numpy(feats.astype(np.float32)).to(device)
            probs = torch.sigmoid(model(x_tensor)).cpu().numpy()
            if len(probs) >= 3:
                probs = median_filter(probs, size=3, mode="nearest")

            events = extract_pointing_events(probs, center_times, tau)
            total_events += len(events)

            lines.append(f"File: {fpath.name} (Recording ID: {rec_id})")
            lines.append(f"Detected Pointing Gestures: {len(events)}")
            if not events:
                lines.append("  -> Nessun gesto di pointing rilevato.\n")
            else:
                lines.append("  #   | Start (s) | End (s)   | Timecode (mm:ss)    | Duration | Max Prob")
                lines.append("  ----+-----------+-----------+---------------------+----------+---------")
                for idx, (ts_s, ts_e, dur, conf) in enumerate(events, start=1):
                    tc = f"{format_mmss(ts_s)} -> {format_mmss(ts_e)}"
                    lines.append(
                        f"  {idx:<3d} | {ts_s:9.2f} | {ts_e:9.2f} | {tc:<19s} | {dur:6.2f} s | {conf:8.3f}"
                    )
                lines.append("")
        except Exception as exc:
            lines.append(f"File: {fpath.name} -> ERRORE: {exc}\n")

    lines.append("====================================================================")
    lines.append(f"TOTAL FILES PROCESSED: {len(input_paths)} | TOTAL POINTING EVENTS: {total_events}")
    lines.append("====================================================================")

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport salvato correttamente in: {output_txt.resolve()}")


def select_files_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(
        title="Seleziona uno o più file di keypoint (.npz, .npy, .csv)",
        filetypes=[("Keypoint files", "*.npz *.npy *.csv"), ("All files", "*.*")],
    )
    if not files:
        return None, None
    out_file = filedialog.asksaveasfilename(
        title="Salva file risultati (.txt)",
        defaultextension=".txt",
        initialfile="pointing_results.txt",
        filetypes=[("Text files", "*.txt")],
    )
    if not out_file:
        messagebox.showinfo("Operazione annullata", "Nessun file di output selezionato.")
        return None, None
    return [Path(f) for f in files], Path(out_file)


def main():
    parser = argparse.ArgumentParser(description="Rilevamento gesti di pointing da file di keypoint.")
    parser.add_argument("inputs", nargs="*", help="File o cartella contenente file .npz / .npy / .csv")
    parser.add_argument("-o", "--output", type=str, default="pointing_results.txt", help="Percorso del file .txt di output")
    parser.add_argument("-m", "--model", type=str, default=None, help="Percorso opzionale a best_model_v3.pt")
    parser.add_argument("--tau", type=float, default=None, help="Soglia personalizzata (default: quella salvata nel modello)")
    parser.add_argument("--fps", type=float, default=TARGET_FPS, help="Frequenza di campionamento per file grezzi senza timestamp (default: 10 Hz)")
    args = parser.parse_args()

    default_model = resource_path("best_model_v3.pt")
    model_path = Path(args.model) if args.model else default_model
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint modello non trovato: {model_path}")

    if not args.inputs:
        input_paths, output_txt = select_files_gui()
        if not input_paths:
            return
    else:
        input_paths = []
        for item in args.inputs:
            p = Path(item)
            if p.is_dir():
                for ext in ("*.npz", "*.npy", "*.csv"):
                    input_paths.extend(sorted(p.glob(ext)))
            elif p.is_file():
                input_paths.append(p)
        if not input_paths:
            raise FileNotFoundError("Nessun file .npz, .npy o .csv trovato nei percorsi specificati.")
        output_txt = Path(args.output)

    run_inference(input_paths, output_txt, model_path, args.tau, args.fps)


if __name__ == "__main__":
    main()