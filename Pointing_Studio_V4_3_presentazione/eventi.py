"""Gestione temporale, registro CSV e riepilogo degli eventi."""

from collections import deque
from datetime import datetime
import csv
import json
from pathlib import Path
from annotazioni import Annotazioni
from configurazione import (
    GESTI_ATTIVI,
    MIN_DURATA_RIEPILOGO,
)


# ------------------------- Tempo, eventi, CSV -----------------------------
def fmt_video(t):
    m = int(t // 60)
    return f"{m:02d}:{t - 60 * m:04.1f}"


def fmt_breve(t):
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def fmt_orologio(t):
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


class Eventi:
    def __init__(self, nome_csv, fmt, offset=0.0, sincronizzazione=None):
        self.fmt = fmt
        self.offset = offset
        self.sincronizzazione = sincronizzazione
        txt = Path(nome_csv).with_suffix(".txt") if nome_csv else None
        self.annotazioni = Annotazioni(txt, offset)
        self.recenti = deque(maxlen=5)
        self.segmenti = []   # (gesto, mano, t_inizio, t_fine, direzione, bersaglio)
        self.file = None
        self.writer = None
        self.file_diag = None
        self.writer_diag = None
        if nome_csv:
            self.file = open(nome_csv, "w", newline="", encoding="utf-8")
            self.writer = csv.writer(self.file)
            self.writer.writerow(["tempo", "mano", "evento", "gesto", "durata_s",
                                  "direzione", "braccio_teso", "bersaglio",
                                  "tempo_analisi_s", "timestamp_unix"])
            if sincronizzazione is not None:
                meta = Path(nome_csv).with_name(Path(nome_csv).stem + "_sincronizzazione.json")
                meta.write_text(json.dumps(sincronizzazione, ensure_ascii=False, indent=2), encoding="utf-8")
            diag = Path(nome_csv).with_name(Path(nome_csv).stem + "_diagnostica.csv")
            self.file_diag = open(diag, "w", newline="", encoding="utf-8")
            campi = ["frame", "tempo_analisi_s", "timestamp_unix", "persona_id", "mano",
                     "stato_pose", "vis_spalla", "vis_gomito", "vis_polso", "esito_ritaglio",
                     "mani_roi", "esito_roi", "origine_mano", "angolo_stacco", "angolo_z",
                     "indice_esteso", "altre_estese", "gesto_geometrico", "gesto_dopo_poster",
                     "gesto_stabile", "pose_xyz", "mano_xyz", "angoli_dita_3d",
                     "indice_esteso_2d", "altre_estese_2d",
                     "gomito_3d", "sollevamento_2d", "sollevamento_3d", "stacco_3d",
                     "reach_3d", "polso_basso", "profondita_3d", "stacco_legacy",
                     "braccio_compatibile", "motivo_braccio", "esito_visibilita", "recupero_geometrico"]
            self.writer_diag = csv.DictWriter(self.file_diag, fieldnames=campi)
            self.writer_diag.writeheader()
            print(f"Registro CSV: {nome_csv}")

    def diagnostica_frame(self, frame, t, persona, dati, grezzi, stabili):
        if self.writer_diag is None:
            return
        unix = t + self.offset if self.offset or self.fmt is fmt_orologio else None
        for mano in ("Sinistra", "Destra"):
            r = dict(dati.get(mano, {"stato_pose": "soggetto_assente", "origine_mano": "nessuna"}))
            for k in ("pose_xyz", "mano_xyz", "angoli_dita_3d"):
                if k in r:
                    r[k] = json.dumps(r[k], separators=(",", ":"))
            r.update(frame=frame, tempo_analisi_s=f"{t:.9f}",
                     timestamp_unix=f"{unix:.9f}" if unix is not None else "",
                     persona_id=persona, mano=mano,
                     gesto_dopo_poster=grezzi.get(mano,"nessun_record"),
                     gesto_stabile=stabili.get(mano,"nessun_record"))
            self.writer_diag.writerow(r)
        self.file_diag.flush()

    def _scrivi(self, *riga, t):
        if self.writer:
            unix = t + self.offset if self.offset or self.fmt is fmt_orologio else None
            self.writer.writerow([*riga, f"{t:.9f}", f"{unix:.9f}" if unix is not None else ""])
            self.file.flush()

    def cambia(self, mano, stato, nuovo, t, direz="", braccio=False, bersaglio="", interrotto=False):
        """Chiude l'evento precedente e apre quello nuovo (nuovo=None: solo chiusura)."""
        ts = self.fmt(t)
        if stato["gesto"] is not None:
            durata = t - stato["inizio"]
            b_old = stato.get("bersaglio", "")
            nome_old = stato["gesto"] + (f" verso {b_old}" if b_old else "")
            print(f"[{ts}] Mano {mano}: fine {nome_old} ({durata:.1f} s)")
            self._scrivi(ts, mano, "fine", stato["gesto"], f"{durata:.2f}", "", "", b_old, t=t)
            self.recenti.append(f"{ts}  {mano} · fine {nome_old.lower()} ({durata:.1f} s)")
            self.annotazioni.registra_segmento(stato["gesto"], mano, stato["inizio"], t, interrotto)
            self.segmenti.append((stato["gesto"], mano, stato["inizio"], t,
                                  stato.get("direz", ""), b_old))
        if nuovo is not None:
            if bersaglio:
                extra = f" verso {bersaglio} ({direz})" if direz else f" verso {bersaglio}"
            else:
                extra = f" verso {direz}" if direz else ""
            print(f"[{ts}] Mano {mano}: inizio {nuovo}{extra}")
            self._scrivi(ts, mano, "inizio", nuovo, "", direz, "si" if braccio else "no", bersaglio, t=t)
            self.recenti.append(f"{ts}  {mano} · {nuovo.lower()}{extra}")
        stato["gesto"] = nuovo
        stato["inizio"] = t
        stato["direz"] = direz
        stato["bersaglio"] = bersaglio

    def riepilogo(self):
        self.annotazioni.salva_finale()
        print("\n=== Riepilogo ===")
        for gesto, titolo in (("Pointing", "Pointing"),
                              ("Braccio teso", "Braccio teso (probabile pointing, mano non riconosciuta)")):
            validi = [s for s in self.segmenti if s[0] == gesto and s[3] - s[2] >= MIN_DURATA_RIEPILOGO]
            if not validi:
                if gesto == "Pointing":
                    print("Pointing: nessuno rilevato.")
                continue
            print(f"{titolo}:")
            for _, mano, t0, t1, direz, bers in validi:
                extra = f" verso {bers}" if bers else (f" verso {direz}" if direz else "")
                print(f"  Mano {mano}: {self.fmt(t0)} -> {self.fmt(t1)}  ({t1 - t0:.1f} s){extra}")
            print(f"  Totale: {len(validi)} eventi, {sum(s[3] - s[2] for s in validi):.1f} s")
    def chiudi(self):
        if self.file_diag is not None:
            self.file_diag.close()
            self.file_diag = None
            self.writer_diag = None
        self.annotazioni.salva_finale()
        self.annotazioni.interrompi()
        if self.file:
            self.file.close()
            self.file = None
            self.writer = None
