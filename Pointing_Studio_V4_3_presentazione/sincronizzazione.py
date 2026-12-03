"""Riferimento temporale di acquisizione, separato dal tempo di riproduzione."""
from pathlib import Path
from dataclasses import dataclass
import math
import re


def cerca_tempos(video):
    p = Path(video)
    if not p.stem.startswith('video'):
        return None
    stem = 'tempos' + p.stem[len('video'):]
    esatto = p.with_name(stem + '.txt')
    if esatto.is_file():
        return esatto
    # Accetta anche i nomi delle copie scaricate, ma non sceglie tra più copie.
    candidati = [x for x in p.parent.iterdir() if x.is_file() and
                 re.fullmatch(re.escape(stem) + r'\s*\(\d+\)\.txt', x.name)]
    if len(candidati) > 1:
        raise ValueError('Più file tempos compatibili: usa --tempos con --video.')
    return candidati[0] if candidati else None


@dataclass(frozen=True)
class TempoAcquisizione:
    percorso: Path
    timestamps: tuple
    totale_video: int
    offset_frame: int

    @property
    def origine(self):
        return self.timestamps[self.offset_frame]

    def relativo(self, indice):
        if not 0 <= indice < self.totale_video:
            raise IndexError('Indice frame fuori dalla mappa tempos.')
        return self.timestamps[indice + self.offset_frame] - self.origine

    def metadati(self):
        return dict(riferimento='tempos', file_tempos=str(self.percorso),
                    numero_timestamp=len(self.timestamps), numero_frame_video=self.totale_video,
                    offset_frame=self.offset_frame, origine_unix=self.origine,
                    stato='approssimativo' if len(self.timestamps) != self.totale_video else 'indici_assunti',
                    ipotesi='frame i associato alla riga i + offset (indici da zero); nessuna verifica del contenuto dei frame')


def carica_tempos(percorso, totale_video, offset_frame=None):
    p = Path(percorso)
    try:
        t = tuple(float(r.strip()) for r in p.read_text(encoding='utf-8-sig').splitlines() if r.strip())
    except (OSError, ValueError) as e:
        raise ValueError(f'File tempos non leggibile o non numerico: {p}') from e
    if not t or any(not math.isfinite(x) or x < 0 for x in t):
        raise ValueError('Timestamp assenti o non validi.')
    if any(b <= a for a,b in zip(t,t[1:])):
        raise ValueError('I timestamp devono essere strettamente crescenti.')
    if totale_video <= 0:
        raise ValueError('Numero di frame video non disponibile: impossibile validare la mappa tempos.')
    if len(t) != totale_video and offset_frame is None:
        raise ValueError(f'{totale_video} frame, {len(t)} timestamp: specifica --offset-frame-tempos 0 (ipotesi) o un altro offset verificato; --ignora-tempos per il tempo video.')
    off = 0 if offset_frame is None else offset_frame
    if off < 0 or off + totale_video > len(t):
        raise ValueError('Offset incompatibile: non ci sono timestamp sufficienti per tutti i frame.')
    return TempoAcquisizione(p, t, totale_video, off)
