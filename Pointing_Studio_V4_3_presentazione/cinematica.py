"""Stima retrospettiva delle fasi a partire da campioni Pose.
Non classifica il pointing: usa gli episodi già rilevati. Nessuna interpolazione
attraverso occlusioni, nessun timestamp inventato.
"""
import math
from bisect import bisect_left, bisect_right
from configurazione import (
    VELOCITA_MOVIMENTO, VELOCITA_QUIETE, DURATA_MOVIMENTO,
    DURATA_QUIETE_CINEMATICA, FINESTRA_FINE_MOVIMENTO, MAX_GAP_CINEMATICA,
    DURATA_CONFERMA_POINTING, MAX_ATTESA_POINTING,
)

EPS = 1e-8


def _blocchi(dati):
    """Blocchi di osservazioni contigue con posizione valida."""
    blocco = []
    for t, obs, pointing in dati:
        pos = obs[2] if obs is not None and len(obs) > 2 else None
        valido = pos is not None and all(math.isfinite(v) for v in pos)
        if not valido or (blocco and not 0 < t - blocco[-1][0] <= MAX_GAP_CINEMATICA + EPS):
            if blocco:
                yield blocco
            blocco = []
        if valido:
            blocco.append((t, pos, pointing))
    if blocco:
        yield blocco


def _intervalli(blocco):
    """Velocità media tra due frame consecutivi, non tra tempi inventati."""
    return [(a[0], b[0], math.dist(a[1], b[1])/(b[0]-a[0]))
            for a,b in zip(blocco, blocco[1:])]


def _sequenze(intervalli, condizione, durata):
    """Intervalli contigui che soddisfano la soglia per almeno durata secondi.
    Richiede almeno due intervalli per non scambiare un singolo salto per movimento.
    """
    start = end = None
    n = 0
    for a,b,v in intervalli:
        if condizione(v):
            if start is None:
                start = a
            end = b
            n += 1
        else:
            if n >= 2 and end-start >= durata-EPS:
                yield start,end
            start = end = None
            n = 0
    if n >= 2 and end-start >= durata-EPS:
        yield start,end


def _pointing(blocco, s, e):
    """Primo frame di una sequenza grezza confermata e preceduta da non-pointing."""
    risultati = []
    inizio = None
    visto_prima = False
    for i,(t,_,p) in enumerate(blocco):
        if not p:
            inizio = None
            visto_prima = True
        elif inizio is None:
            inizio = t
        if p and visto_prima and s-1.0 <= inizio <= min(s+.5,e) and t-inizio >= DURATA_CONFERMA_POINTING-EPS:
            if not risultati or risultati[-1] != inizio:
                risultati.append(inizio)
    return risultati


def stima_cinematica(dati, s, e, precedente, seguente):
    esito = dict(start=None, pointing=None, end=None)
    lo = max(precedente, s-MAX_ATTESA_POINTING)
    hi = min(seguente, e+FINESTRA_FINE_MOVIMENTO)
    # Bisect sui timestamp senza creare una copia completa per ogni episodio.
    a = bisect_left(dati, lo, key=lambda x:x[0])
    b = bisect_right(dati, hi, key=lambda x:x[0])
    blocchi = list(_blocchi(dati[a:b]))
    candidati = [(p,bl) for bl in blocchi for p in _pointing(bl,s,e)]
    if candidati:
        p,bl = min(candidati, key=lambda x:abs(x[0]-s))
        esito['pointing'] = p
    else:
        p = s
        bl = next((bl for bl in blocchi if bl[0][0] <= p <= bl[-1][0]), None)
    if bl is None:
        return esito
    vel = _intervalli(bl)
    mov = list(_sequenze(vel, lambda v:v >= VELOCITA_MOVIMENTO, DURATA_MOVIMENTO))
    quiete = list(_sequenze(vel, lambda v:v <= VELOCITA_QUIETE, DURATA_QUIETE_CINEMATICA))
    # Start: ultimo movimento sostenuto vicino al pointing, con quiete osservata prima.
    for a,b in reversed(mov):
        if a < p and b >= p-.50-EPS and a >= lo:
            if any(q1 <= a+EPS and a-q1 <= .50+EPS for q0,q1 in quiete):
                esito['start'] = a
                break
    # End: ritorno/movimento vicino alla fine del pointing, seguito da quiete e
    # configurazione non-pointing. Non usa una pausa mentre il dito indica.
    # Un nuovo episodio o un buco di visibilità taglia il blocco.
    for q0,q1 in quiete:
        if not (max(p,e-.75) < q0 <= hi and q1 <= hi+EPS):
            continue
        if not any(a >= p and b <= q0+EPS and q0-b <= .50+EPS and b >= e-.75
                   for a,b in mov):
            continue
        campioni = [pt for t,_,pt in bl if q0-EPS <= t <= q1+EPS]
        if campioni and not any(campioni):
            esito['end'] = q0
            break
    return esito
