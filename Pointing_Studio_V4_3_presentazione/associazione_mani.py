"""Associazione conservativa delle mani trovate nel secondo ritaglio."""
import math


def recupera_mani(mani, polsi, occupate, scala):
    """polsi: chiave (persona, indice polso) -> xy; None se non affidabile.
    occupate: chiavi con una mano già associata -> xy della mano.
    Non si forza l'associazione se due polsi sono vicini o due mani contendono
    lo stesso polso. Restituisce chiave -> 21 landmark, solo per persona 0.
    """
    if not math.isfinite(scala) or scala <= 0:
        return {}
    candidati = {}
    for mano in mani:
        xy = (mano[0].x, mano[0].y)
        if not all(map(math.isfinite, xy)):
            continue
        if any(math.dist(xy, p) < .20 * scala for p in occupate.values()):
            continue
        distanze = sorted((math.dist(xy, p), k) for k, p in polsi.items()
                          if p is not None and all(map(math.isfinite, p)))
        if not distanze:
            continue
        d, k = distanze[0]
        if k[0] != 0 or k in occupate or d > .35 * scala:
            continue
        if len(distanze) > 1 and distanze[1][0] < d + .08 * scala:
            continue
        candidati.setdefault(k, []).append(mano)
    return {k: m[0] for k, m in candidati.items() if len(m) == 1}
