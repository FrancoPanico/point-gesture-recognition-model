"""V2.5: recupero prudente di landmark marginali, solo su video monosoggetto."""
import math
import configurazione as cfg


def candidato_marginale(pl, i_s, i_g, i_p):
    """Spalla affidabile; gomito e polso almeno alla soglia ridotta.
    Nessuna modifica ai punteggi originali di Pose.
    """
    try:
        s,g,p = (pl[i] for i in (i_s,i_g,i_p))
        if not all(math.isfinite(v) for q in (s,g,p) for v in (q.x,q.y,q.z,q.visibility)):
            return False
        return (s.visibility >= cfg.VISIBILITA_MIN
                and cfg.VISIBILITA_MARGINALE_MIN <= min(g.visibility,p.visibility) < cfg.VISIBILITA_MIN)
    except (TypeError, ValueError, IndexError, AttributeError):
        return False


def conferma_mano(pts, polso, rivale, scala):
    """Controllo XY: mano vicina al polso e chiaramente lontana dal rivale."""
    try:
        xy = (pts[0].x,pts[0].y)
        if not all(math.isfinite(v) for v in (*xy,*polso,*rivale,scala)) or scala <= 0:
            return False
        d = math.dist(xy,polso)
        return (d <= cfg.VISIBILITA_DISTANZA_MANO_MAX * scala
                and math.dist(xy,rivale) >= d + cfg.VISIBILITA_MARGINE_RIVALE * scala)
    except (TypeError, ValueError, IndexError, AttributeError):
        return False
