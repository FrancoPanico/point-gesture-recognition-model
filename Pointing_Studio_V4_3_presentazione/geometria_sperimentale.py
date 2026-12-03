"""V2.7.2: recupero conservativo con indice dominante, solo batch rigido."""
import math

def indice_dominante(d, margine=10.0):
    if (d.get('stato_pose') != 'braccio_visibile' or not d.get('mano_xyz')
            or d.get('braccio_compatibile') is not True):
        return False
    try:
        a = d['angoli_dita_3d']
        gruppi = [a[n] for n in ('indice', 'medio', 'anulare', 'mignolo')]
        if any(len(x)!=2 or any(v is None or not math.isfinite(v) for v in x) for x in gruppi):
            return False
        indice, *altre = map(min, gruppi)
    except (KeyError, TypeError, ValueError):
        return False
    return indice >= 145 and sum(v >= 155 for v in altre) == 1 and indice-max(altre) >= margine


def recupera_record(record, diagnostica):
    """Dopo associazione mano, prima di poster e smoothing. Non crea record."""
    for r in record:
        d = diagnostica.get(r['nome'], {})
        if r['gesto'] in ('Altro','Braccio teso') and indice_dominante(d):
            r['gesto'] = 'Pointing'
            d['gesto_geometrico'] = 'Pointing'
            d['recupero_geometrico'] = 'indice_dominante_10'
