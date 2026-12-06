"""Raffinamento offline delle triplette, senza usare annotazioni manuali.
Mantiene END, numero di episodi e osservazioni MediaPipe originali.
"""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd


def recupera_start(t, speed, j, limite, soglia=1.4, durata=.12):
    """Ultimo movimento sostenuto, preceduto da velocità sotto soglia."""
    a = t[j]
    k = j - 1
    while k >= 0 and t[k] >= limite - 1e-6 and np.isfinite(speed[k]):
        k -= 1
    low = k + 1
    runs = []
    st = None
    for k in range(low, j):
        if speed[k] >= soglia:
            if st is None:
                st = k
        else:
            if st is not None:
                runs.append((st, k))
            st = None
    if st is not None:
        runs.append((st, j))
    for st, en in reversed(runs):
        if (en-st >= 2 and t[en]-t[st] >= durata-1e-6
                and a-t[en] <= .30 and st > low and speed[st-1] < soglia):
            return float(t[st])
    return a


def pointing_stabile(t, speed, raw, b, e, soglia=.8, durata=.15):
    """Primo tratto contiguo di pointing grezzo a velocità ridotta."""
    stop = min(e, b+1.)
    good = (np.isfinite(speed) & (speed <= soglia) & raw[:-1] & raw[1:]
            & (t[:-1] >= b-1e-6) & (t[1:] <= stop+1e-6))
    start = None
    for k in np.flatnonzero((t[:-1] >= b-1e-6) & (t[:-1] <= stop+1e-6)):
        if not good[k]:
            start = None
            continue
        if start is None:
            start = k
        if k-start+1 >= 2 and t[k+1]-t[start] >= durata-1e-8:
            return float(t[start])
    return b


def _pose(v):
    try:
        return np.asarray(json.loads(v), float).reshape(3,3)
    except (TypeError, ValueError):
        return np.full((3,3), np.nan)


def prepara_stream(raw):
    """Ricostruisce velocità relative dai landmark salvati nel registro."""
    ldf, rdf = [raw[raw.mano == m].sort_values('frame') for m in ('Sinistra','Destra')]
    if not len(ldf) or not np.array_equal(ldf.frame.to_numpy(), rdf.frame.to_numpy()):
        raise ValueError('Registri delle due mani non allineati')
    t = ldf.timestamp_unix.to_numpy(float)
    tr = ldf.tempo_analisi_s.to_numpy(float)
    if not np.all(np.diff(t)>0):
        raise ValueError('Timestamp diagnostici non crescenti')
    l, r = [np.stack([_pose(v) for v in d.pose_xyz]) for d in (ldf,rdf)]
    ratios = []
    for arr, dat in ((l,ldf),(r,rdf)):
        dx,dy,dz = (arr[:,2]-arr[:,0]).T
        ang = np.deg2rad(pd.to_numeric(dat.angolo_z,errors='coerce').to_numpy())
        with np.errstate(divide='ignore',invalid='ignore'):
            val = ((dz/np.tan(ang))**2-dx**2)/dy**2
        mask = (abs(dy)>.02)&(abs(ang)>.05)&(val>.1)&(val<4)
        ratios.extend(np.sqrt(val[mask]))
    scale = np.array([1.,np.median(ratios) if len(ratios) else 9/16,1.])
    width = np.linalg.norm((l[:,0]-r[:,0])*scale,axis=1)
    streams = {}
    for arr, dat, other in ((l,ldf,rdf),(r,rdf,ldf)):
        with np.errstate(divide='ignore',invalid='ignore'):
            pos = (arr[:,2]-arr[:,0])*scale/width[:,None]
        valid = ((dat.stato_pose=='braccio_visibile').to_numpy()
                 & (pd.to_numeric(other.vis_spalla,errors='coerce').to_numpy()>=.5)
                 & (width>=10/1920) & np.isfinite(pos).all(axis=1))
        dt = np.diff(t); dtr = np.diff(tr)
        with np.errstate(divide='ignore',invalid='ignore'):
            v = np.linalg.norm(np.diff(pos,axis=0),axis=1)
            vs = v/dt; vp = v/np.maximum(dtr,1e-8)
        vs[~(valid[:-1]&valid[1:]&(dt>0)&(dt<=.30))] = np.nan
        vp[~(valid[:-1]&valid[1:]&(dtr>0)&(dtr<=.25))] = np.nan
        streams[dat.mano.iloc[0]] = (vs,vp,(dat.gesto_dopo_poster=='Pointing').to_numpy())
    return t,tr,streams


def raffina(pred, q, raw, origin, start=True, pointing=True):
    t,tr,streams = prepara_stream(raw)
    q = q[q.qualita!='escluso_interruzione']
    out, details = [], []
    for i,(a,b,e) in enumerate(pred):
        na,nb = a,b
        cand = q[(abs(q.start-a)<1e-5)&(abs(q.pointing-b)<1e-5)&(abs(q.end-e)<1e-5)]
        side = ''
        if len(cand)==1:
            side = cand.iloc[0].mano
            vs,vp,r = streams[side]
            if start and abs(a-b)<=1e-5 and len(q[(q.start<e)&(q.end>a)])==1:
                j = int(np.argmin(abs(t-a)))
                if abs(t[j]-a)<.002:
                    lo = max(a-1.,pred[i-1][2] if i else t[0])
                    # Cerca sul timestamp assoluto come nel replay START.
                    na = min(a, max(lo, recupera_start(t,vs,j,lo)))
            if pointing:
                candidate = pointing_stabile(tr,vp,r,b-origin,e-origin)+origin
                if b+1e-6 < candidate <= e:
                    nb = candidate
        assert na <= nb <= e and (not out or na >= out[-1][2])
        out.append((na,nb,e))
        details.append(dict(episodio=i+1,mano=side,start_originale=a,pointing_originale=b,end=e,
                            start=na,pointing=nb,start_modificato=int(na<a-1e-6),
                            pointing_modificato=int(nb>b+1e-6)))
    return out,details


def applica_cartella(folder):
    """Conserva i registri precedenti; aggiorna solo il TXT finale di valutazione."""
    from batch import leggi_triplette
    folder = Path(folder)
    path = folder/'registro.txt'
    backup = folder/'registro_pre_raffinamento.txt'
    if backup.exists():
        raise ValueError('Raffinamento gia applicato: usare i registri originali')
    pred = leggi_triplette(path)
    if not pred:
        return
    q = pd.read_csv(folder/'registro_qualita.csv')
    raw = pd.read_csv(folder/'registro_diagnostica.csv',low_memory=False)
    meta_path = folder/'registro_sincronizzazione.json'
    meta = json.loads(meta_path.read_text())
    out, details = raffina(pred,q,raw,meta['origine_unix'])
    backup.write_bytes(path.read_bytes())
    with (folder/'registro_fasi_V2_7_4.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0])); w.writeheader(); w.writerows(details)
    tmp=path.with_suffix('.txt.tmp')
    tmp.write_text(''.join(f'{v:.9f} {lab}\n' for tr in out for v,lab in zip(tr,('start','pointing','end'))),encoding='utf-8')
    tmp.replace(path)
    meta['raffinamento_fasi']='V2.7.4_offline'
    meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
