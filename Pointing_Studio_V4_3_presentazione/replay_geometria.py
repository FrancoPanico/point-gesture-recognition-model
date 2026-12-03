"""V2.7.2: replay geometrico su diagnostica V2.6, senza nuova inferenza."""
import argparse, csv, io, json, math, statistics, zipfile
from pathlib import Path
from replay_temporale import obs, esegui, agg
from temporale import ParametriTempo
CONFIG = [('baseline', None), ('A30', 30), ('A40', 40), ('A50', 50), ('A60', 60), ('D140', 'D140'), ('D135', 'D135'), ('D130', 'D130'), ('I10', 'I10'), ('I15', 'I15')]

def nuovo_gesto(r, soglia):
    g = r['gesto_dopo_poster']
    if soglia is None or g not in ('Altro','Braccio teso'):
        return g
    if isinstance(soglia, str):
        if r['stato_pose'] != 'braccio_visibile' or not r['mano_xyz'] or r['braccio_compatibile'] != 'True' or not r['angoli_dita_3d']:
            return g
        angles = json.loads(r['angoli_dita_3d'])
        if any(v is None or not math.isfinite(v) for a in angles.values() for v in a):return g
        index = min(angles['indice']); other = [min(angles[n]) for n in ('medio','anulare','mignolo')]
        if soglia.startswith('D'):
            return 'Pointing' if index >= int(soglia[1:]) and max(other)<155 else g
        return 'Pointing' if index >= 145 and sum(v>=155 for v in other)==1 and index-max(other)>=int(soglia[1:]) else g
    if (r['stato_pose'] != 'braccio_visibile' or not r['mano_xyz']
            or r['indice_esteso'] != 'True' or r['altre_estese'] != 'False'
            or r['motivo_braccio'] != 'criterio_precedente' or r['braccio_compatibile'] != 'False'):
        return g
    try:
        a, b, reach = (float(r[k]) for k in ('stacco_3d','sollevamento_3d','reach_3d'))
    except (ValueError,TypeError):
        return g
    return 'Pointing' if a >= soglia and b >= 25 and reach >= .65 else g

def carica(archive, confronto):
    gt = {}
    with confronto.open() as f:
        for r in csv.DictReader(f):
            gt.setdefault(r['recording'], []).append(tuple(float(r[k]) for k in ('start_s','pointing_s','end_s')))
    dati=[]
    with zipfile.ZipFile(archive) as z:
        summary, = [n for n in z.namelist() if n.endswith('/riepilogo.csv') and not n.startswith('__MACOSX/')]
        prefix=summary.removesuffix('riepilogo.csv')
        for row in csv.DictReader(io.TextIOWrapper(z.open(summary))):
            base=prefix+row['video'].rsplit('.',1)[0]+'/'
            meta=json.loads(z.read(base+'registro_sincronizzazione.json'))
            if row['visibilita']!='rigida' or row['tracking']!='soggetto-unico' or int(row['offset_frame'])!=0:
                raise ValueError('Richiesti dati rigidi monosoggetto con offset zero')
            origine=meta['origine_unix']; key=str(Path(row['video']).parent)
            g=sorted(tuple(origine+t for t in x) for x in gt[key])
            assert len(g)==int(row['ground_truth']),key
            raw=list(csv.DictReader(io.TextIOWrapper(z.open(base+'registro_diagnostica.csv'))))
            assert len(raw)==2*int(row['frame_letti'])
            rapporti=[]
            for r in raw:
                if not r['angolo_z'] or not r['pose_xyz']:continue
                sp,_,po=json.loads(r['pose_xyz']);dx,dy,dz=[b-a for a,b in zip(sp,po)];ang=math.radians(float(r['angolo_z']))
                if abs(dy)>.02 and abs(ang)>.05:
                    q=((dz/math.tan(ang))**2-dx**2)/dy**2
                    if .1<q<4:rapporti.append(math.sqrt(q))
            ratio=statistics.median(rapporti) if rapporti else 9/16
            frames=[]
            for r,rr in zip(raw[::2],raw[1::2]):
                assert r['frame']==rr['frame'] and r['mano']!=rr['mano']
                t=float(r['tempo_analisi_s']); absent=r['stato_pose']==rr['stato_pose']=='soggetto_assente'
                mov={x['mano']:obs(x,y,ratio) for x,y in ((r,rr),(rr,r))}
                recs=[[(x['mano'],nuovo_gesto(x,th)) for x in (r,rr) if x['gesto_dopo_poster']!='nessun_record'] for _,th in CONFIG]
                frames.append((t,absent,mov,recs))
            dati.append((row,g,origine,frames))
    return dati

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archivio',type=Path);p.add_argument('confronto',type=Path);p.add_argument('--output',type=Path,default=Path('replay_geometria.csv'));a=p.parse_args()
    dati=carica(a.archivio,a.confronto); params=ParametriTempo(.12,.22,.65,.8,.30,'finestra',.75)
    print('video',len(dati),'GT',sum(len(x[1]) for x in dati),flush=True)
    rows=[]
    for i,(name,th) in enumerate(CONFIG):
        batch=[(r,g,o,[(t,ab,m,rs[i]) for t,ab,m,rs in f]) for r,g,o,f in dati]
        res=esegui(batch,params)
        changed=sum(sum(a!=b for a,b in zip(rs[0],rs[i])) for *_,rs in (f for x in dati for f in x[3]))
        print(name,agg(res),'frame-braccio promossi',changed,flush=True)
        if i==0:print('video con conteggi identici',sum(all(int(x[0][k])==r[k] for k in ('TP','FP','FN')) for x,r in zip(dati,res)),flush=True)
        rows.extend(dict(config=name,**r) for r in res)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
