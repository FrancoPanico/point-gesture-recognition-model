"""Replay dei CSV rigidi V2.5. Cinematica ricostruita dai landmark salvati;
non è una nuova inferenza MediaPipe. Solo batch monosoggetto, poster OFF.
"""
import pathlib,csv,zipfile,io,json,math,statistics,contextlib,os,itertools,argparse
from types import SimpleNamespace
from collections import deque,Counter
from batch import leggi_triplette,valuta
from annotazioni import Annotazioni
from temporale import ParametriTempo,aggiorna_stati_tempo
from configurazione import FRAME_SMOOTHING,TOLLERANZA_ASSENZA,GESTI_ATTIVI
from tempfile import TemporaryDirectory

class Registro:
    def __init__(self,path,offset,gap):
        self.annotazioni=Annotazioni(path,offset);self.annotazioni.gap_fusione=gap
    def cambia(self,mano,s,nuovo,t,*args,interrotto=False):
        if s['gesto'] is not None:self.annotazioni.registra_segmento(s['gesto'],mano,s['inizio'],t,interrotto)
        s.update(gesto=nuovo,inizio=t)
def chiudi(ctx):
    for m,s in ctx.stato.items():ctx.eventi.cambia(m,s,None,s['ultimo_visto'],interrotto=True)
    ctx.eventi.annotazioni.interrompi();ctx.stato={}
def legacy(ctx,record,t):
    viste=set()
    for r in record:
        m=r['nome'];viste.add(m);s=ctx.stato.setdefault(m,dict(storico=deque(maxlen=FRAME_SMOOTHING),gesto=None,inizio=t,assente=0,ultimo_visto=t))
        s['assente']=0;s['ultimo_visto']=t;s['storico'].append(r['gesto']);g=Counter(s['storico']).most_common(1)[0][0];g=g if g in GESTI_ATTIVI else None
        if g!=s['gesto']:ctx.eventi.cambia(m,s,g,t)
    for m in set(ctx.stato)-viste:
        s=ctx.stato[m];s['assente']+=1
        if s['assente']>TOLLERANZA_ASSENZA:ctx.eventi.cambia(m,s,None,s['ultimo_visto'],interrotto='assenza');del ctx.stato[m]
def obs(r,rr,ratio):
    if r['stato_pose']!='braccio_visibile' or not r['angolo_stacco']:return None
    a=float(r['angolo_stacco']);vc=a<40 and r['stacco_legacy']=='True'
    try:
        sp,_,po=json.loads(r['pose_xyz']);sp2=json.loads(rr['pose_xyz'])[0]
        def diff(a,b):return ((b[0]-a[0])*1920,(b[1]-a[1])*1920*ratio,(b[2]-a[2])*1920)
        scala=math.dist(diff(sp,sp2),(0,0,0));pos=tuple(x/scala for x in diff(sp,po)) if scala>=10 and float(rr['vis_spalla'])>=.5 else None
    except (ValueError,TypeError,IndexError,ZeroDivisionError):pos=None
    return a,vc,pos

def carica(archivio,cartella_gt):
    manuali=[]
    for f in cartella_gt.rglob('visual_analysis*.txt'):
        if 'mediapipe' in f.name:continue
        try: g=leggi_triplette(f);manuali.append((f,g))
        except ValueError:pass
    with zipfile.ZipFile(archivio) as z:
        riepiloghi=[n for n in z.namelist() if n.endswith('/riepilogo.csv') and not n.startswith('__MACOSX/')];assert len(riepiloghi)==1
        prefix=riepiloghi[0].removesuffix('riepilogo.csv')
        summary=list(csv.DictReader(io.TextIOWrapper(z.open(riepiloghi[0]))));dati=[]
        for row in summary:
            if row['visibilita']!='rigida' or row['tracking']!='soggetto-unico':raise ValueError('Replay solo per rigida, soggetto unico')
            base=prefix+row['video'].rsplit('.',1)[0]+'/';meta=json.loads(z.read(base+'registro_sincronizzazione.json'));origine=meta['origine_unix']
            raw=list(csv.DictReader(io.TextIOWrapper(z.open(base+'registro_diagnostica.csv'))));assert len(raw)==2*int(row['frame_letti'])
            lo=float(raw[0]['timestamp_unix']);hi=float(raw[-1]['timestamp_unix']);candidati=[(f,g) for f,g in manuali if len(g)==int(row['ground_truth']) and lo<=g[0][0] and g[-1][2]<=hi]
            assert candidati,(row['video'],lo,hi);g=candidati[0][1];assert all(x[1]==g for x in candidati),row['video']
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
                t=float(r['tempo_analisi_s']);absent=r['stato_pose']==rr['stato_pose']=='soggetto_assente';mov={x['mano']:obs(x,y,ratio) for x,y in ((r,rr),(rr,r))};rec=[(x['mano'],x['gesto_dopo_poster']) for x in (r,rr) if x['gesto_dopo_poster']!='nessun_record'];frames.append((t,absent,mov,rec))
            dati.append((row,g,origine,frames))
    return dati

def esegui(dati,params):
    risultati=[]
    with TemporaryDirectory() as td,open(os.devnull,'w') as null,contextlib.redirect_stdout(null):
        for row,g,origine,frames in dati:
            path=pathlib.Path(td)/'registro.txt';reg=Registro(path,origine,params.fusione if params else .3);ctx=SimpleNamespace(stato={},eventi=reg)
            for t,absent,mov,rec in frames:
                if absent:chiudi(ctx);continue
                record=[dict(nome=m,gesto=v) for m,v in rec];reg.annotazioni.aggiorna(t,mov,record)
                if params:aggiorna_stati_tempo(ctx,record,t,params)
                else:legacy(ctx,record,t)
            chiudi(ctx);reg.annotazioni.salva_finale();pred=leggi_triplette(path);risultati.append(dict(soggetto=row['soggetto'],video=row['video'],**valuta(g,pred)))
    return risultati

def agg(r):
    t,f,n=[sum(int(x[k]) for x in r) for k in ('TP','FP','FN')];return t,f,n,2*t/(2*t+f+n)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('archivio',type=pathlib.Path);cli.add_argument('ground_truth',type=pathlib.Path);cli.add_argument('--output',type=pathlib.Path,default=pathlib.Path('esiti_replay.json'));a=cli.parse_args()
    dati=carica(a.archivio,a.ground_truth);print('video',len(dati),'GT',sum(len(x[1]) for x in dati),flush=True)
    b=esegui(dati,None);print('baseline replay',agg(b),'exact counts',sum(all(int(x[0][k])==r[k] for k in ('TP','FP','FN')) for x,r in zip(dati,b)),flush=True)
    out=[]
    for i,u,f in itertools.product((.08,.12,.18),(.12,.22,.35),(.0,.30)):
        p=ParametriTempo(i,u,.25,.5,f);r=esegui(dati,p);v=agg(r);print(p,v,flush=True);out.append((p,v,r))
    for w,ass,f in itertools.product((.30,.45,.60,.75,.90),(.25,.65),(.0,.30)):
        p=ParametriTempo(.12,.22,ass,.8,f,'finestra',w);r=esegui(dati,p);v=agg(r);print(p,v,flush=True);out.append((p,v,r))
    out.sort(key=lambda x:x[1][-1],reverse=True);print('BEST',out[0][:2],flush=True)
    a.output.write_text(json.dumps({'baseline_originale':agg([x[0] for x in dati]),'baseline_replay':b,'esperimenti':[{'parametri':p.__dict__,'totali':v,'video':r} for p,v,r in out]},indent=2))
