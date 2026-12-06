"""Mappa temporale e valutazione eventi V4.2, indipendenti da GUI e MediaPipe."""
from dataclasses import dataclass
from pathlib import Path
from bisect import bisect_left
import csv
import hashlib
import json
import math


@dataclass(frozen=True)
class Clock:
    fps: float
    n: int
    relative: tuple = ()
    origin: float | None = None
    offset: int | None = None
    source: str = ''
    source_count: int = 0

    def __post_init__(self):
        if self.n <= 0 or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('Numero frame o FPS non validi.')
        if self.relative:
            if len(self.relative)!=self.n or self.relative[0]!=0 or any(not math.isfinite(t) for t in self.relative) or any(b<=a for a,b in zip(self.relative,self.relative[1:])):
                raise ValueError('Mappa dei timestamp non valida.')
            if self.origin is None or not math.isfinite(self.origin) or self.origin<0 or self.offset is None or self.offset<0 or self.source_count<self.n+self.offset:
                raise ValueError('Metadati della sincronizzazione non validi.')

    @property
    def kind(self): return 'tempos' if self.relative else 'video_fps'

    def time(self,frame):
        if not 0<=frame<self.n: raise IndexError('Frame fuori dalla mappa temporale.')
        return self.relative[frame] if self.relative else frame/self.fps

    def frame(self,t):
        if not math.isfinite(t): raise ValueError('Tempo non valido.')
        if not self.relative: return max(0,min(self.n-1,round(t*self.fps)))
        j=bisect_left(self.relative,t)
        if j==0:return 0
        if j==self.n:return j-1
        return j-1 if t-self.relative[j-1]<=self.relative[j]-t else j

    @property
    def end(self):return self.time(self.n-1)

    def next_time(self,t):
        i=self.frame(t)
        return self.time(i+1) if i+1<self.n else self.end

    def metadata(self):
        return dict(base_temporale=self.kind, fps=self.fps, numero_frame_video=self.n, origine_unix=self.origin,
                    offset_frame=self.offset, file_tempos=self.source, numero_timestamp=self.source_count,
                    ipotesi='frame i = riga i+offset; corrispondenza non verificata visivamente' if self.relative else 'frame/FPS nominali')

    def save(self,folder):
        path=Path(folder)/'orologio_v42.json'
        path.write_text(json.dumps(dict(self.metadata(),tempi_relativi=self.relative),indent=2,ensure_ascii=False),encoding='utf-8')


def make_clock(fps,n,path=None,offset=None):
    if not path:return Clock(fps,n)
    path=Path(path).expanduser().resolve()
    try:t=tuple(float(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip())
    except (OSError,ValueError) as e:raise ValueError(f'File tempos non leggibile: {path}') from e
    if not t or any(not math.isfinite(x) or x<0 for x in t) or any(b<=a for a,b in zip(t,t[1:])):raise ValueError('I timestamp devono essere finiti, non negativi e strettamente crescenti.')
    if len(t)!=n and offset is None:raise ValueError(f'{n} frame, {len(t)} timestamp: specifica un offset esplicito (es. 0, se verificato).')
    off=0 if offset is None else int(offset)
    if off<0 or off+n>len(t):raise ValueError(f'Offset {off} incompatibile con {n} frame e {len(t)} timestamp.')
    return Clock(fps,n,tuple(x-t[off] for x in t[off:off+n]),t[off],off,str(path),len(t))


def restore_clock(folder,fps,n):
    p=Path(folder)/'orologio_v42.json'
    if not p.is_file():return Clock(fps,n)
    d=json.loads(p.read_text(encoding='utf-8'))
    if d['numero_frame_video']!=n or not math.isclose(d['fps'],fps,rel_tol=1e-5,abs_tol=1e-5):raise ValueError('Il video non coincide con numero di frame/FPS del registro.')
    return Clock(fps,n,tuple(d['tempi_relativi']),d['origine_unix'],d['offset_frame'],d['file_tempos'],d['numero_timestamp'])


def triplets(path):
    lines=[x.split() for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if len(lines)%3:raise ValueError('Ground truth: tripletta incompleta.')
    result=[]
    for i in range(0,len(lines),3):
        group=lines[i:i+3]
        if any(len(x)!=2 for x in group) or [x[1].lower() for x in group]!=['start','pointing','end']:raise ValueError(f'Ground truth: formato non valido alla tripletta {i//3+1}.')
        result.append(tuple(float(x[0]) for x in group))
    return checked(result,'Ground truth')


def checked(rows,label):
    rows=sorted(tuple(map(float,x)) for x in rows)
    if any(len(x)!=3 or not all(map(math.isfinite,x)) or not x[0]<=x[1]<=x[2] or x[0]>=x[2] for x in rows):raise ValueError(label+': tripletta non valida.')
    if any(b[0]<a[2]-1e-9 for a,b in zip(rows,rows[1:])):raise ValueError(label+': eventi sovrapposti; il protocollo V2.7.4 richiede episodi non sovrapposti.')
    return rows


def gt_relative(path,clock,kind):
    rows=triplets(path)
    if kind=='Unix Kinect':
        if clock.origin is None:raise ValueError('Ground truth Unix: occorre una nuova analisi con tempos. Non basta riscalare i risultati precedenti.')
        rows=[tuple(t-clock.origin for t in r) for r in rows]
    elif kind!='Relativo (secondi)':raise ValueError('Base temporale ground truth non riconosciuta.')
    # Non corregge o ritaglia annotazioni fuori intervallo.
    if any(a<-.001 or b>clock.end+.001 for a,_,b in rows):raise ValueError('Ground truth fuori dall’intervallo del video: verifica file, offset e base temporale.')
    return rows


def evaluate(gt,pred,threshold=.5):
    if not 0<threshold<=1:raise ValueError('Soglia tIoU non valida.')
    gt=checked(gt,'Ground truth'); pred=checked(pred,'Predizioni')
    # Stesso matching cronologico 1:1 del batch V2.7.4: massimizza TP, poi somma tIoU.
    n,m=len(gt),len(pred); dp=[[(0,0.,[]) for _ in range(m+1)] for _ in range(n+1)]
    for i in range(1,n+1):
        for j in range(1,m+1):
            a,b=gt[i-1],pred[j-1]; u=max(0.,min(a[2],b[2])-max(a[0],b[0]))/(max(a[2],b[2])-min(a[0],b[0]))
            opts=[dp[i-1][j],dp[i][j-1]]
            if u>=threshold:
                k,s,p=dp[i-1][j-1]; opts.append((k+1,s+u,p+[(i-1,j-1,u)]))
            dp[i][j]=max(opts,key=lambda x:x[:2])
    tp,_,match=dp[n][m]
    r=dict(ground_truth=n,predizioni=m,TP=tp,FP=m-tp,FN=n-tp,precision=tp/m if m else None,recall=tp/n if n else None,f1=2*tp/(n+m) if n+m else None,tiou_media_TP=sum(u for _,_,u in match)/tp if tp else None)
    for k,name in enumerate(('START','POINTING','END')):r['MAE_'+name+'_s']=sum(abs(gt[i][k]-pred[j][k]) for i,j,_ in match)/tp if tp else None
    return r,match,gt,pred


def validate(folder,clock,events,gt_path,kind):
    folder=Path(folder)
    with (folder/'tracking.csv').open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    if len(rows)!=clock.n or any(int(r['frame'])!=i for i,r in enumerate(rows)):
        raise ValueError('Analisi incompleta: metriche sull’intero video non disponibili. Elabora tutti i frame.')
    if any(abs(float(r['tempo_s'])-clock.time(i))>1e-6 for i,r in enumerate(rows)):
        raise ValueError('Base temporale del registro non coerente con la mappa.')
    if len({r['sessione'] for r in rows if r['stato']=='ATTIVA'})>1:
        raise ValueError('Più sessioni di selezione attive: non è verificabile automaticamente che appartengano allo stesso target. Esegui una nuova analisi con un’unica selezione.')
    gt=gt_relative(gt_path,clock,kind)
    r,match,gt,pred=evaluate(gt,[(e.start,e.pointing,e.end) for e in events])
    r.update(soglia_tiou=.5,origine_predizioni='automatiche',base_temporale=clock.kind,base_ground_truth=kind,origine_unix=clock.origin,offset_frame=clock.offset,numero_timestamp=clock.source_count,frame_analizzati=len(rows),frame_non_attivi=sum(x['stato']!='ATTIVA' for x in rows),file_ground_truth=Path(gt_path).name,sha256_ground_truth=hashlib.sha256(Path(gt_path).read_bytes()).hexdigest())
    d=folder/'validazione_v42'; d.mkdir(exist_ok=True)
    (d/'metriche.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8')
    with (d/'metriche.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(r)); w.writeheader(); w.writerow(r)
    with (d/'matching.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['esito','gt_id','pred_id','tiou','gt_start','gt_pointing','gt_end','pred_start','pred_pointing','pred_end'])
        for i,j,u in match:w.writerow(['TP',i+1,j+1,u,*gt[i],*pred[j]])
        for i,a in enumerate(gt):
            if i not in {x[0] for x in match}:w.writerow(['FN',i+1,'','',*a,'','',''])
        for j,b in enumerate(pred):
            if j not in {x[1] for x in match}:w.writerow(['FP','',j+1,'','','','',*b])
    return r,gt
