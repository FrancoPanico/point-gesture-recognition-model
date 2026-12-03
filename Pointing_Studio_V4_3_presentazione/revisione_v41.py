"""Revisione separata dei risultati automatici. Nessun accesso a MediaPipe."""
import csv
import json
import math
from dataclasses import dataclass, asdict, replace
from pathlib import Path


@dataclass(frozen=True)
class Evento:
    id: str
    segmento: str
    start: float
    pointing: float
    end: float
    mano: str = 'Non specificata'
    qualita: str = 'Non determinata'
    origine: str = 'Automatica'


def leggi_csv(path):
    if not path.is_file(): return []
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def carica(folder):
    """Classifica qualità delle triplette fuse dai contributi originali sovrapposti.
    I record per mano restano distinti e consultabili nei CSV del motore.
    """
    folder = Path(folder)
    eventi=[]; dettagli=[]
    for path in sorted(folder.glob('segmento_*/registro.txt')):
        seg=path.parent.name
        qs=leggi_csv(path.with_name('registro_qualita.csv'))
        dettagli.extend(dict(q, segmento=seg) for q in qs)
        pending={}
        for line in path.read_text().splitlines():
            value,label=line.split(); value=float(value)
            if label=='start': pending={'start':value}
            elif label=='pointing' and 'start' in pending: pending['pointing']=value
            elif label=='end' and 'pointing' in pending:
                a,b,c=pending['start'],pending['pointing'],value; pending={}
                if not all(map(math.isfinite,(a,b,c))) or not 0<=a<=b<=c: continue
                matches=[q for q in qs if q['qualita'] in ('rigoroso','stimato') and min(c,float(q['end']))-max(a,float(q['start']))>1e-8]
                hands={q['mano'] for q in matches}; qualities={q['qualita'] for q in matches}
                mano=next(iter(hands)) if len(hands)==1 else 'Entrambe' if len(hands)>1 else 'Non specificata'
                qual=next(iter(qualities)).capitalize() if len(qualities)==1 else 'Mista' if len(qualities)>1 else 'Non determinata'
                eventi.append(Evento('',seg,a,b,c,mano,qual))
    eventi.sort(key=lambda e:e.start)
    return [replace(e,id=f'A{i:03d}') for i,e in enumerate(eventi,1)], dettagli


class Revisione:
    def __init__(self,eventi=()):
        self.automatici=tuple(eventi); self.eventi=list(eventi); self.history=[]; self.serial=0

    def _save(self): self.history.append(self.eventi.copy())
    def undo(self):
        if self.history: self.eventi=self.history.pop(); return True
        return False

    def update(self, id, a,b,c,mano, limite):
        a,b,c=map(float,(a,b,c))
        if not all(map(math.isfinite,(a,b,c))) or not 0<=a<=b<=c<=limite+1e-8 or c<=a:
            raise ValueError('Richiesto: 0 ≤ START ≤ POINTING ≤ END, durata positiva, entro il video.')
        if mano not in ('Destra','Sinistra','Entrambe','Non specificata'): raise ValueError('Mano non valida.')
        prev=next((x for x in self.eventi if x.id==id),None)
        if id is not None and prev is None: raise ValueError('Evento non trovato.')
        self._save()
        if prev is None:
            self.serial+=1; e=Evento(f'M{self.serial:03d}','manuale',a,b,c,mano,'Manuale','Aggiunta')
            self.eventi.append(e)
        else:
            original=next((x for x in self.automatici if x.id==id),None)
            if original and (a,b,c,mano)==(original.start,original.pointing,original.end,original.mano): e=original
            else: e=replace(prev,start=a,pointing=b,end=c,mano=mano,qualita='Manuale',origine='Corretta' if original else 'Aggiunta')
            self.eventi=[e if x.id==id else x for x in self.eventi]
        self.eventi.sort(key=lambda x:(x.start,x.end,x.id)); return e.id

    def delete(self,id):
        if not any(x.id==id for x in self.eventi):return False
        self._save(); self.eventi=[x for x in self.eventi if x.id!=id]; return True

    def restore(self,folder):
        """Riapre una revisione salvata senza promuoverla a risultato automatico."""
        path=Path(folder)/'revisione_v41'/'annotazioni_revisionate.csv'
        if not path.is_file():return False
        rows=leggi_csv(path); result=[]; ids=set(); originals={x.id for x in self.automatici}
        for r in rows:
            a,b,c=(float(r[k]) for k in ('start','pointing','end')); id=r['id']
            if not all(map(math.isfinite,(a,b,c))) or not 0<=a<=b<=c or id in ids or not (id in originals or (id.startswith('M') and id[1:].isdigit())):
                raise ValueError('Revisione salvata non valida.')
            ids.add(id); result.append(Evento(id,r['segmento'],a,b,c,r['mano'],r['qualita'],r['origine']))
        self.eventi=sorted(result,key=lambda x:(x.start,x.end,x.id)); self.serial=max([int(id[1:]) for id in ids if id.startswith('M')]+[0]); return True

    def save(self,folder,metadata=None):
        d=Path(folder)/'revisione_v41'; d.mkdir(exist_ok=True)
        for name,events in [('automatiche',self.automatici),('revisionate',self.eventi)]:
            with (d/f'annotazioni_{name}.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(Evento.__dataclass_fields__)); w.writeheader(); w.writerows(asdict(x) for x in events)
            with (d/f'annotazioni_{name}.txt').open('w',encoding='utf-8') as f:
                for e in events:
                    for phase in ('start','pointing','end'): f.write(f'{getattr(e,phase):.9f} {phase}\n')
        with (d/'modifiche.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['id','azione','prima_json','dopo_json'])
            old={x.id:x for x in self.automatici}; new={x.id:x for x in self.eventi}
            for id in sorted(old.keys()|new.keys()):
                a,b=old.get(id),new.get(id)
                if a!=b:w.writerow([id,'eliminata' if b is None else 'aggiunta' if a is None else 'corretta',json.dumps(asdict(a)) if a else '',json.dumps(asdict(b)) if b else ''])
        (d/'metadati.json').write_text(json.dumps(dict(metadata or {},base_temporale='secondi relativi al video',qualita='Stima derivata dai record per mano sovrapposti; non ground truth',nota='TXT: ordine per episodio, CSV conserva mano e origine. Eventi sovrapposti possibili.'),ensure_ascii=False,indent=2),encoding='utf-8')
        return d


def tracking_summary(folder):
    rows=leggi_csv(Path(folder)/'tracking.csv'); active=[r for r in rows if r['stato']=='ATTIVA']
    hands=sum(int(r['mani_target'])>0 for r in active)
    runs=[]
    for r in rows:
        t=float(r['tempo_s']); state='target' if r['stato']!='ATTIVA' else 'mani' if int(r['mani_target'])==0 else 'ok'
        if runs and runs[-1][2]==state: runs[-1]=(runs[-1][0],t,state)
        else:runs.append((t,t,state))
    return dict(frames=len(rows),active=len(active),hands=hands,runs=runs,last=float(rows[-1]['tempo_s']) if rows else None)
