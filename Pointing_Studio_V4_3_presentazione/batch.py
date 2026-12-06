"""Analisi batch V2.6, solo registrazioni note a soggetto singolo.
Smoothing in secondi, visibilità rigida di riferimento; GUI e dataset invariati.
"""
import argparse
import csv
import math
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from temporale import ParametriTempo, aggiorna_stati_tempo
from geometria_sperimentale import recupera_record


def leggi_triplette(path):
    righe = [r.split() for r in Path(path).read_text(encoding='utf-8-sig').splitlines() if r.strip()]
    if len(righe) % 3:
        raise ValueError(f'Triplette incomplete: {path}')
    eventi = []
    for i in range(0, len(righe), 3):
        gruppo = righe[i:i+3]
        if any(len(r) != 2 for r in gruppo) or [r[1].lower() for r in gruppo] != ['start', 'pointing', 'end']:
            raise ValueError(f'Formato annotazioni non valido: {path}')
        a, p, b = (float(r[0]) for r in gruppo)
        if not all(map(math.isfinite, (a,p,b))) or not a <= p <= b or a >= b:
            raise ValueError(f'Timestamp non validi: {path}')
        eventi.append((a,p,b))
    eventi.sort()
    if any(b[0] < a[2] for a,b in zip(eventi,eventi[1:])):
        raise ValueError(f'Intervalli sovrapposti: verifica {path}')
    return eventi


def tiou(a,b):
    inter = max(0., min(a[2],b[2])-max(a[0],b[0]))
    return inter / (max(a[2],b[2])-min(a[0],b[0]))


def valuta(gt, pred, soglia=.5):
    # Associazione cronologica uno-a-uno: massimizza numero di TP, poi somma tIoU.
    # Le triplette lette sono ordinate e non sovrapposte.
    n,m = len(gt),len(pred)
    dp = [[(0,0.,[]) for _ in range(m+1)] for _ in range(n+1)]
    for i in range(1,n+1):
        for j in range(1,m+1):
            opzioni = [dp[i-1][j],dp[i][j-1]]
            u = tiou(gt[i-1],pred[j-1])
            if u >= soglia:
                k,s,p = dp[i-1][j-1]
                opzioni.append((k+1,s+u,p+[(i-1,j-1,u)]))
            dp[i][j] = max(opzioni,key=lambda v:v[:2])
    tp,_,match = dp[n][m]
    r = dict(ground_truth=n,predizioni=m,TP=tp,FP=m-tp,FN=n-tp,
             precision=tp/m if m else None,recall=tp/n if n else None,
             f1=2*tp/(n+m) if n+m else None)
    r['tiou_media_TP'] = sum(u for _,_,u in match)/tp if tp else None
    for k,nome in enumerate(('START','POINTING','END')):
        r['MAE_'+nome+'_s'] = sum(abs(gt[i][k]-pred[j][k]) for i,j,_ in match)/tp if tp else None
    return r


def seleziona_video(dataset,soggetti,registrazioni=None):
    video = []
    for nome in soggetti:
        if Path(nome).name != nome or nome in ('.','..'):
            raise ValueError(f'Nome soggetto non valido: {nome}')
        cartella = dataset/nome
        if not cartella.is_dir():
            raise ValueError(f'Soggetto non trovato: {cartella}')
        trovati = sorted(p for p in cartella.rglob('video*') if p.is_file() and p.suffix.lower() in ('.avi','.mp4','.mov','.mkv') and (not registrazioni or p.parent.name in registrazioni))
        if not trovati:
            raise ValueError(f'Nessun video selezionato per {nome}')
        video.extend((nome,p) for p in trovati)
    return list(dict.fromkeys(video))


class IdentitaBatch:
    """ID logico stabile solo sotto l'ipotesi dichiarata di un unico soggetto.

    Conserva anche le misure del tracker originale: una correzione degli ID
    logici non equivale a una soluzione del tracking multipersona.
    """
    def __init__(self, metodo='soggetto-unico'):
        if metodo not in ('soggetto-unico', 'legacy'):
            raise ValueError('Metodo di tracking non valido')
        self.metodo = metodo
        self.precedente = self.precedente_tracker = None
        self.cambi = self.cambi_tracker = 0
        self.ambigui_tracker = 0

    def seleziona(self, persone):
        if len(persone) != 1 or persone[0]['id'] is None:
            self.ambigui_tracker += bool(persone)
        else:
            pid = persone[0]['id']
            if self.precedente_tracker is not None and pid != self.precedente_tracker:
                self.cambi_tracker += 1
            self.precedente_tracker = pid
        # Non scegliere mai arbitrariamente una fra più pose.
        if len(persone) != 1:
            return None, False
        p = persone[0]
        if self.metodo == 'legacy' and p['id'] is None:
            return None, False
        pid = 1 if self.metodo == 'soggetto-unico' else p['id']
        cambio = self.precedente is not None and pid != self.precedente
        self.cambi += cambio
        self.precedente = pid
        return dict(p, id=pid), cambio


def analizza_video(video, output, modello, offset, tracking='soggetto-unico', visibilita='adattiva', temporale=None, geometria='baseline'):
    # Import locali per poter testare le metriche anche senza MediaPipe installato.
    import cv2
    from persone import RilevatorePersone
    from sincronizzazione import cerca_tempos, carica_tempos
    from rilevamento import analizza, mp_hands
    from stati_eventi import chiudi_eventi_aperti, aggiorna_stati_legacy
    from eventi import Eventi, fmt_video


    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(video))
        stack.callback(cap.release)
        if not cap.isOpened():
            raise ValueError('Video non leggibile')
        totale = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tempos = cerca_tempos(video)
        if tempos is None:
            raise ValueError('File tempos non trovato: valutazione non sincronizzata rifiutata')
        mappa = carica_tempos(tempos,totale,offset)
        multi = RilevatorePersone(modello,3)
        stack.callback(multi.close)
        rit = stack.enter_context(mp_hands.Hands(static_image_mode=True,max_num_hands=1,min_detection_confidence=.4))
        pieno = stack.enter_context(mp_hands.Hands(static_image_mode=False,max_num_hands=2,model_complexity=1,min_detection_confidence=.6,min_tracking_confidence=.6))
        roi = stack.enter_context(mp_hands.Hands(static_image_mode=True,max_num_hands=2,min_detection_confidence=.35))
        metadati = mappa.metadati()
        metadati['modalita'] = 'batch_soggetto_singolo_V2.6' if temporale else 'batch_soggetto_singolo_V2.5'
        metadati['geometria'] = geometria
        if geometria == 'i10':
            metadati['modalita'] = 'batch_soggetto_singolo_V2.7.2'
        metadati['temporale'] = temporale.metodo if temporale else 'legacy'
        metadati['parametri_temporali'] = dict(vars(temporale)) if temporale else None
        metadati['tracking'] = tracking
        metadati['visibilita'] = visibilita if tracking == 'soggetto-unico' else 'rigida'
        eventi = Eventi(str(output/'registro.csv'),fmt_video,mappa.origine,metadati)
        if temporale is not None:
            eventi.annotazioni.gap_fusione = temporale.fusione
        stack.callback(eventi.chiudi)
        stato = SimpleNamespace(stato={},eventi=eventi)
        # Riusa gli stessi metodi della GUI per smoothing e interruzioni.
        stack.callback(chiudi_eventi_aperti,stato)
        identita = IdentitaBatch(tracking)
        letti = assenti = ambigui = 0
        candidati = confermati = 0
        while True:
            ok,frame = cap.read()
            if not ok:
                break
            if letti >= totale:
                raise ValueError('Più frame decodificati di quelli dichiarati')
            t = mappa.relativo(letti)
            persone = multi.rileva(frame)
            p, cambio = identita.seleziona(persone)
            if p is None:
                assenti += not persone
                ambigui += bool(persone)
                chiudi_eventi_aperti(stato)
                eventi.diagnostica_frame(letti,t,identita.precedente,{}, {}, {})
            else:
                pid = p['id']
                if cambio:
                    chiudi_eventi_aperti(stato)
                movimento,diagnostica = {},{}
                record,_ = analizza(frame,None,rit,pieno,roi,False,pl_selezionata=p['pl'],multipersona=True,altre_pose=[],movimento=movimento,diagnostica=diagnostica,visibilita_adattiva=(tracking=='soggetto-unico' and visibilita=='adattiva' and len(persone)==1))
                candidati += sum(d.get('stato_pose')=='braccio_marginale' for d in diagnostica.values())
                confermati += sum(d.get('esito_visibilita')=='mano_confermata' for d in diagnostica.values())
                if geometria == 'i10':
                    recupera_record(record, diagnostica)
                for r in record:
                    r["bersaglio"] = None  # Campo storico CSV, nessun riconoscimento poster
                eventi.annotazioni.aggiorna(t,movimento,record)
                grezzi = {r['nome']:r['gesto'] for r in record}
                if temporale is None:
                    aggiorna_stati_legacy(stato,record,t)
                else:
                    aggiorna_stati_tempo(stato,record,t,temporale)
                eventi.diagnostica_frame(letti,t,pid,diagnostica,grezzi,{r['nome']:r['gesto'] for r in record})
            letti += 1
            if letti % 100 == 0:
                print(f'  Frame {letti}/{totale}',flush=True)
        # ExitStack chiude gli eventi forzati e salva il TXT prima del ritorno.
    return dict(frame_attesi=totale,frame_letti=letti,frame_assenti=assenti,frame_ambigui=ambigui,cambi_id=identita.cambi,
                cambi_id_tracker=identita.cambi_tracker,frame_ambigui_tracker=identita.ambigui_tracker,tracking=tracking,
                sincronizzazione=metadati['stato'],offset_frame=mappa.offset_frame,
                visibilita=metadati['visibilita'],braccia_marginali=candidati,mani_marginali_confermate=confermati,
                geometria=geometria, temporale=metadati['temporale'],finestra_s=temporale.finestra if temporale and temporale.metodo=='finestra' else None,
                assenza_s=temporale.assenza if temporale else None,fusione_s=temporale.fusione if temporale else .30,
                ingresso_s=temporale.ingresso if temporale and temporale.metodo=='isteresi' else None,
                uscita_s=temporale.uscita if temporale and temporale.metodo=='isteresi' else None,
                gap_s=temporale.gap if temporale else None)


CAMPI = ['soggetto','video','stato','nota','frame_attesi','frame_letti','frame_assenti','frame_ambigui','cambi_id','cambi_id_tracker','frame_ambigui_tracker','tracking','visibilita','braccia_marginali','mani_marginali_confermate','sincronizzazione','offset_frame','ground_truth','predizioni','TP','FP','FN','precision','recall','f1','tiou_media_TP','MAE_START_s','MAE_POINTING_s','MAE_END_s','geometria','temporale','finestra_s','assenza_s','fusione_s','ingresso_s','uscita_s','gap_s','fasi']


def scrivi_riepilogo(path,righe):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=CAMPI)
        w.writeheader(); w.writerows(righe)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('--soggetti',nargs='+',required=True,help='solo soggetti autorizzati per lo sviluppo')
    p.add_argument('--registrazioni',nargs='+',help='nomi delle sottocartelle, es. 1 2')
    p.add_argument('--offset-frame-tempos',type=int,default=None)
    p.add_argument('--modello-pose',type=Path,default=Path(__file__).with_name('pose_landmarker_full.task'))
    p.add_argument('--output',type=Path,default=Path('risultati_batch_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    p.add_argument('--tracking',choices=['soggetto-unico','legacy'],default='soggetto-unico',help='ID logico stabile per un soggetto noto; legacy riproduce V2.3')
    p.add_argument('--visibilita',choices=['rigida','adattiva'],default='rigida',help='rigida: riferimento; adattiva solo per soggetto unico')
    p.add_argument('--temporale',choices=['legacy','finestra','isteresi'],default='finestra',help='legacy ripristina la stabilizzazione V2.5')
    p.add_argument('--finestra-s',type=float,default=.75)
    p.add_argument('--assenza-s',type=float,default=.65)
    p.add_argument('--fusione-s',type=float,default=.30)
    p.add_argument('--ingresso-s',type=float,default=.12)
    p.add_argument('--uscita-s',type=float,default=.22)
    p.add_argument('--gap-s',type=float,default=.80)
    p.add_argument('--geometria',choices=['baseline','i10'],default='baseline',help='i10: recupero indice dominante V2.7.2')
    p.add_argument('--fasi', choices=['originali','v274'], default='originali', help='v274: raffinamento offline START e POINTING')
    p.add_argument('--elenca',action='store_true',help='mostra i video senza analizzarli')
    a=p.parse_args()
    try:
        temporale = None if a.temporale == "legacy" else ParametriTempo(a.ingresso_s,a.uscita_s,a.assenza_s,a.gap_s,a.fusione_s,a.temporale,a.finestra_s)
    except ValueError as e:
        p.error(str(e))
    if temporale is not None and a.tracking != "soggetto-unico":
        p.error("Il nuovo filtro è sperimentato solo con tracking soggetto-unico")
    if a.geometria == 'i10' and (a.tracking != 'soggetto-unico' or a.visibilita != 'rigida'):
        p.error('i10 sperimentata solo su batch rigido a soggetto unico')
    if a.fasi == 'v274' and (a.tracking != 'soggetto-unico' or a.visibilita != 'rigida' or a.geometria != 'i10' or a.temporale != 'finestra'):
        p.error('v274 sperimentata con soggetto unico, visibilita rigida, i10 e finestra')
    dataset=a.dataset.resolve()
    try:
        video=seleziona_video(dataset,a.soggetti,a.registrazioni)
    except ValueError as e:
        p.error(str(e))
    for sog,v in video: print(v)
    print(f'{len(video)} video selezionati')
    if a.elenca: return
    if not a.modello_pose.is_file(): p.error(f'Modello mancante: {a.modello_pose}')
    output=a.output.resolve()
    if output == dataset or dataset in output.parents: p.error('Scegli una cartella output esterna al dataset')
    output.mkdir(parents=True,exist_ok=False)
    righe=[]
    for i,(sog,v) in enumerate(video,1):
        dest=output/v.relative_to(dataset).parent/v.stem
        dest.mkdir(parents=True,exist_ok=False)
        r=dict(soggetto=sog,video=str(v.relative_to(dataset)),stato='errore',nota='')
        print(f'\n[{i}/{len(video)}] {v}',flush=True)
        try:
            r.update(analizza_video(v,dest,a.modello_pose,a.offset_frame_tempos,a.tracking,a.visibilita,temporale,a.geometria))
            if a.fasi == 'v274':
                from fasi_v274 import applica_cartella
                applica_cartella(dest)
            r['fasi'] = a.fasi
            pred=leggi_triplette(dest/'registro.txt')
            r['predizioni']=len(pred)
            gt=v.parent/'visual_analysis.txt'
            altri=[x for x in v.parent.iterdir() if x.is_file() and x.name.startswith('video') and x.suffix.lower() in ('.avi','.mp4','.mov','.mkv')]
            if not gt.is_file() or len(altri)!=1:
                r.update(stato='senza_ground_truth',nota='visual_analysis.txt assente o non attribuibile univocamente')
            else:
                manuali=leggi_triplette(gt)
                # Evita confronti relativi/Unix o con file di un altro video.
                import json
                meta=json.loads((dest/'registro_sincronizzazione.json').read_text())
                from sincronizzazione import carica_tempos
                ma=carica_tempos(meta['file_tempos'],meta['numero_frame_video'],meta['offset_frame'])
                if any(g[0]<ma.timestamps[0]-.001 or g[2]>ma.timestamps[-1]+.001 for g in manuali):
                    raise ValueError('Ground truth fuori dai timestamp del video')
                r.update(valuta(manuali,pred))
                r['stato']='ok' if r['frame_letti']==r['frame_attesi'] and not r['frame_ambigui'] else 'da_verificare'
                if r['stato']!='ok': r['nota']='Frame mancanti o rilevamenti multipli/ambigui: controllare'
        except Exception as e:
            r.update(stato='errore',nota=str(e)); print(f'ERRORE: {e}',flush=True)
        righe.append(r)
        scrivi_riepilogo(output/'riepilogo.csv',righe)
    valutate=[r for r in righe if r['stato'] in ('ok','da_verificare') and 'TP' in r]
    if valutate:
        tp,fp,fn=(sum(r[k] for r in valutate) for k in ('TP','FP','FN'))
        print(f'\nTutti i video con metriche (inclusi da verificare): {len(valutate)}/{len(righe)}; TP={tp}, FP={fp}, FN={fn}')
        print(f'F1 micro complessivo: {2*tp/(2*tp+fp+fn):.2%}' if 2*tp+fp+fn else 'F1 non definito')
    valide=[r for r in righe if r['stato']=='ok']
    if valide:
        tp,fp,fn=(sum(r[k] for r in valide) for k in ('TP','FP','FN'))
        print(f'\nVideo valutati senza ambiguità: {len(valide)}/{len(righe)}; TP={tp}, FP={fp}, FN={fn}')
        print(f'F1 micro: {2*tp/(2*tp+fp+fn):.2%}' if 2*tp+fp+fn else 'F1 non definito')
    print(f'Riepilogo: {output / "riepilogo.csv"}')


if __name__=='__main__': main()
