"""Adapter grafico V4.2: ciclo di analisi derivato da pointing_v36.py.
Il motore non importa Tk e la UI non modifica soglie o landmark.
"""
import csv
import math
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from pointing_v36 import altre_pose_raw, chiudi_eventi, raffina_segmento


def analizza_video(args, ui):
    if not args.modello_pose.is_file():
        raise FileNotFoundError(f'Modello non trovato: {args.modello_pose}')
    if args.output.exists():
        raise FileExistsError(f'Cartella già esistente: {args.output}')
    import cv2
    from tracking_v34 import RilevatoreDiagnostico, SelezionePrudente, clic_id, ruota_frame
    from rilevamento import analizza, mp_hands
    from geometria_sperimentale import recupera_record
    from temporale import ParametriTempo, aggiorna_stati_tempo
    from eventi import Eventi, fmt_video

    from batch import leggi_triplette

    param = ParametriTempo(.12,.22,.65,.80,.45,'finestra',.75)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        cap.release(); raise ValueError('Video non leggibile')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release(); raise ValueError('FPS non validi')
    from tempo_validazione_v42 import make_clock
    total=max(0,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    try: clock=make_clock(fps,total,getattr(args,"tempos",None),getattr(args,"offset_frame_tempos",None))
    except Exception:
        cap.release(); raise
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        clock.save(args.output)
    except Exception:
        cap.release(); raise
    sel = SelezionePrudente()
    segmenti = []
    ctx = None
    sessione_ctx = None
    i = -1
    def chiudi_segmento():
        nonlocal ctx, sessione_ctx
        if ctx is not None:
            chiudi_eventi(ctx)
            ctx = None; sessione_ctx = None
    def apri_segmento(t):
        nonlocal ctx, sessione_ctx
        folder = args.output / f'segmento_{len(segmenti)+1:03d}'
        folder.mkdir()
        ev = Eventi(str(folder/'registro.csv'),fmt_video,0.,{'origine_unix': None, 'base_temporale':clock.kind, 'origine_acquisizione_unix':clock.origin, 'offset_frame':clock.offset, 'fps':fps,'modalita':'V3.6 multipersona','sessione_selezione':sel.sessione,'id_target':sel.pid,'inizio_segmento_s':t,'descrittore':args.modalita})
        ev.annotazioni.gap_fusione = param.fusione
        ctx = SimpleNamespace(stato={},eventi=ev)
        sessione_ctx = sel.sessione
        segmenti.append(folder)
    try:
        with ExitStack() as stack:
            stack.callback(cap.release)
            multi = RilevatoreDiagnostico(args.modello_pose,3,args.modalita)
            stack.callback(multi.close)
            rit = stack.enter_context(mp_hands.Hands(static_image_mode=True,max_num_hands=1,min_detection_confidence=.4))
            pieno = stack.enter_context(mp_hands.Hands(static_image_mode=False,max_num_hands=2,model_complexity=1,min_detection_confidence=.6,min_tracking_confidence=.6))
            roi = stack.enter_context(mp_hands.Hands(static_image_mode=True,max_num_hands=2,min_detection_confidence=.35))
            f = stack.enter_context((args.output/'tracking.csv').open('w',newline='',encoding='utf-8'))
            fields = ['frame','tempo_s','tempo_video_s','sessione','target_id','stato','pose_raw','pose_tracciate','rivali_raw','mani_target','destra_grezzo','sinistra_grezzo','destra_stabile','sinistra_stabile','segmento','recuperi_auto']
            log=csv.DictWriter(f,fieldnames=fields); log.writeheader()
            esci=False
            total=max(0,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            while not esci:
                ok,raw=cap.read()
                if not ok: break
                i+=1; t=clock.time(i)
                raw=ruota_frame(raw,args.rotazione)
                H,W=raw.shape[:2]
                persone=multi.rileva(raw)
                # Monosoggetto: inizializzazione automatica solo con una posa univoca.
                mono = getattr(args, 'scenario', 'Multipersona') == 'Monosoggetto'
                if mono and multi.numero_pose_raw > 1:
                    stato = sel.blocca('PIU_PERSONE_RILEVATE') if sel.pid is not None else 'PIU_PERSONE_RILEVATE'
                else:
                    if mono and sel.pid is None and multi.numero_pose_raw == 1 and len(persone) == 1 and persone[0]['id'] is not None:
                        sel.seleziona(persone[0]['id'],persone,t,i)
                    stato=sel.aggiorna(persone,t,i)
                # Processare ciascun frame una sola volta. Selezione fatta in pausa vale dal frame successivo.
                if ctx is not None and (stato!='ATTIVA' or sessione_ctx!=sel.sessione): chiudi_segmento()
                target=next((x for x in persone if x['id']==sel.pid and sel.pid is not None),None) if stato=='ATTIVA' else None
                record=[]; corpo=[]; movimento={}; diag={}; grezzi={}; stabili={}; rivali=[]
                if target is not None:
                    if ctx is None: apri_segmento(t)
                    rivali=altre_pose_raw(multi.pose_raw,target)
                    record,corpo=analizza(raw,None,rit,pieno,roi,False,pl_selezionata=target['pl'],multipersona=True,altre_pose=rivali,movimento=movimento,diagnostica=diag,visibilita_adattiva=False)
                    recupera_record(record,diag)
                    for r in record:
                        r["bersaglio"] = None  # Campo storico CSV, nessun riconoscimento poster
                    ctx.eventi.annotazioni.aggiorna(t,movimento,record)
                    grezzi={r['nome']:r['gesto'] for r in record}
                    aggiorna_stati_tempo(ctx,record,t,param)
                    stabili={r['nome']:r['gesto'] for r in record}
                    ctx.eventi.diagnostica_frame(i,t,sel.pid,diag,grezzi,stabili)
                log.writerow(dict(frame=i,tempo_s=f'{t:.9f}',tempo_video_s=f'{i/fps:.9f}',sessione=sel.sessione,target_id=sel.pid,stato=stato,pose_raw=multi.numero_pose_raw,pose_tracciate=len(persone),rivali_raw=len(rivali),mani_target=sum(r.get('pts') is not None for r in record),destra_grezzo=grezzi.get('Destra','NON_OSSERVABILE'),sinistra_grezzo=grezzi.get('Sinistra','NON_OSSERVABILE'),destra_stabile=stabili.get('Destra','NON_OSSERVABILE'),sinistra_stabile=stabili.get('Sinistra','NON_OSSERVABILE'),segmento=segmenti[-1].name if ctx else '',recuperi_auto=sel.recuperi_auto)); f.flush()
                img=raw.copy()
                for q in persone:
                    col=(55,220,75) if q is target else (165,165,165)
                    x1,y1,x2,y2=map(round,q['box']); cv2.rectangle(img,(x1,y1),(x2,y2),col,2)
                    cv2.putText(img,f"ID {q['id'] if q['id'] is not None else '?'}",(x1,max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,col,2)
                for a,b in corpo:
                    cv2.line(img,tuple(map(int,a)),tuple(map(int,b)),(55,220,75),2)
                for r in record:
                    pts=r.get('pts')
                    if pts is not None:
                        col=(55,220,75) if r['gesto']=='Pointing' else (0,200,255)
                        for pt in pts: cv2.circle(img,(round(pt.x),round(pt.y)),3,col,-1)
                def seleziona(punto):
                    if mono and multi.numero_pose_raw != 1: return None
                    pid=clic_id(punto,persone)
                    if pid is not None and sel.seleziona(pid,persone,t,i):
                        chiudi_segmento()
                        return pid
                    return None
                esci = ui.presenta(img, dict(frame=i, tempo=t, totale=total, fps=fps,
                    stato=stato, target=sel.pid, pose=multi.numero_pose_raw,
                    tempo_video=i/fps, base_temporale=clock.kind, durata_analisi=clock.end,
                    destra=stabili.get('Destra','NON_OSSERVABILE'),
                    sinistra=stabili.get('Sinistra','NON_OSSERVABILE')), seleziona)
            chiudi_segmento()
    finally:
        try: chiudi_segmento()
        finally: cap.release()
    # Raffinamento separato per ogni tratto attivo: niente fusione attraverso perdite o cambi.
    with (args.output/'riepilogo.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['segmento','triplette','raffinamento','nota'])
        for folder in segmenti:
            try:
                n=raffina_segmento(folder); w.writerow([folder.name,n,'v274' if n else 'nessun_evento',''])
            except Exception as exc:
                # Conserva comunque il registro originale e segnala il problema.
                n=len(leggi_triplette(folder/'registro.txt'))
                w.writerow([folder.name,n,'non_applicato',str(exc)])
                print(f'Attenzione {folder.name}: {exc}')
    return args.output

