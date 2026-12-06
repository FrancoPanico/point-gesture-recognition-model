"""V4.3: percorso monosoggetto V2.7.4 e percorso multipersona V4.2 invariato."""
import csv
import json
from contextlib import ExitStack
from types import SimpleNamespace


def analizza_video(args, ui):
    if args.scenario == 'Monosoggetto':
        return analizza_monosoggetto(args, ui)
    if args.scenario == 'Multipersona':
        from motore_v42 import analizza_video as multipersona
        return multipersona(args, ui)
    raise ValueError(f'Scenario non riconosciuto: {args.scenario}')


def analizza_monosoggetto(args, ui):
    """Riproduce il ciclo batch V2.7.4 a soggetto unico con output GUI relativo.

    La presenza di una sola posa valida e' un'ipotesi del protocollo, non una
    verifica dell'identita'. Una posa ambigua interrompe lo stato del gesto,
    ma non blocca l'intera sessione. Nessuna selezione manuale in questa modalita'.
    """
    import cv2
    from persone import RilevatorePersone, descrivi_pose
    from batch import IdentitaBatch, leggi_triplette
    from stati_eventi import chiudi_eventi_aperti
    from rilevamento import analizza, mp_hands
    from geometria_sperimentale import recupera_record
    from temporale import ParametriTempo, aggiorna_stati_tempo
    from eventi import Eventi, fmt_video

    from tracking_v34 import ruota_frame
    from pointing_v36 import raffina_segmento
    from tempo_validazione_v42 import make_clock

    class RilevatoreMono(RilevatorePersone):
        # Stesse operazioni di RilevatorePersone.rileva; il conteggio raw
        # e' aggiunto unicamente per la diagnostica, non per la selezione.
        def rileva(self, frame):
            H, W = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            risultato = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
            self.numero_pose_raw = len(risultato.pose_landmarks)
            return self.tracker.aggiorna(descrivi_pose(risultato.pose_landmarks, W, H))

    if not args.modello_pose.is_file():
        raise FileNotFoundError(f'Modello non trovato: {args.modello_pose}')
    if args.output.exists():
        raise FileExistsError(f'Cartella gia esistente: {args.output}')
    param = ParametriTempo(.12, .22, .65, .80, .45, 'finestra', .75)
    identita = IdentitaBatch('soggetto-unico')
    fields = ['frame','tempo_s','tempo_video_s','sessione','target_id','stato','pose_raw','pose_tracciate','rivali_raw','mani_target','destra_grezzo','sinistra_grezzo','destra_stabile','sinistra_stabile','segmento','recuperi_auto']
    with ExitStack() as stack:
        cap = cv2.VideoCapture(args.video)
        stack.callback(cap.release)
        if not cap.isOpened():
            raise ValueError('Video non leggibile')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        clock = make_clock(fps, total, getattr(args,'tempos',None), getattr(args,'offset_frame_tempos',None))
        args.output.mkdir(parents=True, exist_ok=False)
        clock.save(args.output)
        folder = args.output/'segmento_001'
        folder.mkdir()
        multi = RilevatoreMono(args.modello_pose, 3)  # come nel batch originale
        stack.callback(multi.close)
        rit = stack.enter_context(mp_hands.Hands(static_image_mode=True,max_num_hands=1,min_detection_confidence=.4))
        pieno = stack.enter_context(mp_hands.Hands(static_image_mode=False,max_num_hands=2,model_complexity=1,min_detection_confidence=.6,min_tracking_confidence=.6))
        roi = stack.enter_context(mp_hands.Hands(static_image_mode=True,max_num_hands=2,min_detection_confidence=.35))
        ev = Eventi(str(folder/'registro.csv'),fmt_video,0.,dict(origine_unix=None,base_temporale=clock.kind,origine_acquisizione_unix=clock.origin,offset_frame=clock.offset,fps=fps,modalita='V4.3 monosoggetto V2.7.4',sessione_selezione=1,id_target=1,inizio_segmento_s=0.,descrittore='originale',geometria='i10',visibilita='rigida'))
        ev.annotazioni.gap_fusione = param.fusione
        ctx = SimpleNamespace(stato={},eventi=ev)
        stack.callback(ev.chiudi)
        stack.callback(chiudi_eventi_aperti,ctx)
        f = stack.enter_context((args.output/'tracking.csv').open('w',newline='',encoding='utf-8'))
        log = csv.DictWriter(f,fieldnames=fields); log.writeheader()
        i = 0; assenti = ambigui = accettati = 0
        while True:
            ok, raw = cap.read()
            if not ok: break
            if i >= total: raise ValueError('Piu frame decodificati di quelli dichiarati')
            t = clock.time(i)
            raw = ruota_frame(raw,args.rotazione)
            persone = multi.rileva(raw)
            target, cambio = identita.seleziona(persone)
            record=[]; corpo=[]; movimento={}; diag={}; grezzi={}; stabili={}
            if target is None:
                assenti += not persone; ambigui += bool(persone)
                stato = 'POSE_AMBIGUE' if persone else 'POSA_ASSENTE'
                # Identico reset del batch originale, mantenendo lo stesso
                # Eventi/Annotazioni e quindi epoche e registro globale.
                chiudi_eventi_aperti(ctx)
                ev.diagnostica_frame(i,t,identita.precedente,{}, {}, {})
            else:
                accettati += 1; stato = 'ATTIVA'
                if cambio: chiudi_eventi_aperti(ctx)
                record,corpo = analizza(raw,None,rit,pieno,roi,False,pl_selezionata=target['pl'],multipersona=True,altre_pose=[],movimento=movimento,diagnostica=diag,visibilita_adattiva=False)
                recupera_record(record,diag)
                for r in record:
                    r["bersaglio"] = None  # Campo storico CSV, nessun riconoscimento poster
                ev.annotazioni.aggiorna(t,movimento,record)
                grezzi={r['nome']:r['gesto'] for r in record}
                aggiorna_stati_tempo(ctx,record,t,param)
                stabili={r['nome']:r['gesto'] for r in record}
                ev.diagnostica_frame(i,t,target['id'],diag,grezzi,stabili)
            log.writerow(dict(frame=i,tempo_s=f'{t:.9f}',tempo_video_s=f'{i/fps:.9f}',sessione=1,target_id=identita.precedente,stato=stato,pose_raw=multi.numero_pose_raw,pose_tracciate=len(persone),rivali_raw=0,mani_target=sum(r.get('pts') is not None for r in record),destra_grezzo=grezzi.get('Destra','NON_OSSERVABILE'),sinistra_grezzo=grezzi.get('Sinistra','NON_OSSERVABILE'),destra_stabile=stabili.get('Destra','NON_OSSERVABILE'),sinistra_stabile=stabili.get('Sinistra','NON_OSSERVABILE'),segmento=folder.name,recuperi_auto=0)); f.flush()
            img = raw.copy()
            for q in persone:
                selected = target is not None and q['pl'] is target['pl']
                col=(55,220,75) if selected else (165,165,165)
                x1,y1,x2,y2=map(round,q['box']); cv2.rectangle(img,(x1,y1),(x2,y2),col,2)
                cv2.putText(img,'TARGET 1' if selected else 'POSA NON USATA',(x1,max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,col,2)
            for a,b in corpo: cv2.line(img,tuple(map(int,a)),tuple(map(int,b)),(55,220,75),2)
            for r in record:
                if r.get('pts') is not None:
                    col=(55,220,75) if r['gesto']=='Pointing' else (0,200,255)
                    for pt in r['pts']: cv2.circle(img,(round(pt.x),round(pt.y)),3,col,-1)
            stop = ui.presenta(img,dict(frame=i,tempo=t,totale=total,fps=fps,stato=stato,target=identita.precedente,pose=multi.numero_pose_raw,tempo_video=i/fps,base_temporale=clock.kind,durata_analisi=clock.end,destra=stabili.get('Destra','NON_OSSERVABILE'),sinistra=stabili.get('Sinistra','NON_OSSERVABILE')),lambda _:None)
            i += 1
            if stop: break
    # Il registro resta unico per riprodurre le epoche del batch V2.7.4.
    # In assenza totale di eventi, Annotazioni non crea necessariamente il TXT.
    (folder/'registro.txt').touch(exist_ok=True)
    with (args.output/'riepilogo.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['segmento','triplette','raffinamento','nota'])
        try:
            n=raffina_segmento(folder); w.writerow([folder.name,n,'v274' if n else 'nessun_evento',''])
        except Exception as exc:
            n=len(leggi_triplette(folder/'registro.txt')); w.writerow([folder.name,n,'non_applicato',str(exc)])
            print(f'Attenzione raffinamento: {exc}')
    (args.output/'motore_v43.json').write_text(json.dumps(dict(motore='V2.7.4 monosoggetto',frame_attesi=total,frame_letti=i,frame_accettati=accettati,frame_assenti=assenti,frame_ambigui=ambigui,cambi_id_logici=identita.cambi,cambi_id_tracker=identita.cambi_tracker,ipotesi='una sola persona di interesse; nessuna verifica di identita multipersona'),indent=2),encoding='utf-8')
    return args.output
