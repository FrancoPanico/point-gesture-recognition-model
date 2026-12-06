"""V3.6 pilota multipersona: selezione prudente V3 + rilevatore V2.7.4.
Video locale; tempi relativi al primo frame. Nessuna modifica ai moduli esistenti.
"""
import argparse
import csv
import math
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace


def altre_pose_raw(raw, target):
    """Anche le pose prive di ID o descrittore valido sono rivali."""
    return [pl for pl in raw if pl is not target['pl']]


def chiudi_eventi(stato):
    # Stessa semantica della V2.7.4: chiusura forzata != fine gesto osservata.
    for mano, s in list(stato.stato.items()):
        stato.eventi.cambia(mano, s, None, s['ultimo_visto'], interrotto=True)
    stato.eventi.annotazioni.interrompi()
    stato.stato.clear()
    stato.eventi.chiudi()


def raffina_segmento(folder):
    """Usa lo stesso raffinamento V2.7.4, ma su secondi relativi al video.
    Il campo Unix originale resta vuoto nel CSV: non inventiamo un orario assoluto.
    Ogni segmento contiene solo frame consecutivi con target attivo.
    """
    import pandas as pd
    from batch import leggi_triplette
    from fasi_v274 import raffina
    path = folder / 'registro.txt'
    pred = leggi_triplette(path)
    if not pred:
        return 0
    raw = pd.read_csv(folder / 'registro_diagnostica.csv', low_memory=False)
    raw['timestamp_unix'] = raw['tempo_analisi_s']  # alias temporaneo in memoria
    q = pd.read_csv(folder / 'registro_qualita.csv')
    out, dettagli = raffina(pred, q, raw, 0.)
    (folder / 'registro_pre_raffinamento.txt').write_bytes(path.read_bytes())
    with (folder / 'registro_fasi_V2_7_4.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dettagli[0])); w.writeheader(); w.writerows(dettagli)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(f'{v:.9f} {lab}\n' for tr in out for v, lab in zip(tr, ('start','pointing','end'))), encoding='utf-8')
    tmp.replace(path)
    return len(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--rotazione', type=int, choices=[0,90,180,270], default=0)
    p.add_argument('--modello-pose', type=Path, default=Path(__file__).with_name('pose_landmarker_full.task'))
    p.add_argument('--output', type=Path, default=Path('risultati_V3_6_prova'))
    p.add_argument('--modalita', choices=['originale','superiore'], default='originale', help='originale: descrittore V2.7.4; superiore: controllo opzionale V3.2')
    args = p.parse_args()
    if not args.modello_pose.is_file(): p.error(f'Modello non trovato: {args.modello_pose}')
    if args.output.exists(): p.error('La cartella di output esiste: scegliere un nuovo nome.')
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
        cap.release(); p.error('Video non leggibile')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release(); p.error('FPS non validi: impossibile stimare i tempi')
    args.output.mkdir(parents=True, exist_ok=False)
    sel = SelezionePrudente()
    titolo = 'V3.6 | pointing del target (pilota)'
    segmenti = []
    ctx = None
    sessione_ctx = None
    ui = {'click': None}
    i = -1
    header = 92
    def mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            ui['click'] = (x,y)
    def chiudi_segmento():
        nonlocal ctx, sessione_ctx
        if ctx is not None:
            chiudi_eventi(ctx)
            ctx = None; sessione_ctx = None
    def apri_segmento(t):
        nonlocal ctx, sessione_ctx
        folder = args.output / f'segmento_{len(segmenti)+1:03d}'
        folder.mkdir()
        ev = Eventi(str(folder/'registro.csv'),fmt_video,0.,{'origine_unix': None, 'base_temporale':'secondi relativi al video', 'fps':fps,'modalita':'V3.6 multipersona','sessione_selezione':sel.sessione,'id_target':sel.pid,'inizio_segmento_s':t,'descrittore':args.modalita})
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
            fields = ['frame','tempo_s','sessione','target_id','stato','pose_raw','pose_tracciate','rivali_raw','mani_target','destra_grezzo','sinistra_grezzo','destra_stabile','sinistra_stabile','segmento','recuperi_auto']
            log=csv.DictWriter(f,fieldnames=fields); log.writeheader()
            cv2.namedWindow(titolo,cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback(titolo,mouse)
            pausa=True; esci=False
            while not esci:
                ok,raw=cap.read()
                if not ok: break
                i+=1; t=i/fps
                raw=ruota_frame(raw,args.rotazione)
                H,W=raw.shape[:2]; k=min(1.,1200/W,700/H)
                persone=multi.rileva(raw)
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
                log.writerow(dict(frame=i,tempo_s=f'{t:.9f}',sessione=sel.sessione,target_id=sel.pid,stato=stato,pose_raw=multi.numero_pose_raw,pose_tracciate=len(persone),rivali_raw=len(rivali),mani_target=sum(r.get('pts') is not None for r in record),destra_grezzo=grezzi.get('Destra','NON_OSSERVABILE'),sinistra_grezzo=grezzi.get('Sinistra','NON_OSSERVABILE'),destra_stabile=stabili.get('Destra','NON_OSSERVABILE'),sinistra_stabile=stabili.get('Sinistra','NON_OSSERVABILE'),segmento=segmenti[-1].name if ctx else '',recuperi_auto=sel.recuperi_auto)); f.flush()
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
                if k<1: img=cv2.resize(img,(round(W*k),round(H*k)))
                img=cv2.copyMakeBorder(img,header,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
                def mostra():
                    view=img.copy()
                    lines=[f'Frame {i} | {t:.2f} s | {stato} | target {sel.pid} | pose {multi.numero_pose_raw}',f"D: {stabili.get('Destra','NON_OSSERVABILE')}   S: {stabili.get('Sinistra','NON_OSSERVABILE')}",'SPACE pausa/play | click target in pausa | Q salva ed esci']
                    for j,line in enumerate(lines): cv2.putText(view,line,(8,22+26*j),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1,cv2.LINE_AA)
                    cv2.imshow(titolo,view)
                mostra()
                while True:
                    key=cv2.waitKey(35 if pausa else 1)&255
                    if key in (ord('q'),ord('Q'),27): esci=True; break
                    if key==32: pausa=not pausa
                    if ui['click'] is not None:
                        x,y=ui.pop('click'); ui['click']=None
                        if y>=header:
                            pid=clic_id((x/k,(y-header)/k),persone)
                            if pid is not None and sel.seleziona(pid,persone,t,i):
                                chiudi_segmento(); pausa=True
                                print(f'Target ID {pid} selezionato al frame {i}; SPACE per riprendere.')
                                # Non ricalcolare il frame già scritto; messaggio sulla GUI.
                                stato='SELEZIONATO (dal prossimo frame)'; mostra()
                    if not pausa: break
            chiudi_segmento()
    finally:
        try: chiudi_segmento()
        finally: cv2.destroyAllWindows(); cap.release()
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
    print(f'Risultati in {args.output.resolve()} | frame letti: {i+1}')

if __name__=='__main__':
    main()
