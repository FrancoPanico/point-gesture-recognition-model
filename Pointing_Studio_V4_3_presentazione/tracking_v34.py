"""V3.4a: pointing del target, diagnostica frame per frame.
Riusa tracking e associazione V3.3.1, geometria e filtro V2.7.4.
Non produce ancora triplette di eventi.
"""
import argparse
import csv
import math
import json
from collections import namedtuple
from pathlib import Path
import time

from persone import RilevatorePersone, descrivi_pose
from configurazione import SEGMENTI_CORPO, BRACCIA, STACCO_ANGOLO_MIN, VISIBILITA_MIN
from geometria import (corpo_visibile, stacco_braccio, verso_camera, braccio_dritto,
                       valuta_braccio_3d, angolo_profondita, polso_relativo,
                       dita_estese, dita_estese_2d, angoli_dita)
from geometria_sperimentale import recupera_record
from temporale import ParametriTempo, FiltroFinestra

Punto = namedtuple('Punto', 'x y z')

class ManoXY(list):
    """Interfaccia XY invariata per associazione, XYZ separati per geometria."""
    def __init__(self, xyz):
        self.xyz = [Punto(*p) for p in xyz]
        super().__init__((p.x,p.y) for p in self.xyz)


def converti_mano(landmark, x0, y0, W, H):
    # z di Hands e' in unita' della larghezza del suo input, relativa alla mano.
    return ManoXY((x0+p.x*W, y0+p.y*H, p.z*W) for p in landmark)


def classifica_target(target, attivo, mani, associazioni, fonti, W, H):
    """Geometria rigida V2.7.4; nessun nuovo rilevamento o fallback libero."""
    risultati = []
    for lato,(s,g,w) in BRACCIA.items():
        d = dict(lato=lato, grezzo='NON_OSSERVABILE', stato_pose='soggetto_assente',
                 origine_mano='nessuna', mano_xyz=None, pose_xyz=None)
        risultati.append(d)
        if not attivo or target is None:
            continue
        pl = target['pl']
        if not corpo_visibile(pl):
            d['stato_pose']='corpo_non_visibile'; continue
        d.update(stato_pose='braccio_non_visibile',
                 vis_spalla=pl[s].visibility, vis_gomito=pl[g].visibility,
                 vis_polso=pl[w].visibility,
                 pose_xyz=[(pl[j].x,pl[j].y,pl[j].z) for j in (s,g,w)])
        if not all((pl[j].visibility or 0)>=VISIBILITA_MIN and
                   all(math.isfinite(v) for v in (pl[j].x,pl[j].y,pl[j].z))
                   for j in (s,g,w)):
            continue
        d['stato_pose']='braccio_visibile'
        sp,go,po=[(pl[j].x*W,pl[j].y*H) for j in (s,g,w)]
        ang=stacco_braccio(pl,W,H,s,po)
        vc=verso_camera(pl,W,H,s,g,w,po,VISIBILITA_MIN)
        st=ang>=STACCO_ANGOLO_MIN or vc
        te=braccio_dritto(sp,go,po) and ang>=STACCO_ANGOLO_MIN+20
        st,te=valuta_braccio_3d(pl,W,H,s,g,w,st,te,d,visibilita_min=VISIBILITA_MIN)
        d.update(angolo_stacco=ang, angolo_z=angolo_profondita(pl,W,H,s,w,VISIBILITA_MIN),
                 verso_camera=vc, polso_relativo=polso_relativo(pl,W,H,s,w),
                 braccio_teso=te)
        accettate=[r for r in associazioni if r['esito']=='target' and
                   r['polso']['id']==target['id'] and r['polso']['lato']==lato]
        if len(accettate)!=1:
            # Una posa da sola non conferma pointing, ne' vota non-pointing.
            continue
        i=accettate[0]['mano']; pts=mani[i].xyz
        if len(pts)!=21 or not all(math.isfinite(v) for p in pts for v in p):
            continue
        indice,altre=dita_estese(pts)
        gesto='Pointing' if indice and not altre and st else ('Braccio teso' if te and indice else 'Altro')
        d.update(origine_mano=fonti[i], mano_xyz=pts, indice_esteso=indice,
                 altre_estese=altre, angoli_dita_3d=angoli_dita(pts),
                 gesto_geometrico=gesto)
        d['indice_esteso_2d'],d['altre_estese_2d']=dita_estese_2d(pts)
        r={'nome':lato,'gesto':gesto}
        recupera_record([r],{lato:d})
        d['grezzo']=r['gesto']
    return risultati


class FiltroTarget:
    """Finestra .75 s della baseline; nessun voto per mani mancanti.
    Reset a ogni nuova selezione o perdita della persona. Nessuna predizione
    mostrata come valida se non c'e' una mano associata in quel frame.
    """
    def __init__(self):
        self.p=ParametriTempo(metodo='finestra',finestra=.75,assenza=.65,gap=.80,fusione=.45)
        self.reset()
    def reset(self):
        self.sessione=None; self.filtri={}; self.ultimo={}
    def aggiorna(self, risultati,t,sessione,attivo):
        if not attivo or self.sessione!=sessione:
            self.reset()
        if attivo: self.sessione=sessione
        for d in risultati:
            lato=d['lato']; grezzo=d['grezzo']; d['stabile']='NON_OSSERVABILE'
            if not attivo: continue
            if lato in self.ultimo and t-self.ultimo[lato]>self.p.assenza+1e-8:
                self.filtri.pop(lato,None); self.ultimo.pop(lato,None)
            if grezzo=='NON_OSSERVABILE': continue
            if lato not in self.filtri: self.filtri[lato]=FiltroFinestra(self.p)
            d['stabile']=self.filtri[lato].aggiorna(t,grezzo)
            self.ultimo[lato]=t
        return risultati



def ruota_frame(frame, gradi):
    import cv2
    if gradi == 0:
        return frame
    return cv2.rotate(frame, {90: cv2.ROTATE_90_CLOCKWISE,
                              180: cv2.ROTATE_180,
                              270: cv2.ROTATE_90_COUNTERCLOCKWISE}[gradi])


def prossimita_pose(persone):
    """Diagnostica, non prova che due pose appartengano alla stessa persona."""
    distanze = [math.dist(p['centro'], q['centro']) / max(p['scala'], q['scala'])
                for i, p in enumerate(persone) for q in persone[i+1:]]
    return min(distanze, default=None), sum(d < .25 for d in distanze)


def descrivi_pose_superiore(poses, W, H):
    """Centro e scala solo dalle spalle; box di selezione testa e tronco alto.
    I landmark originali non vengono modificati. Nessuna dipendenza da anche,
    gambe, polsi o gomiti per l'associazione degli ID.
    """
    persone = []
    for pl in poses:
        def valido(i):
            p = pl[i]
            return ((p.visibility or 0) >= .5 and
                    math.isfinite(p.x) and math.isfinite(p.y))
        if not all(valido(i) for i in (11, 12)):
            continue
        sp = [(pl[i].x * W, pl[i].y * H) for i in (11, 12)]
        centro = tuple((sp[0][j] + sp[1][j]) / 2 for j in (0, 1))
        larghezza = math.dist(*sp)
        if larghezza < 10:
            continue  # spalle quasi coincidenti: geometria non affidabile
        scala = max(20., 1.25 * larghezza)
        punti = sp + [(pl[i].x * W, pl[i].y * H)
                      for i in (0, 7, 8) if valido(i)]
        margine = .20 * scala
        x1 = max(0., min(x for x, y in punti) - margine)
        y1 = max(0., min(min(y for x, y in punti) - margine,
                         centro[1] - .70 * scala))
        x2 = min(W - 1., max(x for x, y in punti) + margine)
        y2 = min(H - 1., max(max(y for x, y in punti) + margine,
                             centro[1] + .65 * scala))
        if x1 >= x2 or y1 >= y2:
            continue
        persone.append(dict(pl=pl, centro=centro, scala=scala,
                            box=(x1,y1,x2,y2)))
    return sorted(persone, key=lambda p: p['centro'][0])


class RilevatoreDiagnostico(RilevatorePersone):
    def __init__(self, modello, numero, modalita="superiore", copri_da=None):
        super().__init__(modello, numero)
        self.modalita = modalita
        self.copri_da = copri_da

    def rileva(self, frame):
        import cv2
        H, W = frame.shape[:2]
        input_pose = frame
        if self.copri_da is not None:
            input_pose = frame.copy()
            input_pose[round(H*self.copri_da):] = 0
        rgb = cv2.cvtColor(input_pose, cv2.COLOR_BGR2RGB)
        risultato = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        self.pose_raw = risultato.pose_landmarks
        self.numero_pose_raw = len(self.pose_raw)
        descrittore = descrivi_pose_superiore if self.modalita == "superiore" else descrivi_pose
        persone = descrittore(risultato.pose_landmarks, W, H)
        self.distanza_min, self.coppie_vicine = prossimita_pose(persone)
        return self.tracker.aggiorna(persone)


class SelezionePrudenteOriginale:
    """Blocco della persona: dopo perdita o vicinanza critica serve conferma umana.
    Gli ID del tracker sono ipotesi geometriche, non identificazione certa.
    """
    def __init__(self):
        self.pid = None
        self.sospesa = False
        self.motivo = ""
        self.sessione = 0

    @staticmethod
    def vicine(p, persone):
        # Prossimita dei centri delle spalle rispetto alla scala del busto.
        # Soglia diagnostica prudenziale, non calibrata sui video multipersona.
        return any(q is not p and math.dist(p['centro'], q['centro']) <
                   .55 * max(p['scala'], q['scala']) for q in persone)

    def seleziona(self, pid, persone):
        p = next((p for p in persone if p['id'] == pid and pid is not None), None)
        if p is None or self.vicine(p, persone):
            return False
        self.pid = pid
        self.sospesa = False
        self.motivo = ''
        self.sessione += 1
        return True

    def aggiorna(self, persone):
        if self.pid is None:
            return 'SELEZIONA'
        if self.sospesa:
            return self.motivo
        p = next((p for p in persone if p['id'] == self.pid), None)
        if p is None:
            self.sospesa, self.motivo = True, 'PERSA_O_AMBIGUA'
        elif self.vicine(p, persone):
            self.sospesa, self.motivo = True, 'INCROCIO_POSSIBILE'
        return self.motivo if self.sospesa else 'ATTIVA'


class SelezionePrudente(SelezionePrudenteOriginale):
    """Mantiene il target durante una lacuna breve, senza inventare pose.
    Riprende solo lo stesso ID dopo 3 osservazioni coerenti; una possibile
    interferenza o un timeout impongono una nuova selezione manuale.
    """
    def __init__(self):
        super().__init__()
        self.ancora = None
        self.ultimo_t = None
        self.attesa = False
        self.conferme = 0
        self.recuperi_auto = 0
        self.ultimo_frame = None
        self.stato_corrente = 'SELEZIONA'

    def seleziona(self, pid, persone, t=None, frame=None):
        if not super().seleziona(pid, persone):
            return False
        self.ancora = next(p for p in persone if p['id'] == pid)
        self.ultimo_t = t
        self.ultimo_frame = frame
        self.attesa = False
        self.conferme = 0
        self.stato_corrente = 'ATTIVA'
        return True

    def blocca(self, motivo):
        self.sospesa = True
        self.attesa = False
        self.conferme = 0
        self.motivo = self.stato_corrente = motivo
        return motivo

    def aggiorna(self, persone, t, frame):
        if self.pid is None:
            return 'SELEZIONA'
        if self.sospesa:
            return self.motivo
        # Non contare due volte lo stesso frame (ad esempio in pausa).
        if frame == self.ultimo_frame:
            return self.stato_corrente
        self.ultimo_frame = frame
        p = next((p for p in persone if p['id'] == self.pid), None)
        if not self.attesa and p is not None:
            if self.vicine(p, persone):
                return self.blocca('INCROCIO_POSSIBILE')
            self.ancora, self.ultimo_t = p, t
            self.stato_corrente = 'ATTIVA'
            return self.stato_corrente
        if self.ancora is None or self.ultimo_t is None or t-self.ultimo_t > .40:
            return self.blocca('PERSA_O_AMBIGUA')
        a = self.ancora
        # Se una posa rivale e' vicina alla precedente posizione, non fare
        # recupero automatico: il solo ID non e' una prova di identita'.
        if any(q is not p and math.dist(q['centro'], a['centro']) <
               .55 * max(q['scala'], a['scala']) for q in persone):
            return self.blocca('INCROCIO_POSSIBILE')
        self.attesa = True
        if p is None:
            self.conferme = 0
        else:
            rapporto = p['scala'] / a['scala']
            if (self.vicine(p, persone) or not .75 <= rapporto <= 1.33 or
                math.dist(p['centro'], a['centro']) > .35 * a['scala']):
                return self.blocca('PERSA_O_AMBIGUA')
            self.conferme += 1
            if self.conferme >= 3:
                self.recuperi_auto += 1
                self.attesa = False
                self.conferme = 0
                self.ancora, self.ultimo_t = p, t
                self.stato_corrente = 'ATTIVA'
                return self.stato_corrente
        self.stato_corrente = 'ATTESA_BREVE'
        return self.stato_corrente


def clic_id(punto, persone):
    candidati = [p for p in persone if p['id'] is not None and
                 p['box'][0] <= punto[0] <= p['box'][2] and
                 p['box'][1] <= punto[1] <= p['box'][3]]
    candidati.sort(key=lambda p: math.dist(punto, p['centro']))
    if not candidati:
        return None
    if len(candidati) > 1 and (math.dist(punto, candidati[1]['centro']) -
                               math.dist(punto, candidati[0]['centro'])) < .2 * candidati[0]['scala']:
        return None
    return candidati[0]['id']



def associa_mani_visibili(mani, polsi, target_id, scala, attivo):
    """Associazione diagnostica conservativa in pixel. Nessuna classificazione gesti.
    polsi: lista di dict con chiave univoca, id, lato, xy, arto_ok.
    mani: lista di 21 landmark in pixel. Le mani senza associazione restano ignote.
    """
    risultati = []
    for i, mano in enumerate(mani):
        xy = (mano[0][0], mano[0][1])
        r = dict(mano=i, xy=xy, esito='nessun_polso', polso=None, distanza=None, margine=None)
        risultati.append(r)
        if not all(map(math.isfinite, xy)) or not polsi:
            continue
        candidati = sorted(((math.dist(xy, q['xy']), j, q) for j,q in enumerate(polsi)), key=lambda a:a[0])
        d, _, q = candidati[0]
        r['polso'] = q
        if not attivo or target_id is None or not scala or scala <= 0:
            r['esito'] = 'target_non_attivo'
            continue
        r['distanza'] = d / scala
        r['margine'] = (candidati[1][0]-d)/scala if len(candidati)>1 else None
        if d > .35 * scala:
            r['esito'] = 'troppo_distante'
        elif r['margine'] is not None and r['margine'] < .08:
            r['esito'] = 'polsi_ambigui'
        elif q['id'] != target_id:
            r['esito'] = 'altra_persona' if q['id'] is not None else 'persona_ambigua'
        elif not q['arto_ok']:
            r['esito'] = 'arto_non_affidabile'
        else:
            r['esito'] = 'target'
    # Due mani contendono lo stesso polso: non scegliere arbitrariamente.
    for r in risultati:
        if r['esito'] == 'target' and sum(a['polso'] is not None and a['polso']['chiave']==r['polso']['chiave'] and a['esito'] in ('target','polso_conteso') for a in risultati)>1:
            r['esito'] = 'polso_conteso'
    return risultati


def polsi_della_scena(pose_raw, persone, W, H, copri_da=None):
    """Include come rivali anche le pose senza ID o scartate dal descrittore."""
    def visibile(p):
        return ((p.visibility or 0)>=.5 and math.isfinite(p.x) and math.isfinite(p.y)
                and 0 <= p.x <= 1 and 0 <= p.y <= 1
                and (copri_da is None or p.y < copri_da))
    polsi = []
    for n, pl in enumerate(pose_raw):
        pid = next((p['id'] for p in persone if p['pl'] is pl), None)
        for lato, (s,g,w) in {'Sinistra':(11,13,15),'Destra':(12,14,16)}.items():
            if not visibile(pl[w]):
                continue
            polsi.append(dict(chiave=(n,w), id=pid, lato=lato,
                              xy=(pl[w].x*W,pl[w].y*H),
                              arto_ok=all(visibile(pl[j]) for j in (s,g,w))))
    return polsi


def roi_polso(xy, scala, W, H):
    """Quadrato attorno al polso in pixel originali; bordi ritagliati."""
    x, y = xy
    if not all(map(math.isfinite, (x, y, scala))) or scala <= 0:
        return None
    r = max(48., .75 * scala)
    x1, y1 = max(0, math.floor(x-r)), max(0, math.floor(y-r))
    x2, y2 = min(W, math.ceil(x+r)), min(H, math.ceil(y+r))
    return (x1,y1,x2,y2) if x2-x1 >= 32 and y2-y1 >= 32 else None


def stessa_mano(a, b, scala):
    """Deduplica prudente usando polso e centro delle nocche."""
    if len(a) < 21 or len(b) < 21:
        return False
    if not all(math.isfinite(v) for pts in (a,b) for pt in pts for v in pt):
        return False
    d = sum(math.dist(a[i], b[i]) for i in (0,5,9,13,17))/5
    return d < max(8., .12*scala)


def recupera_mani_roi(img, mani_globali, polsi, target_id, scala, attivo, detector_roi, enabled=True):
    """Prova ROI solo sui polsi target mancanti. Non inventa landmark.
    Ogni proposta deve superare la stessa associazione globale della V3.3,
    essere assegnata proprio al polso che ha generato la ROI e non duplicare
    una mano gia presente. Nessuna modifica alle soglie di associazione.
    """
    base = associa_mani_visibili(mani_globali, polsi, target_id, scala, attivo)
    mani = list(mani_globali)
    fonti = ['globale']*len(mani)
    stats = dict(mani_globali=len(mani), target_globali=sum(r['esito']=='target' for r in base), roi_tentate=0, roi_rilevate=0, roi_aggiunte=0)
    if not enabled or not attivo or not scala or target_id is None:
        return mani, fonti, stats
    import cv2
    H,W = img.shape[:2]
    occupati = {r['polso']['chiave'] for r in base if r['esito']=='target'}
    for q in polsi:
        if q['id'] != target_id or not q['arto_ok'] or q['chiave'] in occupati:
            continue
        box = roi_polso(q['xy'],scala,W,H)
        if box is None:
            continue
        x1,y1,x2,y2 = box
        stats['roi_tentate'] += 1
        crop = img[y1:y2,x1:x2]
        # Ridimensionamento isotropo; coordinate riportate al frame originale.
        k = 320/max(crop.shape[:2])
        ww,hh = max(1,round(crop.shape[1]*k)),max(1,round(crop.shape[0]*k))
        crop = cv2.resize(crop,(ww,hh),interpolation=cv2.INTER_CUBIC if k>1 else cv2.INTER_AREA)
        result = detector_roi.process(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
        proposte = []
        for m in (result.multi_hand_landmarks or []):
            stats['roi_rilevate'] += 1
            pts = converti_mano(m.landmark,x1,y1,x2-x1,y2-y1)
            if len(pts)!=21 or not all(math.isfinite(v) for pt in pts for v in pt):
                continue
            if not (x1 <= pts[0][0] < x2 and y1 <= pts[0][1] < y2):
                continue
            r = associa_mani_visibili([pts],polsi,target_id,scala,attivo)[0]
            if r['esito']!='target' or r['polso']['chiave']!=q['chiave']:
                continue
            if any(stessa_mano(pts,b,scala) for b in mani):
                continue
            if not any(stessa_mano(pts,b,scala) for b in proposte):
                proposte.append(pts)
        if len(proposte)!=1:
            continue  # non scegliere arbitrariamente tra due mani
        prova = associa_mani_visibili(mani+[proposte[0]],polsi,target_id,scala,attivo)
        if prova[-1]['esito']!='target':
            continue
        # Non degradare una mano target gia accettata.
        prima = associa_mani_visibili(mani,polsi,target_id,scala,attivo)
        if any(a['esito']=='target' and b['esito']!='target' for a,b in zip(prima,prova)):
            continue
        mani.append(proposte[0]); fonti.append('roi'); occupati.add(q['chiave'])
        stats['roi_aggiunte'] += 1
    return mani, fonti, stats


def main():
    import cv2
    import mediapipe as mp
    p = argparse.ArgumentParser(description='V3.4a: classificazione del pointing della sola persona selezionata')
    p.add_argument('--video', help='Video locale; senza argomento usa la webcam')
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--rotazione', type=int, choices=[0,90,180,270], default=0,
                   help='Rotazione oraria dei frame dopo decodifica, prima di MediaPipe')
    p.add_argument('--modello-pose', default=str(Path(__file__).with_name('pose_landmarker_full.task')))
    p.add_argument('--output', default='tracking_v34.csv')
    p.add_argument('--modalita', choices=['originale','superiore'], default='superiore')
    p.add_argument('--copri-da', type=float, default=None,
                   help='Oscura la parte inferiore del frame prima di Pose, frazione di altezza (solo test)')
    p.add_argument('--output-mani', default=None, help='CSV delle associazioni delle mani')
    p.add_argument('--no-roi', action='store_true', help='Disabilita recupero ROI (controllo)')
    args = p.parse_args()
    if args.copri_da is not None and not 0.1 <= args.copri_da <= 0.95:
        p.error("--copri-da deve essere compreso tra 0.1 e 0.95")
    out = Path(args.output)
    out_mani = Path(args.output_mani) if args.output_mani else out.with_name(out.stem + '_mani.csv')
    out_gesti = out.with_name(out.stem + '_gesti.csv')
    if out_gesti.exists() or out_gesti.resolve() in (out.resolve(),out_mani.resolve()):
        p.error('Scegli un nuovo output per il CSV dei gesti')
    if out.resolve()==out_mani.resolve() or out_mani.exists():
        p.error('Scegli un nuovo percorso distinto per il CSV delle mani')
    if out.exists():
        p.error(f'{out} esiste gia: scegli un altro --output (nessun sovrascritto)')
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        cap.release()
        p.error('Impossibile aprire la sorgente')
    detector = None
    hands = None
    hands_roi = None
    nome = 'V3.4a | Pointing del TARGET'
    header_h = 118
    sel = SelezionePrudente()
    stato = {'persone': [], 'pausa': False, 'click': None, 'review': False}
    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            stato['click'] = (x, y)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.
    i = -1
    frame = None
    t0 = time.monotonic()
    stato_log = 'SELEZIONA'
    try:
        detector = RilevatoreDiagnostico(args.modello_pose, 3, args.modalita, args.copri_da)
        hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=6, min_detection_confidence=.5)
        if not args.no_roi:
            hands_roi = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=.5)
        cv2.namedWindow(nome, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(nome, mouse)
        out.parent.mkdir(parents=True, exist_ok=True)
        out_mani.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x', newline='', encoding='utf-8') as stream, out_mani.open('x', newline='', encoding='utf-8') as hm, out_gesti.open('x', newline='', encoding='utf-8') as hg:
            fields = ['frame','tempo_s','azione','sessione_selezione','id_selezionato',
                      'stato','numero_pose','id_pose','centro_x','centro_y','scala',
                      'box_x1','box_y1','box_x2','box_y2','rotazione_gradi',
                      'numero_pose_raw','numero_id_validi','distanza_min_normalizzata',
                      'coppie_centri_vicini','recuperi_auto','modalita','copri_da']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            campi_mani = ['frame','tempo_s','azione','sessione_selezione','id_selezionato','stato_target','pose_raw','polsi_visibili','mani_rilevate','mano','polso_x','polso_y','id_proposto','lato_proposto','distanza_norm','margine_norm','esito','mani_target','fonte','mani_globali','target_globali','roi_tentate','roi_rilevate','roi_aggiunte']
            writer_mani = csv.DictWriter(hm, fieldnames=campi_mani)
            writer_mani.writeheader()
            campi_gesti = ['frame','tempo_s','sessione_selezione','id_selezionato','stato_target','lato','grezzo','stabile','stato_pose','origine_mano','vis_spalla','vis_gomito','vis_polso','pose_xyz','mano_xyz','angoli_dita_3d','indice_esteso','altre_estese','angolo_stacco','angolo_z','verso_camera','polso_relativo','braccio_compatibile','braccio_teso','motivo_braccio','recupero_geometrico','W','H']
            wg=csv.DictWriter(hg,fieldnames=campi_gesti,extrasaction='ignore'); wg.writeheader()
            filtro=FiltroTarget()
            gesti=[]
            mani = []
            mani_globali = []
            fonti = []
            stats = {}
            input_mani = None
            polsi = []
            associazioni = []
            def valuta_mani(azione):
                nonlocal associazioni, mani, fonti, stats
                target = next((q for q in stato['persone'] if q['id']==sel.pid and sel.pid is not None), None)
                mani, fonti, stats = recupera_mani_roi(input_mani, mani_globali, polsi, sel.pid, target['scala'] if target else None, stato_log=='ATTIVA', hands_roi, not args.no_roi)
                associazioni = associa_mani_visibili(mani, polsi, sel.pid, target['scala'] if target else None, stato_log=='ATTIVA')
                comuni = dict(frame=i,tempo_s=round(t,6),azione=azione,sessione_selezione=sel.sessione,id_selezionato=sel.pid,stato_target=stato_log,pose_raw=detector.numero_pose_raw,polsi_visibili=len(polsi),mani_rilevate=len(mani),mani_target=sum(r['esito']=='target' for r in associazioni), **stats)
                for r in associazioni:
                    q=r['polso'] or {}
                    writer_mani.writerow(dict(comuni,mano=r['mano'],fonte=fonti[r['mano']],polso_x=r['xy'][0],polso_y=r['xy'][1],id_proposto=q.get('id'),lato_proposto=q.get('lato'),distanza_norm=r['distanza'],margine_norm=r['margine'],esito=r['esito']))
                if not associazioni:
                    writer_mani.writerow(dict(comuni,esito='nessuna_mano'))
                hm.flush()
            def registra(azione):
                persone = stato['persone']
                for q in persone or [None]:
                    row = dict(frame=i, tempo_s=round(t, 6), azione=azione,
                               sessione_selezione=sel.sessione, id_selezionato=sel.pid,
                               stato=stato_log, numero_pose=len(persone),
                               rotazione_gradi=args.rotazione, numero_pose_raw=detector.numero_pose_raw,
                               numero_id_validi=sum(q['id'] is not None for q in persone),
                               distanza_min_normalizzata=detector.distanza_min,
                               coppie_centri_vicini=detector.coppie_vicine, recuperi_auto=sel.recuperi_auto,
                               modalita=args.modalita, copri_da=args.copri_da)
                    if q is not None:
                        row.update(zip(['id_pose','centro_x','centro_y','scala','box_x1',
                                        'box_y1','box_x2','box_y2'],
                                       [q['id'],*q['centro'],q['scala'],*q['box']]))
                    writer.writerow(row)
                stream.flush()
            while True:
                if frame is None or not stato['pausa']:
                    ok, raw = cap.read()
                    if not ok:
                        print('Fine video o sorgente non disponibile.'); break
                    i += 1
                    raw = ruota_frame(raw, args.rotazione)
                    t = i/fps if args.video else time.monotonic()-t0
                    # Tracking sui frame originali; ridimensionamento solo per la GUI.
                    persone = detector.rileva(raw)
                    h, w = raw.shape[:2]
                    k = min(1., 1200/w, 740/h)
                    frame = cv2.resize(raw,(max(1,round(w*k)),max(1,round(h*k)))) if k<1 else raw
                    # Conversione esatta a coordinate di visualizzazione per clic e disegno.
                    sx, sy = frame.shape[1]/w, frame.shape[0]/h
                    stato['persone'] = persone
                    prima = stato_log
                    stato_log = sel.aggiorna(persone, t, i)
                    registra('frame')
                    input_mani = raw.copy() if args.copri_da is not None else raw
                    if args.copri_da is not None:
                        input_mani[round(h*args.copri_da):] = 0
                    risultato_mani = hands.process(cv2.cvtColor(input_mani,cv2.COLOR_BGR2RGB))
                    mani_globali = [converti_mano(m.landmark,0,0,w,h) for m in (risultato_mani.multi_hand_landmarks or [])]
                    polsi = polsi_della_scena(detector.pose_raw,persone,w,h,args.copri_da)
                    valuta_mani('frame')
                    target=next((q for q in persone if sel.pid is not None and q['id']==sel.pid),None)
                    gesti=filtro.aggiorna(classifica_target(target,stato_log=='ATTIVA',mani,associazioni,fonti,w,h),t,sel.sessione,stato_log=='ATTIVA')
                    for d in gesti:
                        row=dict(d,frame=i,tempo_s=round(t,6),sessione_selezione=sel.sessione,id_selezionato=sel.pid,stato_target=stato_log,W=w,H=h)
                        for campo in ('pose_xyz','mano_xyz','angoli_dita_3d','polso_relativo'):
                            if row.get(campo) is not None: row[campo]=json.dumps(row[campo])
                        wg.writerow(row)
                    hg.flush()
                    if args.video and ((sel.pid is None and prima == 'SELEZIONA' and any(q['id'] is not None for q in persone) and not stato['review']) or
                        (prima in ('ATTIVA','ATTESA_BREVE') and stato_log not in ('ATTIVA','ATTESA_BREVE'))):
                        stato['pausa'] = True
                        stato['review'] = True
                persone = stato['persone']
                vis = frame.copy()
                if args.copri_da is not None:
                    vis[round(vis.shape[0]*args.copri_da):] = 0
                for q in persone:
                    attiva = stato_log == 'ATTIVA' and q['id'] == sel.pid
                    c = (50,210,70) if attiva else ((30,170,255) if q['id'] is None or (stato_log == 'ATTESA_BREVE' and q['id'] == sel.pid) else (165,165,165))
                    x1,y1,x2,y2 = q['box']
                    cv2.rectangle(vis,(round(x1*sx),round(y1*sy)),(round(x2*sx),round(y2*sy)),c,2)
                    pl=q['pl']
                    for a,b in SEGMENTI_CORPO:
                        if args.copri_da is not None and max(pl[a].y,pl[b].y) >= args.copri_da:
                            continue
                        if min(pl[a].visibility or 0,pl[b].visibility or 0)>=.5:
                            cv2.line(vis,(round(pl[a].x*vis.shape[1]),round(pl[a].y*vis.shape[0])),
                                     (round(pl[b].x*vis.shape[1]),round(pl[b].y*vis.shape[0])),c,2)
                    label = 'ID '+str(q['id']) if q['id'] is not None else 'AMBIGUO'
                    if attiva: label += ' | TARGET'
                    cv2.putText(vis,label,(max(0,round(x1*sx)),max(18,round(y1*sy)-5)),cv2.FONT_HERSHEY_SIMPLEX,.6,c,2)
                for r in associazioni:
                    pts = mani[r['mano']]
                    colore = (50,210,70) if r['esito']=='target' else ((165,165,165) if r['esito']=='altra_persona' else (30,170,255))
                    for a,b in mp.solutions.hands.HAND_CONNECTIONS:
                        pa,pb=pts[a],pts[b]
                        if not all(map(math.isfinite,(*pa,*pb))): continue
                        cv2.line(vis,(round(pa[0]*sx),round(pa[1]*sy)),(round(pb[0]*sx),round(pb[1]*sy)),colore,2)
                    x,y=r['xy']
                    if all(map(math.isfinite,(x,y))):
                        cv2.circle(vis,(round(x*sx),round(y*sy)),5,colore,-1)
                        etichetta = 'TARGET '+r['polso']['lato'] if r['esito']=='target' else ('ALTRO' if r['esito']=='altra_persona' else '?')
                        if fonti[r['mano']]=='roi': etichetta += ' ROI'
                        cv2.putText(vis,etichetta,(max(0,round(x*sx)),max(18,round(y*sy)-8)),cv2.FONT_HERSHEY_SIMPLEX,.45,colore,1)
                header = vis[:1].repeat(header_h, axis=0).copy()
                header[:] = 20
                cv2.putText(header,f'Frame {i} | Pose {detector.numero_pose_raw}/{len(persone)} | {stato_log}',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.6,(235,235,235),1)
                n_target = sum(r['esito']=='target' for r in associazioni)
                cv2.putText(header,f'ID validi: {sum(q["id"] is not None for q in persone)} | Coppie vicine: {detector.coppie_vicine} | Rec: {sel.recuperi_auto} | Rot: {args.rotazione} | Mani: {len(mani)} / target: {n_target} (ROI +{stats.get("roi_aggiunte",0)})',(10,46),cv2.FONT_HERSHEY_SIMPLEX,.5,(235,235,235),1)
                cv2.putText(header,'Click: seleziona | SPACE: pausa/riprendi | M: marca errore | Q: esci',(10,70),cv2.FONT_HERSHEY_SIMPLEX,.45,(235,235,235),1)
                labels={'Pointing':'POINTING','Braccio teso':'BRACCIO TESO','Altro':'NO POINTING','NON_OSSERVABILE':'NON OSSERVABILE'}
                testo=' | '.join(f"{d['lato']}: {labels[d['stabile']]} (raw: {labels[d['grezzo']]})" for d in gesti)
                cv2.putText(header,testo,(10,99),cv2.FONT_HERSHEY_SIMPLEX,.48,(50,210,70) if any(d['stabile']=='Pointing' for d in gesti) else (235,235,235),1)
                cv2.imshow(nome,cv2.vconcat([header,vis]))
                key = cv2.waitKey(20 if stato['pausa'] else 1)&255
                if key in (ord('q'),27): break
                if stato['click'] is not None:
                    x,y = stato.pop('click'); stato['click'] = None
                    pid = clic_id((x/sx,(y-header_h)/sy),persone) if y >= header_h else None
                    if sel.seleziona(pid,persone,t,i):
                        stato_log = sel.aggiorna(persone, t, i)
                        registra('selezione_manuale')
                        valuta_mani('selezione_manuale')
                        filtro.reset()
                        gesti=[]  # il nuovo target viene classificato dal frame successivo
                    else:
                        print('Selezione non valida o persone troppo vicine; riprova quando sono separate.')
                if key==32: stato['pausa']=not stato['pausa']
                if key==ord('m'):
                    registra('errore_segnalato')
                    valuta_mani('errore_segnalato')
    finally:
        cap.release()
        if hands_roi is not None: hands_roi.close()
        if hands is not None: hands.close()
        if detector is not None: detector.close()
        cv2.destroyAllWindows()
    print(f'Registro: {out.resolve()}\nRegistro mani: {out_mani.resolve()}\nRegistro gesti: {out_gesti.resolve()}')

if __name__ == '__main__':
    main()
