"""MediaPipe: ricerca della mano e classificazione dei gesti."""

from collections import namedtuple
from associazione_mani import recupera_mani
from visibilita import candidato_marginale, conferma_mano
import cv2
import math
import mediapipe as mp
from configurazione import (
    BRACCIA,
    INDICE_MCP,
    INDICE_TIP,
    POLSO,
    ROI_FATTORE,
    STACCO_ANGOLO_MIN,
    VISIBILITA_MIN, VISIBILITA_MARGINALE_MIN,
)
from geometria import (
    angolo_profondita,
    polso_relativo,
    braccio_dritto,
    corpo_visibile,
    dita_estese,
    angoli_dita,
    dita_estese_2d,
    estrai_corpo,
    geometria_busto,
    stacco_braccio,
    verso_camera,
    valuta_braccio_3d,
)


mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose

Punto = namedtuple("Punto", "x y z", defaults=[None])
RECUPERO_ROI = True

# ------------------------------ Rilevamento -------------------------------
def mano_da_ritaglio(hands_rit, rgb, centro, lato, polso_pose, esito=None):
    """Cerca la mano in un ritaglio ingrandito attorno al polso.
    Restituisce 21 Punto in coordinate del frame intero, oppure None."""
    H, W = rgb.shape[:2]
    lato = int(min(lato, W, H))
    x0 = int(max(0, min(centro[0] - lato / 2, W - lato)))
    y0 = int(max(0, min(centro[1] - lato / 2, H - lato)))
    ritaglio = rgb[y0:y0 + lato, x0:x0 + lato]
    inter = cv2.INTER_CUBIC if lato < 384 else cv2.INTER_AREA
    ritaglio = cv2.resize(ritaglio, (384, 384), interpolation=inter)

    ris = hands_rit.process(ritaglio)
    if not ris.multi_hand_landmarks:
        if esito is not None:
            esito["esito_ritaglio"] = "mano_non_trovata"
        return None
    pts = [Punto(x0 + p.x * lato, y0 + p.y * lato, p.z * lato) for p in ris.multi_hand_landmarks[0].landmark]
    if math.hypot(pts[0].x - polso_pose[0], pts[0].y - polso_pose[1]) > 0.3 * lato:
        if esito is not None:
            esito["esito_ritaglio"] = "polso_troppo_distante"
        return None
    if esito is not None:
        esito["esito_ritaglio"] = "trovata"
    return pts


def mani_da_roi(hands_roi, rgb, centro, lato):
    """Cerca fino a 2 mani in una zona quadrata ingrandita (es. attorno a tutta la persona).
    Restituisce una lista di mani, ognuna di 21 Punto in coordinate del frame intero."""
    H, W = rgb.shape[:2]
    lato = int(min(max(160, lato), W, H))
    x0 = int(max(0, min(centro[0] - lato / 2, W - lato)))
    y0 = int(max(0, min(centro[1] - lato / 2, H - lato)))
    ritaglio = rgb[y0:y0 + lato, x0:x0 + lato]
    dim = 640
    inter = cv2.INTER_CUBIC if lato < dim else cv2.INTER_AREA
    ritaglio = cv2.resize(ritaglio, (dim, dim), interpolation=inter)
    ris = hands_roi.process(ritaglio)
    if not ris.multi_hand_landmarks:
        return []
    return [[Punto(x0 + p.x * lato, y0 + p.y * lato, p.z * lato) for p in mano.landmark]
            for mano in ris.multi_hand_landmarks]


def analizza(frame, pose, hands_rit, hands_pieno, hands_roi, specchio,
             pl_selezionata=None, multipersona=False, altre_pose=(), movimento=None, diagnostica=None, visibilita_adattiva=False):
    """Restituisce (record, corpo).
    record: uno per lato (Sinistra/Destra). gesto: 'Pointing', 'Braccio teso' oppure 'Altro'
            (mano vista ma non in pointing, oppure braccio non staccato dal corpo).
    corpo: segmenti del corpo (testa esclusa) in pixel, lista vuota se il corpo non si vede.
    Pointing e Braccio teso valgono solo se il braccio e' staccato dal corpo."""
    H, W = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    record = []
    corpo = []
    pl = None   # landmark della posa, se il corpo e' stato trovato

    def nome_visto(anat):
        # In un'immagine specchiata destra e sinistra si scambiano
        if specchio:
            return "Destra" if anat == "Sinistra" else "Sinistra"
        return anat

    diag = diagnostica if diagnostica is not None else {}
    marginali = set()
    # Non attivare il recupero se sono presenti altre pose.
    visibilita_adattiva = visibilita_adattiva and multipersona and not altre_pose
    for nome in BRACCIA:
        diag[nome_visto(nome)] = {"stato_pose": "corpo_non_visibile", "origine_mano": "nessuna"}
    if multipersona or pose is not None:
        if multipersona:
            candidata = pl_selezionata
        else:
            ris_pose = pose.process(rgb)
            candidata = ris_pose.pose_landmarks.landmark if ris_pose.pose_landmarks else None
        if corpo_visibile(candidata):
            pl = candidata
            corpo = estrai_corpo(pl, W, H)

            mancanti = {}
            # Strada 1: per ogni braccio visibile, ritaglio ingrandito attorno al polso
            for nome_anat, (i_s, i_g, i_p) in BRACCIA.items():
                d = diag[nome_visto(nome_anat)]
                d.update(stato_pose="braccio_non_visibile",
                         vis_spalla=pl[i_s].visibility, vis_gomito=pl[i_g].visibility,
                         vis_polso=pl[i_p].visibility,
                         pose_xyz=[(pl[i].x, pl[i].y, pl[i].z) for i in (i_s,i_g,i_p)])
                marginale = min(pl[i].visibility or 0 for i in (i_s, i_g, i_p)) < VISIBILITA_MIN
                if marginale and not (visibilita_adattiva and candidato_marginale(pl,i_s,i_g,i_p)):
                    continue
                soglia = VISIBILITA_MARGINALE_MIN if marginale else VISIBILITA_MIN
                d["stato_pose"] = "braccio_marginale" if marginale else "braccio_visibile"
                if marginale:
                    d["esito_visibilita"] = "candidato"
                sp = (pl[i_s].x * W, pl[i_s].y * H)
                go = (pl[i_g].x * W, pl[i_g].y * H)
                po = (pl[i_p].x * W, pl[i_p].y * H)

                angolo = stacco_braccio(pl, W, H, i_s, po)
                # mano verso la camera: braccio accorciato in 2D ma in avanti in profondita'
                vc = verso_camera(pl, W, H, i_s, i_g, i_p, po, soglia)
                if movimento is not None and not marginale:
                    movimento[nome_visto(nome_anat)] = (angolo, vc, polso_relativo(pl, W, H, i_s, i_p))
                staccato = angolo >= STACCO_ANGOLO_MIN or vc
                # "Braccio teso" (senza vedere la mano) e' piu' severo: dritto e ben staccato
                teso = braccio_dritto(sp, go, po) and angolo >= STACCO_ANGOLO_MIN + 20
                staccato, teso = valuta_braccio_3d(pl,W,H,i_s,i_g,i_p,staccato,teso,d,visibilita_min=soglia)
                avambraccio = math.hypot(po[0] - go[0], po[1] - go[1])
                lato = max(160, int(2.2 * avambraccio))
                centro = (po[0] + 0.35 * (po[0] - go[0]), po[1] + 0.35 * (po[1] - go[1]))
                pts = mano_da_ritaglio(hands_rit, rgb, centro, lato, po, d)
                d.update(angolo_stacco=angolo, angolo_z=angolo_profondita(pl,W,H,i_s,i_p,soglia))

                if marginale:
                    _, _, lung = geometria_busto(pl,W,H)
                    j = 16 if i_p == 15 else 15
                    rivale = (pl[j].x*W,pl[j].y*H)
                    # No pointing o braccio teso basati soltanto su Pose marginale.
                    if (pts is None or not conferma_mano(pts,po,rivale,lung)
                            or not d.get("gomito_3d") or d.get("motivo_braccio") == "3d_non_disponibile"):
                        d["esito_visibilita"] = "non_confermato"
                        continue
                    d["esito_visibilita"] = "mano_confermata"
                    marginali.add(nome_visto(nome_anat))

                if multipersona and pts is not None and not marginale:
                    # La mano deve essere associabile al polso selezionato, non a un altro corpo.
                    polso_mano = (pts[POLSO].x, pts[POLSO].y)
                    _, _, lung = geometria_busto(pl, W, H)
                    d = math.dist(polso_mano, po)
                    rivali = [math.dist(polso_mano, (q[j].x * W, q[j].y * H))
                              for q in (pl, *altre_pose) for j in (15, 16)
                              if not (q is pl and j == i_p) and q[j].visibility >= VISIBILITA_MIN]
                    if d > .35 * lung or any(v < d + .08 * lung for v in rivali):
                        pts = None
                        diag[nome_visto(nome_anat)]["esito_ritaglio"] = "associazione_rifiutata"
                if pts is not None:
                    diag[nome_visto(nome_anat)]["origine_mano"] = "ritaglio_polso"
                    indice, altre = dita_estese(pts)
                    if indice and not altre and staccato:
                        gesto = "Pointing"
                    elif teso and indice:
                        gesto = "Braccio teso"
                    else:
                        gesto = "Altro"
                    punta = pts[INDICE_TIP]
                elif teso:
                    mancanti[i_p] = (nome_anat, sp, go, po, teso, staccato, vc, i_s)
                    gesto = "Braccio teso"
                    punta = Punto(*po)
                else:
                    mancanti[i_p] = (nome_anat, sp, go, po, teso, staccato, vc, i_s)
                    continue

                record.append({
                    "nome": nome_visto(nome_anat), "gesto": gesto, "pts": pts, "braccio": teso,
                    "staccato": staccato, "spalla": sp, "verso_camera": vc,
                    "angolo_z": angolo_profondita(pl, W, H, i_s, i_p, soglia),
                    "arto": (sp, go, po), "base": go, "punta": (punta.x, punta.y),
                })

            # V2.1: secondo ritaglio sul soggetto selezionato. Nessuna mano
            # viene attribuita senza un polso Pose affidabile e non ambiguo.
            if multipersona and RECUPERO_ROI and mancanti:
                _, _, lung = geometria_busto(pl, W, H)
                punti = [(pl[i].x * W, pl[i].y * H) for i in (11,12,13,14,15,16,23,24)
                         if (pl[i].visibility or 0) >= VISIBILITA_MIN]
                xs, ys = zip(*punti)
                centro = ((min(xs)+max(xs))/2, (min(ys)+max(ys))/2)
                lato = max(160, max(max(xs)-min(xs), max(ys)-min(ys)) + .7*lung)
                mani = mani_da_roi(hands_roi, rgb, centro, lato)
                polsi = {(n,j): (q[j].x * W,q[j].y * H)
                         for n,q in enumerate((pl,*altre_pose)) for j in (15,16)
                         if (q[j].visibility or 0) >= VISIBILITA_MIN}
                occupate = {}
                for r in record:
                    if r["pts"] is not None:
                        j = next(j for anat, (_,_,j) in BRACCIA.items() if nome_visto(anat)==r["nome"])
                        occupate[0,j] = (r["pts"][0].x,r["pts"][0].y)
                # Se un altro soggetto ha polsi non visibili, non forzare
                # il recupero: una mano potrebbe appartenergli.
                incerto = any((q[j].visibility or 0) < VISIBILITA_MIN
                              for q in (pl,*altre_pose) for j in (15,16))
                recuperate = {} if incerto else recupera_mani(mani, polsi, occupate, lung)
                for i_p, dati in mancanti.items():
                    nome_anat, sp, go, po, teso, staccato, vc, i_s = dati
                    nome = nome_visto(nome_anat)
                    d = diag[nome]
                    d["mani_roi"] = len(mani)
                    pts = recuperate.get((0,i_p))
                    d["esito_roi"] = ("recuperata" if pts is not None else
                                      "polso_rivale_non_visibile" if incerto else "non_associata")
                    if pts is None:
                        continue
                    d["origine_mano"] = "roi_persona"
                    indice, altre = dita_estese(pts)
                    gesto = ("Pointing" if indice and not altre and staccato else
                             "Braccio teso" if teso and indice else "Altro")
                    # Sostituisce l'eventuale record provvisorio del medesimo braccio.
                    record = [r for r in record if r["nome"] != nome]
                    record.append(dict(nome=nome, gesto=gesto, pts=pts, braccio=teso,
                        staccato=staccato, spalla=sp, verso_camera=vc,
                        angolo_z=angolo_profondita(pl,W,H,i_s,i_p), arto=(sp,go,po),
                        base=go, punta=(pts[INDICE_TIP].x,pts[INDICE_TIP].y)))

            # Strada 2: la posa a volte sbaglia il braccio (persona seduta, di profilo, mano
            # alzata): cerco le mani anche in una zona ingrandita attorno a tutta la persona
            if not multipersona and sum(1 for r in record if r["pts"] is not None) < 2:
                centro_sp, giu, lung = geometria_busto(pl, W, H)
                centro_busto = centro_sp + giu * lung / 2
                for pts in mani_da_roi(hands_roi, rgb, centro_busto, max(ROI_FATTORE * lung, 320)):
                    polso = (pts[POLSO].x, pts[POLSO].y)
                    doppia = any(r["pts"] is not None and
                                 math.hypot(polso[0] - r["pts"][POLSO].x,
                                            polso[1] - r["pts"][POLSO].y) < 0.25 * lung
                                 for r in record)
                    if doppia:
                        continue
                    # lato = spalla piu' vicina alla mano
                    d_sx = math.hypot(polso[0] - pl[11].x * W, polso[1] - pl[11].y * H)
                    d_dx = math.hypot(polso[0] - pl[12].x * W, polso[1] - pl[12].y * H)
                    i_s, nome_anat = (11, "Sinistra") if d_sx <= d_dx else (12, "Destra")
                    i_g, i_p = (13, 15) if i_s == 11 else (14, 16)
                    vc = verso_camera(pl, W, H, i_s, i_g, i_p, polso)
                    staccato = stacco_braccio(pl, W, H, i_s, polso) >= STACCO_ANGOLO_MIN or vc
                    if min(pl[i].visibility or 0 for i in (i_s,i_g,i_p)) >= VISIBILITA_MIN:
                        polso_pose = (pl[i_p].x*W,pl[i_p].y*H)
                        if math.dist(polso,polso_pose) <= .35*lung:
                            staccato, _ = valuta_braccio_3d(pl,W,H,i_s,i_g,i_p,staccato,False)
                    indice, altre = dita_estese(pts)
                    record.append({
                        "nome": nome_visto(nome_anat),
                        "gesto": "Pointing" if (indice and not altre and staccato) else "Altro",
                        "pts": pts, "braccio": False, "arto": None, "staccato": staccato,
                        "spalla": (pl[i_s].x * W, pl[i_s].y * H), "verso_camera": vc,
                        "base": (pts[INDICE_MCP].x, pts[INDICE_MCP].y),
                        "punta": (pts[INDICE_TIP].x, pts[INDICE_TIP].y),
                    })

    # Strada 3: corpo non visibile (persona molto vicina, es. webcam): mani sull'immagine intera
    if pl is None and not multipersona:
        ris = hands_pieno.process(rgb)
        if ris.multi_hand_landmarks:
            for mano, info in zip(ris.multi_hand_landmarks, ris.multi_handedness):
                pts = [Punto(p.x * W, p.y * H, p.z * W) for p in mano.landmark]
                sinistra = info.classification[0].label == "Left"
                if not specchio:  # MediaPipe presume un'immagine specchiata
                    sinistra = not sinistra
                nome = "Sinistra" if sinistra else "Destra"
                indice, altre = dita_estese(pts)
                record = [r for r in record if r["nome"] != nome]
                record.append({
                    "nome": nome, "gesto": "Pointing" if (indice and not altre) else "Altro",
                    "pts": pts, "braccio": False, "arto": None, "staccato": True,
                    "base": (pts[INDICE_MCP].x, pts[INDICE_MCP].y),
                    "punta": (pts[INDICE_TIP].x, pts[INDICE_TIP].y),
                })

    # Una mano marginale non può duplicare una mano già attribuita con Pose affidabile.
    if marginali:
        _, _, lung = geometria_busto(pl,W,H)
        affidabili = [r for r in record if r["nome"] not in marginali and r["pts"] is not None]
        for r in list(record):
            if r["nome"] in marginali and r["pts"] is not None and any(
                math.dist((r["pts"][0].x,r["pts"][0].y),(a["pts"][0].x,a["pts"][0].y)) < .20*lung
                for a in affidabili):
                record.remove(r)
                diag[r["nome"]]["esito_visibilita"] = "duplicato_rifiutato"
                diag[r["nome"]]["origine_mano"] = "nessuna"
    # Un solo record per lato: vince il gesto piu' significativo
    priorita = {"Pointing": 0, "Braccio teso": 1, "Altro": 2}
    migliori = {}
    for r in record:
        v = migliori.get(r["nome"])
        if v is None or priorita[r["gesto"]] < priorita[v["gesto"]]:
            migliori[r["nome"]] = r
    for nome, r in migliori.items():
        d = diag[nome]
        d["gesto_geometrico"] = r["gesto"]
        pts = r.get("pts")
        if pts is not None:
            if d["origine_mano"] == "nessuna":
                d["origine_mano"] = "roi_o_frame_intero"
            d["indice_esteso"], d["altre_estese"] = dita_estese(pts)
            d["mano_xyz"] = [tuple(p) for p in pts]
            d["angoli_dita_3d"] = angoli_dita(pts)
            d["indice_esteso_2d"], d["altre_estese_2d"] = dita_estese_2d(pts)
    return list(migliori.values()), corpo
