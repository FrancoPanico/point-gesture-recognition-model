"""Pose multipersona e associazione temporale conservativa degli ID."""
from pathlib import Path
import math


def descrivi_pose(poses, W, H):
    persone = []
    for pl in poses:
        if min(pl[i].visibility or 0 for i in (11, 12)) < .5:
            continue
        sp = [(pl[i].x * W, pl[i].y * H) for i in (11, 12)]
        centro = tuple((sp[0][j] + sp[1][j]) / 2 for j in (0, 1))
        scala = max(20., math.dist(*sp))
        if min(pl[i].visibility or 0 for i in (23, 24)) >= .5:
            anca = tuple(sum(getattr(pl[i], a) for i in (23, 24)) * d / 2
                         for a, d in (("x", W), ("y", H)))
            scala = max(scala, math.dist(centro, anca))
        punti = [(p.x * W, p.y * H) for p in pl if (p.visibility or 0) >= .5]
        margine = .12 * scala
        box = (max(0, min(p[0] for p in punti) - margine),
               max(0, min(p[1] for p in punti) - margine),
               min(W - 1, max(p[0] for p in punti) + margine),
               min(H - 1, max(p[1] for p in punti) + margine))
        persone.append(dict(pl=pl, centro=centro, scala=scala, box=box))
    return sorted(persone, key=lambda p: p['centro'][0])


class TrackerPersone:
    """ID locali alla riproduzione, non identificazione biometrica."""
    def __init__(self, max_assenza=12):
        self.max_assenza = max_assenza
        self.reset()

    def reset(self):
        self.tracce = {}
        self.prossimo_id = 1

    def aggiorna(self, persone):
        # Associazione reciproca: in caso di ambiguità non forzare un ID.
        costi = {}
        for pid, t in self.tracce.items():
            for i, p in enumerate(persone):
                scala = max(t['scala'], p['scala'])
                pred = tuple(t['centro'][j] + t['vel'][j] * min(t['assente'] + 1, 3)
                             for j in (0, 1))
                costo = math.dist(pred, p['centro']) / scala
                costo += .25 * abs(math.log(p['scala'] / t['scala']))
                if costo <= .8:
                    costi[pid, i] = costo
        assegnati = {}
        for pid in self.tracce:
            opzioni = sorted((c, i) for (a, i), c in costi.items() if a == pid)
            if not opzioni or (len(opzioni) > 1 and opzioni[1][0] - opzioni[0][0] < .20):
                continue
            c, i = opzioni[0]
            rivali = sorted((v, a) for (a, b), v in costi.items() if b == i)
            if rivali[0][1] == pid and (len(rivali) == 1 or rivali[1][0] - c >= .20):
                assegnati[i] = pid
        visibili = []
        for i, p in enumerate(persone):
            pid = assegnati.get(i)
            if pid is None:
                if any(b == i for a, b in costi):
                    # Ambiguo: conserva la posa per escluderne le mani, ma non attribuire ID.
                    visibili.append(dict(p, id=None))
                    continue
                pid = self.prossimo_id
                self.prossimo_id += 1
            t = self.tracce.get(pid)
            vel = (0., 0.) if t is None else tuple(
                .5 * t['vel'][j] + .5 * (p['centro'][j] - t['centro'][j]) / (t['assente'] + 1)
                for j in (0, 1))
            self.tracce[pid] = dict(p, vel=vel, assente=0)
            visibili.append(dict(p, id=pid))
        presenti = {p['id'] for p in visibili}
        for pid in list(self.tracce):
            if pid not in presenti:
                self.tracce[pid]['assente'] += 1
                if self.tracce[pid]['assente'] > self.max_assenza:
                    del self.tracce[pid]
        return visibili


class RilevatorePersone:
    def __init__(self, modello, numero):
        import mediapipe as mp
        self.mp = mp
        modello = Path(modello)
        if not modello.is_file():
            raise FileNotFoundError(f"Modello mancante: {modello}. Segui le istruzioni nel README.")
        vision = mp.tasks.vision
        self.detector = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(modello)),
                running_mode=vision.RunningMode.IMAGE, num_poses=numero,
                min_pose_detection_confidence=.5, min_pose_presence_confidence=.5))
        self.tracker = TrackerPersone()

    def rileva(self, frame):
        import cv2
        H, W = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        risultato = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        return self.tracker.aggiorna(descrivi_pose(risultato.pose_landmarks, W, H))

    def reset(self):
        self.tracker.reset()

    def close(self):
        self.detector.close()
