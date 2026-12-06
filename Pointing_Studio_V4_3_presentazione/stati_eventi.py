"""Helper estratti senza modifiche funzionali dalla vecchia App; nessuna GUI o poster."""
from collections import Counter, deque
from configurazione import FRAME_SMOOTHING, TOLLERANZA_ASSENZA, GESTI_ATTIVI
from geometria import direzione

def chiudi_eventi_aperti(self):
    if self.eventi is None:
        return
    for nome in list(self.stato):
        self.eventi.cambia(nome, self.stato[nome], None, self.stato[nome]["ultimo_visto"], interrotto=True)
    self.eventi.annotazioni.interrompi()
    self.stato = {}

def aggiorna_stati_legacy(self, record, t):
    viste = set()
    for r in record:
        nome = r["nome"]
        viste.add(nome)
        s = self.stato.setdefault(nome, {"storico": deque(maxlen=FRAME_SMOOTHING),
                                         "storico_bers": deque(maxlen=FRAME_SMOOTHING),
                                         "gesto": None, "bersaglio": "",
                                         "inizio": 0.0, "direz": "", "assente": 0,
                                         "ultimo_visto": t})
        s["assente"] = 0
        s["ultimo_visto"] = t
        s["storico"].append(r["gesto"])
        stabile = Counter(s["storico"]).most_common(1)[0][0]
        r["gesto"] = stabile
        r["direz"] = ""
        bers = ""
        if stabile in GESTI_ATTIVI:
            r["direz"] = direzione(r["punta"][0] - r["base"][0], r["punta"][1] - r["base"][1])
            s["storico_bers"].append(r.get("bersaglio") or "")
            bers = Counter(s["storico_bers"]).most_common(1)[0][0]
        else:
            s["storico_bers"].clear()
        r["bersaglio"] = bers
        evento = stabile if stabile in GESTI_ATTIVI else None
        if evento != s["gesto"] or (evento and bers != s.get("bersaglio", "")):
            self.eventi.cambia(nome, s, evento, t, r["direz"], r["braccio"], bers)

    for nome in list(self.stato):
        if nome not in viste:
            self.stato[nome]["assente"] += 1
            if self.stato[nome]["assente"] > TOLLERANZA_ASSENZA:
                self.eventi.cambia(nome, self.stato[nome], None, self.stato[nome]["ultimo_visto"], interrotto="assenza")
                del self.stato[nome]
