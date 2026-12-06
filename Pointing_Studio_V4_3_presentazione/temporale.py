"""Filtro temporale V2.6. Soglie in secondi, indipendenti dagli FPS."""
from dataclasses import dataclass
import math
from collections import Counter, deque
from configurazione import GESTI_ATTIVI

@dataclass(frozen=True)
class ParametriTempo:
    ingresso: float = .12
    uscita: float = .22
    assenza: float = .25
    gap: float = .5
    fusione: float = .0
    metodo: str = "isteresi"
    finestra: float = .50

    def __post_init__(self):
        if any(not math.isfinite(x) or x < 0 for x in (self.ingresso,self.uscita,self.assenza,self.fusione)) or not math.isfinite(self.gap) or self.gap <= 0:
            raise ValueError('Soglie temporali non valide')
        if self.metodo not in ('isteresi','finestra') or not math.isfinite(self.finestra) or self.finestra <= 0:
            raise ValueError('Metodo o finestra non validi')

class FiltroTempo:
    def __init__(self, parametri):
        self.p = parametri
        self.stabile = 'Altro'
        self.candidato = None
        self.da = None
        self.ultimo = None

    def aggiorna(self, t, grezzo):
        if self.ultimo is not None and not 0 < t-self.ultimo <= self.p.gap+1e-8:
            self.candidato = self.da = None
            self.stabile = 'Altro'
        self.ultimo = t
        cambia = (grezzo == 'Pointing') != (self.stabile == 'Pointing')
        if cambia:
            candidato = grezzo == 'Pointing'
            if self.candidato != candidato:
                self.candidato, self.da = candidato, t
            soglia = self.p.ingresso if candidato else self.p.uscita
            if t-self.da >= soglia-1e-8:
                self.stabile = grezzo
                self.candidato = self.da = None
        else:
            self.candidato = self.da = None
            self.stabile = grezzo
        return self.stabile

    def mancante(self):
        self.candidato = self.da = None


class FiltroFinestra:
    """Maggioranza delle osservazioni disponibili nell'ultima finestra in secondi."""
    def __init__(self, parametri):
        self.p = parametri
        self.storico = deque()

    def aggiorna(self, t, grezzo):
        if self.storico and not 0 < t-self.storico[-1][0] <= self.p.gap+1e-8:
            self.storico.clear()
        self.storico.append((t,grezzo))
        while self.storico and t-self.storico[0][0] > self.p.finestra+1e-8:
            self.storico.popleft()
        return Counter(g for _,g in self.storico).most_common(1)[0][0]

    def mancante(self):
        pass # nessun voto per una osservazione assente


def aggiorna_stati_tempo(contesto, record, t, parametri):
    """Stesso contratto di App._aggiorna_stati, per batch monosoggetto."""
    viste = set()
    for r in record:
        nome = r['nome']; viste.add(nome)
        s = contesto.stato.get(nome)
        if s is not None and t-s['ultimo_visto'] > min(parametri.assenza,parametri.gap)+1e-8:
            contesto.eventi.cambia(nome,s,None,s['ultimo_visto'],interrotto='assenza')
            del contesto.stato[nome]; s = None
        if s is None:
            s = dict(filtro=(FiltroTempo(parametri) if parametri.metodo == "isteresi" else FiltroFinestra(parametri)),gesto=None,bersaglio='',inizio=t,direz='',ultimo_visto=t)
            contesto.stato[nome] = s
        stabile = s['filtro'].aggiorna(t,r['gesto'])
        s['ultimo_visto'] = t
        r['gesto'] = stabile
        evento = stabile if stabile in GESTI_ATTIVI else None
        if 'punta' in r and 'base' in r and evento:
            from geometria import direzione
            r['direz'] = direzione(r['punta'][0]-r['base'][0],r['punta'][1]-r['base'][1])
        else:
            r['direz'] = ''
        r['bersaglio'] = ''
        if evento != s['gesto']:
            contesto.eventi.cambia(nome,s,evento,t,r['direz'],r.get('braccio',False),'')
    for nome in list(contesto.stato):
        if nome not in viste:
            s = contesto.stato[nome]; s['filtro'].mancante()
            if t-s['ultimo_visto'] > min(parametri.assenza,parametri.gap)+1e-8:
                contesto.eventi.cambia(nome,s,None,s['ultimo_visto'],interrotto='assenza')
                del contesto.stato[nome]
