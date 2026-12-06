"""Annotazione temporale per soggetto, indipendente dal registro CSV.
Usa le osservazioni non smussate e conferme temporali in secondi.
Non inventa gli istanti mancanti (occlusione, seek, fine video).
"""
from pathlib import Path
import csv
from bisect import bisect_left, bisect_right
from cinematica import stima_cinematica
from configurazione import (
    ANGOLO_INIZIO_MOVIMENTO, ANGOLO_RIPOSO, DURATA_RIPOSO,
    DURATA_CONFERMA_POINTING, MAX_ATTESA_POINTING, MAX_GAP_OSSERVAZIONI,
)


class FasiMano:
    def __init__(self):
        self.reset()

    def reset(self):
        self.ultimo = None
        self.riposo = None
        self.pronto = False
        self.start = None
        self.candidato = None
        self.pointing = None
        self.ritorno = None

    def aggiorna(self, t, osservazione, pointing):
        """Restituisce una tripletta completa o None.
        osservazione = (angolo braccio-busto, verso_camera), None se non visibile.
        """
        if self.ultimo is not None and (t <= self.ultimo or t - self.ultimo > MAX_GAP_OSSERVAZIONI):
            self.reset()
        if osservazione is None:
            # Non si può inferire un movimento attraverso un buco di osservazione.
            self.reset()
            return None
        self.ultimo = t
        angolo, verso_camera = osservazione[:2]
        riposo = angolo <= ANGOLO_RIPOSO and not verso_camera and not pointing
        movimento = angolo >= ANGOLO_INIZIO_MOVIMENTO or verso_camera or pointing

        if self.start is None:
            if riposo:
                if self.riposo is None:
                    self.riposo = t
                if t - self.riposo >= DURATA_RIPOSO - 1e-8:
                    self.pronto = True
            elif movimento:
                if self.pronto:
                    self.start = t
                    self.pronto = False
                    self.riposo = None
                else:
                    self.riposo = None
            else:
                self.riposo = None
            if self.start is None:
                return None

        if self.pointing is None:
            if t - self.start > MAX_ATTESA_POINTING:
                self.reset()
                return None
            if pointing:
                if self.candidato is None:
                    self.candidato = t
                if t - self.candidato >= DURATA_CONFERMA_POINTING - 1e-8:
                    self.pointing = self.candidato
            else:
                self.candidato = None

        if riposo:
            if self.ritorno is None:
                self.ritorno = t
            if t - self.ritorno >= DURATA_RIPOSO - 1e-8:
                # Se start e pointing coincidono, la fase iniziale non è stata
                # risolta temporalmente; non fabbrichiamo una tripletta.
                evento = (self.start, self.pointing, self.ritorno) if (
                    self.pointing is not None and self.start < self.pointing < self.ritorno
                ) else None
                primo_riposo = self.ritorno
                self.reset()
                self.ultimo = t
                self.riposo = primo_riposo
                self.pronto = True
                return evento
        else:
            self.ritorno = None
        return None


class Annotazioni:
    def __init__(self, percorso=None, offset=0.0):
        self.percorso = Path(percorso) if percorso else None
        self.offset = offset
        self.mani = {nome: FasiMano() for nome in ('Sinistra', 'Destra')}
        self.eventi = []
        self.epoca = 0
        self.eventi_mano = []
        self.osservazioni = {}
        self.registro = []
        self.gap_fusione = .30
        if self.percorso:
            self.percorso.write_text('', encoding='utf-8')
            print(f'Annotazioni TXT: {self.percorso}')

    def interrompi(self):
        """Perdita del soggetto, salto, cambio configurazione: scarta fasi incomplete."""
        for mano in self.mani.values():
            mano.reset()
        self.epoca += 1

    def aggiorna(self, t, movimento, record):
        if self.percorso is None:
            return
        confermati = {r['nome'] for r in record if r['gesto'] == 'Pointing'}
        nuovi = []
        for nome, mano in self.mani.items():
            osservazione = movimento.get(nome)
            self.osservazioni.setdefault((self.epoca, nome), []).append((t, osservazione, nome in confermati))
            evento = mano.aggiorna(t, osservazione, nome in confermati)
            if evento:
                nuovi.append(evento)
                self.eventi_mano.append((self.epoca, nome, evento))
        if nuovi:
            self.eventi.extend(nuovi)
            self.salva()

    def segmenti(self):
        """Il formato non contiene la mano: unisce episodi completi sovrapposti."""
        uniti = []
        for start, pointing, end in sorted(self.eventi):
            if uniti and start <= uniti[-1][2]:
                s, p, e = uniti[-1]
                uniti[-1] = (s, min(p, pointing), max(e, end))
            else:
                uniti.append((start, pointing, end))
        return uniti

    def salva(self):
        if self.percorso is None:
            return
        righe = [f'{t + self.offset:.9f}'.rstrip('0').rstrip('.') + f' {label}\n'
                 for evento in self.segmenti()
                 for t, label in zip(evento, ('start', 'pointing', 'end'))]
        # Scrittura atomica: il file visibile contiene sempre triplette complete.
        tmp = self.percorso.with_suffix('.txt.tmp')
        tmp.write_text(''.join(righe), encoding='utf-8')
        tmp.replace(self.percorso)


    def registra_segmento(self, gesto, mano, t0, t1, interrotto=False):
        """Usa le classificazioni stabilizzate del CSV, senza dipendere dal poster."""
        if self.percorso is not None:
            self.registro.append((self.epoca, mano, gesto, t0, t1, interrotto))

    def _episodi_csv(self):
        gruppi = {}
        for epoca, mano, gesto, t0, t1, interrotto in self.registro:
            gruppi.setdefault((epoca, mano), []).append((gesto, t0, t1, interrotto))
        for (epoca, mano), segmenti in gruppi.items():
            punti = sorted(((s, e, stop) for g, s, e, stop in segmenti
                            if g == 'Pointing' and e >= s), key=lambda x: (x[0], x[1]))
            episodi = []
            for s, e, stop in punti:
                if episodi and not episodi[-1][2] and s - episodi[-1][1] <= self.gap_fusione + 1e-8:
                    a, b, _ = episodi[-1]
                    episodi[-1] = (a, max(b, e), stop)
                else:
                    episodi.append((s, e, stop))
            for i, (s, e, stop) in enumerate(episodi):
                if e - s < DURATA_CONFERMA_POINTING - 1e-8:
                    continue
                precedente = episodi[i-1][1] if i else float('-inf')
                seguente = episodi[i+1][0] if i+1 < len(episodi) else float('inf')
                yield epoca, mano, s, e, stop, precedente, seguente, segmenti

    def _stima(self, epoca, mano, s, e, precedente, seguente, segmenti):
        """Prima cerca una tripletta rigorosa; altrimenti usa eventi e frame osservati.
        Non crea timestamp intermedi artificiali. Un inizio non risolto coincide con pointing.
        """
        candidati = [tr for ep, m, tr in self.eventi_mano if ep == epoca and m == mano
                     and precedente <= tr[1] < seguente and tr[0] <= e and tr[2] >= s
                     and s - 2.0 <= tr[1] <= e]
        if candidati:
            tr = min(candidati, key=lambda x: abs(x[1] - s))
            # Una tripletta rigorosa non deve inglobare un altro episodio CSV.
            if tr[0] >= precedente and tr[2] <= seguente:
                return (*tr, 'riposo_osservato', 'pointing_grezzo_confermato', 'riposo_osservato')
        dati = self.osservazioni.get((epoca, mano), [])
        tempi = [x[0] for x in dati]
        # Cerca uno stacco osservato vicino all'inizio stabilizzato.
        inizio = max(precedente, s - MAX_ATTESA_POINTING)
        campioni = dati[bisect_left(tempi, inizio):bisect_right(tempi, s)]
        start, fonte_start = s, 'non_risolto_coincide_con_pointing'
        ultimo = None
        for t, obs, p in campioni:
            if obs is None:
                ultimo = None
                continue
            angolo, vc = obs[:2]
            quieto = angolo <= ANGOLO_RIPOSO and not vc and not p
            attivo = angolo >= ANGOLO_INIZIO_MOVIMENTO or vc or p
            if quieto:
                start, fonte_start = s, 'non_risolto_coincide_con_pointing'
            if ultimo is not None and t - ultimo[0] <= MAX_GAP_OSSERVAZIONI + 1e-8 and ultimo[1] and attivo:
                start, fonte_start = t, 'stacco_osservato'
            ultimo = (t, quieto)
        # Se lo stacco non è risolto, usa l'inizio di un braccio teso adiacente.
        if fonte_start == 'non_risolto_coincide_con_pointing':
            tesi = [a for g,a,b,stop in segmenti if g == 'Braccio teso' and not stop
                    and inizio <= a < s and 0 <= s-b <= .30 + 1e-8]
            if tesi:
                start, fonte_start = max(tesi), 'braccio_teso_precedente'
        # Il pointing è la transizione stabilizzata (stesso riferimento del CSV).
        # L'end è il ritorno osservato a riposo quando disponibile; altrimenti
        # è la fine della classificazione, NON necessariamente del movimento.
        end, fonte_end = e, 'fine_classificazione'
        dopo = dati[bisect_left(tempi, max(s, e - .5)):bisect_right(tempi, min(seguente, e + 1.5))]
        for t, obs, p in dopo:
            if t > s and obs is not None and obs[0] <= ANGOLO_RIPOSO and not obs[1] and not p:
                end, fonte_end = t, 'riposo_osservato'
                break
        # I candidati cinematici sono ricavati soltanto da campioni realmente osservati.
        cin = stima_cinematica(dati, s, e, precedente, seguente)
        point, fonte_point = s, 'pointing_stabilizzato'
        if cin['pointing'] is not None:
            point, fonte_point = cin['pointing'], 'pointing_grezzo_confermato_cinematica'
        if cin['start'] is not None and cin['start'] < point:
            start, fonte_start = cin['start'], 'inizio_movimento_polso'
        if start > point:
            start, fonte_start = point, 'non_risolto_coincide_con_pointing'
        if cin['end'] is not None and cin['end'] > point:
            end, fonte_end = cin['end'], 'arresto_movimento_polso'
        if end <= point:
            point, fonte_point = s, 'pointing_stabilizzato'
            if start > point:
                start, fonte_start = point, 'non_risolto_coincide_con_pointing'
            end, fonte_end = e, 'fine_classificazione'
        return (start, point, end, fonte_start, fonte_point, fonte_end)

    def salva_finale(self):
        """TXT compatibile + CSV di qualità, alla fine di una sessione.
        Le chiusure forzate (fine video, cambio soggetto, seek) vengono escluse.
        Le assenze di mano possono generare un end stimato, segnalato nel CSV qualità.
        """
        if self.percorso is None or not self.registro:
            return
        dettagli = []
        for ep, mano, s, e, stop, prec, succ, seg in self._episodi_csv():
            if stop is True:
                dettagli.append((ep, mano, s, s, e, 'escluso_interruzione', '', '', 'fine_non_osservata'))
                continue
            a, p, b, fa, fp, fb = self._stima(ep, mano, s, e, prec, succ, seg)
            if stop == 'assenza' and fb not in ('riposo_osservato', 'arresto_movimento_polso'):
                fb = 'ultima_osservazione_prima_assenza'
            qualita = ('rigoroso' if fp == 'pointing_grezzo_confermato' else
                       'cinematico' if fa == 'inizio_movimento_polso' and fb == 'arresto_movimento_polso'
                       else 'stimato')
            dettagli.append((ep, mano, a, p, b, qualita, fa, fp, fb))
        # Unisce sovrapposizioni tra mani, come previsto dal formato senza mano,
        # ma non attraversa un cambio di modalità o una perdita del soggetto.
        uniti = []
        for ep, mano, a, p, b, q, *_ in sorted(dettagli, key=lambda r: (r[0], r[2], r[3])):
            if q == 'escluso_interruzione':
                continue
            if uniti and ep == uniti[-1][0] and a <= uniti[-1][3]:
                _, x, y, z = uniti[-1]
                uniti[-1] = (ep, x, min(y,p), max(z,b))
            else:
                uniti.append((ep,a,p,b))
        def fmt(t):
            return f'{t + self.offset:.9f}'.rstrip('0').rstrip('.')
        righe = [f'{fmt(t)} {lab}\n' for _, a,p,b in uniti
                 for t,lab in zip((a,p,b), ('start','pointing','end'))]
        tmp = self.percorso.with_suffix('.txt.tmp')
        tmp.write_text(''.join(righe), encoding='utf-8')
        tmp.replace(self.percorso)
        qualita = self.percorso.with_name(self.percorso.stem + '_qualita.csv')
        with qualita.open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['sessione_interna','mano','start','pointing','end','qualita','fonte_start','fonte_pointing','fonte_end'])
            for ep,m,a,p,b,q,fa,fp,fb in dettagli:
                w.writerow([ep,m,fmt(a),fmt(p),fmt(b),q,fa,fp,fb])
        print(f'TXT: {len(uniti)} episodi; dettagli di qualità: {qualita.name}')
