import unittest
from temporale import ParametriTempo,FiltroTempo,FiltroFinestra,aggiorna_stati_tempo
from types import SimpleNamespace
from unittest.mock import Mock
from annotazioni import Annotazioni

class TestV26(unittest.TestCase):
    def test_finestra_in_secondi(self):
        f=FiltroFinestra(ParametriTempo(metodo='finestra',finestra=.30))
        for t in (0.,.05,.10): self.assertEqual(f.aggiorna(t,'Altro'),'Altro')
        self.assertEqual(f.aggiorna(.45,'Pointing'),'Pointing')
    def test_voto(self):
        f=FiltroFinestra(ParametriTempo(metodo='finestra',finestra=.75,gap=.8))
        for t in (0.,.10,.20):f.aggiorna(t,'Pointing')
        self.assertEqual(f.aggiorna(.3,'Altro'),'Pointing')
        self.assertEqual(f.aggiorna(1.2,'Altro'),'Altro')
    def test_gap(self):
        f=FiltroFinestra(ParametriTempo(metodo='finestra',finestra=1.,gap=.2))
        f.aggiorna(0.,'Pointing');f.aggiorna(.1,'Pointing')
        self.assertEqual(f.aggiorna(.4,'Altro'),'Altro')
    def test_isteresi(self):
        f=FiltroTempo(ParametriTempo(ingresso=.12,uscita=.22))
        self.assertEqual(f.aggiorna(0.,'Pointing'),'Altro')
        self.assertEqual(f.aggiorna(.12,'Pointing'),'Pointing')
        self.assertEqual(f.aggiorna(.24,'Altro'),'Pointing')
        self.assertEqual(f.aggiorna(.47,'Braccio teso'),'Braccio teso')
    def test_mancante_non_conferma(self):
        f=FiltroTempo(ParametriTempo(ingresso=.12))
        f.aggiorna(0.,'Pointing');f.mancante()
        self.assertEqual(f.aggiorna(.2,'Pointing'),'Altro')
    def test_assenza(self):
        c=SimpleNamespace(stato={},eventi=Mock())
        p=ParametriTempo(metodo='finestra',assenza=.65,gap=.8)
        aggiorna_stati_tempo(c,[dict(nome='Destra',gesto='Pointing')],0.,p)
        aggiorna_stati_tempo(c,[],.4,p)
        self.assertIn('Destra',c.stato)
        aggiorna_stati_tempo(c,[],.7,p)
        self.assertNotIn('Destra',c.stato)
        self.assertEqual(c.eventi.cambia.call_args.kwargs['interrotto'],'assenza')
        self.assertEqual(c.eventi.cambia.call_args.args[3],0.)
    def test_fusione_configurabile(self):
        a=Annotazioni();a.registro=[(0,'Destra','Pointing',0.,.4,False),(0,'Destra','Pointing',.6,1.,False)]
        self.assertEqual(len(list(a._episodi_csv())),1)
        a.gap_fusione=0.;self.assertEqual(len(list(a._episodi_csv())),2)
    def test_parametri_invalidi(self):
        with self.assertRaises(ValueError):ParametriTempo(finestra=-1.)
        with self.assertRaises(ValueError):ParametriTempo(assenza=float('nan'))
    def test_mani_indipendenti(self):
        c=SimpleNamespace(stato={},eventi=Mock());p=ParametriTempo(metodo='finestra')
        records=[dict(nome='Destra',gesto='Pointing'),dict(nome='Sinistra',gesto='Altro')]
        aggiorna_stati_tempo(c,records,0.,p)
        self.assertEqual([x['gesto'] for x in records],['Pointing','Altro'])
if __name__=='__main__':unittest.main()
