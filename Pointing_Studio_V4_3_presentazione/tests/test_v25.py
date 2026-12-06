import unittest
from types import SimpleNamespace as P
from unittest.mock import patch
from visibilita import candidato_marginale, conferma_mano
from geometria import valuta_braccio_3d, angolo_profondita


def posa(s=.9,g=.4,p=.4):
    pl=[P(x=.5,y=.5,z=0.,visibility=.9) for _ in range(33)]
    pl[11]=P(x=.4,y=.3,z=0.,visibility=s)
    pl[12]=P(x=.6,y=.3,z=0.,visibility=.9)
    pl[13]=P(x=.4,y=.3,z=-.1,visibility=g)
    pl[15]=P(x=.4,y=.3,z=-.2,visibility=p)
    pl[23]=P(x=.4,y=.7,z=0.,visibility=.9)
    pl[24]=P(x=.6,y=.7,z=0.,visibility=.9)
    return pl

class TestVisibilita(unittest.TestCase):
    def test_marginale(self): self.assertTrue(candidato_marginale(posa(),11,13,15))
    def test_limite(self): self.assertTrue(candidato_marginale(posa(g=.3,p=.49),11,13,15))
    def test_spalla(self): self.assertFalse(candidato_marginale(posa(s=.49),11,13,15))
    def test_gomito(self): self.assertFalse(candidato_marginale(posa(g=.07),11,13,15))
    def test_polso(self): self.assertFalse(candidato_marginale(posa(p=.29),11,13,15))
    def test_normale(self): self.assertFalse(candidato_marginale(posa(g=.5,p=.5),11,13,15))
    def test_nan(self): self.assertFalse(candidato_marginale(posa(p=float('nan')),11,13,15))
    def test_mano_vicina(self): self.assertTrue(conferma_mano([P(x=101,y=100)],(100,100),(180,100),100))
    def test_mano_distante(self): self.assertFalse(conferma_mano([P(x=116,y=100)],(100,100),(180,100),100))
    def test_ambiguo(self): self.assertFalse(conferma_mano([P(x=105,y=100)],(100,100),(112,100),100))
    def test_assente(self): self.assertFalse(conferma_mano(None,(100,100),(180,100),100))
    def test_rivale_nan(self): self.assertFalse(conferma_mano([P(x=100,y=100)],(100,100),(float('nan'),100),100))
    def test_geometria_soglia(self):
        pl=posa()
        self.assertEqual(valuta_braccio_3d(pl,1000,600,11,13,15,False,False),(False,False))
        self.assertEqual(valuta_braccio_3d(pl,1000,600,11,13,15,False,False,visibilita_min=.3),(True,False))
        self.assertIsNone(angolo_profondita(pl,1000,600,11,15))
        self.assertAlmostEqual(angolo_profondita(pl,1000,600,11,15,.3),-90)

class TestIntegrazione(unittest.TestCase):
    def run_frame(self, adattiva=True, mano=True, altre=()):
        import sys, importlib
        import numpy as np
        import cv2  # carica OpenCV prima del mock di sys.modules
        # MediaPipe non necessario per testare il flusso con landmark sintetici.
        fake = P(solutions=P(hands=P(),pose=P()))
        with patch.dict(sys.modules, {'mediapipe':fake}):
            r=importlib.import_module('rilevamento')
            pl=posa()
            pl[14]=P(x=.65,y=.5,z=0.,visibility=.9)
            pl[16]=P(x=.7,y=.6,z=0.,visibility=.9)
            def ricerca(*args):
                po=args[4]
                return [r.Punto(po[0],po[1],0.)]*21 if mano and po[0]<500 else None
            diag={}
            with patch.object(r,'mano_da_ritaglio',side_effect=ricerca), patch.object(r,'mani_da_roi',return_value=[]), patch.object(r,'dita_estese',return_value=(True,False)), patch.object(r,'angoli_dita',return_value={}), patch.object(r,'dita_estese_2d',return_value=(True,False)):
                rec,_=r.analizza(np.zeros((600,1000,3),dtype=np.uint8),None,None,None,None,False,pl_selezionata=pl,multipersona=True,altre_pose=altre,diagnostica=diag,visibilita_adattiva=adattiva)
            return rec,diag
    def test_recupero_con_mano(self):
        rec,d=self.run_frame()
        self.assertEqual(d['Sinistra']['esito_visibilita'],'mano_confermata')
        self.assertTrue(any(r['nome']=='Sinistra' and r['gesto']=='Pointing' for r in rec))
    def test_nessuna_mano(self):
        rec,d=self.run_frame(mano=False)
        self.assertEqual(d['Sinistra']['esito_visibilita'],'non_confermato')
        self.assertFalse(any(r['nome']=='Sinistra' for r in rec))
    def test_rigida(self):
        rec,d=self.run_frame(adattiva=False)
        self.assertEqual(d['Sinistra']['stato_pose'],'braccio_non_visibile')
    def test_altra_persona(self):
        rec,d=self.run_frame(altre=[posa()])
        self.assertEqual(d['Sinistra']['stato_pose'],'braccio_non_visibile')
