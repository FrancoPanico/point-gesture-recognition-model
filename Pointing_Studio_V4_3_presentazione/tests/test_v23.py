import unittest
from unittest.mock import patch
from geometria import caratteristiche_braccio_3d, decisione_braccio_3d

class TestBraccio3D(unittest.TestCase):
    def misura(self,s,e,w):
        return caratteristiche_braccio_3d(s,e,w,(0,1))
    def test_riposo(self):
        m=self.misura((0,0,0),(0,1,0),(1,1,0))
        self.assertAlmostEqual(m['gomito_3d'],90)
        self.assertEqual(decisione_braccio_3d(m,True,False),(False,False,'postura_compatibile_riposo'))
    def test_laterale(self):
        m=self.misura((0,0,0),(1,0,0),(2,0,0))
        self.assertAlmostEqual(m['gomito_3d'],180)
        self.assertEqual(decisione_braccio_3d(m,True,True)[:2],(True,True))
    def test_frontale(self):
        m=self.misura((0,0,0),(0,0,-1),(0,0,-2))
        self.assertEqual(decisione_braccio_3d(m,False,False),(True,False,'estensione_lungo_z'))
    def test_lontano(self):
        m=self.misura((0,0,0),(0,0,1),(0,0,2))
        self.assertEqual(decisione_braccio_3d(m,False,False),(True,False,'estensione_lungo_z'))
    def test_braccio_piegato_alto(self):
        m=self.misura((0,0,0),(0,1,0),(1,-.5,0))
        self.assertTrue(decisione_braccio_3d(m,True,False)[0])
    def test_braccio_lungo_fianco(self):
        m=self.misura((0,0,0),(0,1,0),(0,2,0))
        self.assertFalse(decisione_braccio_3d(m,False,False)[0])
    def test_non_conferma_da_sola(self):
        m=self.misura((0,0,0),(1,0,0),(2,0,0))
        self.assertFalse(decisione_braccio_3d(m,False,False)[0])
    def test_mancante(self):
        self.assertEqual(decisione_braccio_3d({},True,False),(True,False,'3d_non_disponibile'))
    def test_degenere(self):
        self.assertEqual(self.misura((0,0,0),(0,0,0),(1,0,0)),{})
    def test_nan(self):
        self.assertEqual(self.misura((0,0,0),(0,1,0),(float('nan'),0,0)),{})
    def test_legacy(self):
        m=self.misura((0,0,0),(0,1,0),(1,1,0))
        with patch('configurazione.METODO_BRACCIO','2d'):
            self.assertEqual(decisione_braccio_3d(m,True,True),(True,True,'metodo_2d'))
    def test_scala_traslazione(self):
        a=self.misura((0,0,0),(0,1,0),(1,1,0))
        b=self.misura((3,4,5),(3,7,5),(6,7,5))
        for k in a: self.assertAlmostEqual(a[k],b[k])
    def test_csv(self):
        import csv
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from eventi import Eventi,fmt_video
        with TemporaryDirectory() as d:
            p=Path(d)/'registro.csv'; e=Eventi(str(p),fmt_video,100.)
            m=self.misura((0,0,0),(0,1,0),(1,1,0))
            m['motivo_braccio']='postura_compatibile_riposo'
            e.diagnostica_frame(0,0,1,{'Destra':m},{'Destra':'Altro'},{'Destra':'Altro'})
            e.chiudi()
            with p.with_name('registro_diagnostica.csv').open() as f: r=list(csv.DictReader(f))[1]
            self.assertEqual(float(r['gomito_3d']),90)
            self.assertEqual(r['motivo_braccio'],'postura_compatibile_riposo')
