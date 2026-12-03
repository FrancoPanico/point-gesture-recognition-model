import tempfile
import unittest
from pathlib import Path
from annotazioni import Annotazioni
from eventi import Eventi, fmt_video

class TestExportFix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'out.txt'
        self.a = Annotazioni(self.path)
    def righe(self):
        return self.path.read_text().splitlines()
    def test_senza_riposo(self):
        self.a.registra_segmento('Pointing','Destra',10,16)
        self.a.salva_finale()
        self.assertEqual(self.righe(), ['10 start','10 pointing','16 end'])
        self.assertIn('non_risolto', self.path.with_name('out_qualita.csv').read_text())
    def test_bersagli_non_spezzano(self):
        for s,e in [(10,12),(12,16)]:
            self.a.registra_segmento('Pointing','Destra',s,e)
        self.a.salva_finale()
        self.assertEqual(len(self.righe()),3)
    def test_braccio_teso_precedente(self):
        self.a.registra_segmento('Braccio teso','Sinistra',9,10)
        self.a.registra_segmento('Pointing','Sinistra',10,16)
        self.a.salva_finale()
        self.assertEqual(self.righe(), ['9 start','10 pointing','16 end'])
    def test_solo_braccio_teso(self):
        self.a.registra_segmento('Braccio teso','Destra',10,16)
        self.a.salva_finale()
        self.assertEqual(self.righe(), [])
    def test_fine_forzata(self):
        self.a.registra_segmento('Pointing','Destra',10,16,True)
        self.a.salva_finale()
        self.assertEqual(self.righe(), [])
        self.assertIn('escluso_interruzione', self.path.with_name('out_qualita.csv').read_text())
    def test_assenza(self):
        self.a.registra_segmento('Pointing','Destra',10,16,'assenza')
        self.a.salva_finale()
        self.assertEqual(len(self.righe()),3)
        self.assertIn('ultima_osservazione_prima_assenza', self.path.with_name('out_qualita.csv').read_text())
    def test_movimento_osservato(self):
        self.a.osservazioni[(0,'Destra')] = [(9,(10,False),False),(9.3,(30,False),False),(10,(50,False),True),(16.2,(10,False),False)]
        self.a.registra_segmento('Pointing','Destra',10,16)
        self.a.salva_finale()
        self.assertEqual(self.righe(), ['9.3 start','10 pointing','16.2 end'])
    def test_eventi_integrazione(self):
        e = Eventi(self.path.with_suffix('.csv'),fmt_video)
        stato = {'gesto':None}
        e.cambia('Destra',stato,'Pointing',10)
        e.cambia('Destra',stato,None,16)
        e.chiudi()
        self.assertEqual(len(self.righe()),3)
    def test_interruzione_non_fonde(self):
        self.a.registra_segmento('Pointing','Destra',10,16,True)
        self.a.interrompi()
        self.a.registra_segmento('Pointing','Destra',16.1,18)
        self.a.salva_finale()
        self.assertEqual(self.righe(), ['16.1 start','16.1 pointing','18 end'])
if __name__ == '__main__': unittest.main()
