import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from batch import leggi_triplette, valuta, seleziona_video

class TestBatch(unittest.TestCase):
    def test_soglia(self):
        r=valuta([(0,1,2)],[(0,1,1)])
        self.assertEqual(r['TP'],1)
        self.assertEqual(r['f1'],1)
        self.assertEqual(r['MAE_END_s'],1)
    def test_uno_a_uno(self):
        r=valuta([(0,0,1),(1,1,2)],[(0,1,2)])
        self.assertEqual((r['TP'],r['FP'],r['FN']),(1,0,1))
    def test_nessuna_predizione(self):
        r=valuta([(0,1,2)],[])
        self.assertEqual(r['f1'],0)
        self.assertIsNone(r['precision'])
        self.assertIsNone(r['MAE_START_s'])
    def test_triplette(self):
        with TemporaryDirectory() as td:
            p=Path(td)/'a.txt'; p.write_text('1 start\n1 pointing\n2 end\n')
            self.assertEqual(leggi_triplette(p),[(1,1,2)])
            p.write_text('1 start\n2 end\n')
            with self.assertRaises(ValueError): leggi_triplette(p)
    def test_soggetti_e_registrazioni(self):
        with TemporaryDirectory() as td:
            p=Path(td)
            for s in ('A','B'):
                for r in ('1','2'):
                    d=p/s/r; d.mkdir(parents=True); (d/'video123.avi').touch()
            self.assertEqual(len(seleziona_video(p,['A'])),2)
            self.assertEqual(len(seleziona_video(p,['A'],['1'])),1)
            with self.assertRaises(ValueError): seleziona_video(p,['C'])

if __name__=='__main__': unittest.main()
