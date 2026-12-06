import unittest
from types import SimpleNamespace
from unittest.mock import patch
from geometria import angolo_articolare_3d, angoli_dita, dita_estese, dita_estese_2d

def p(x,y,z):
    return SimpleNamespace(x=x,y=y,z=z)

def mano(indice=True, medio=False):
    a = [p(0,0,0) for _ in range(21)]
    for k,i in enumerate((5,9,13,17)):
        x = k*2+1
        esteso = (indice if k==0 else medio if k==1 else False)
        coords = [(x,0,1),(x,0,2),(x,0,3),(x,0,4)] if esteso else [(x,0,1),(x,0,2),(x,1,2),(x,2,2)]
        a[i:i+4] = [p(*q) for q in coords]
    return a

class TestDita3D(unittest.TestCase):
    def test_angolo_180(self):
        self.assertAlmostEqual(angolo_articolare_3d(p(0,0,0),p(0,0,1),p(0,0,2)),180)
    def test_angolo_90(self):
        self.assertAlmostEqual(angolo_articolare_3d(p(0,0,0),p(0,0,1),p(1,0,1)),90)
    def test_degenere(self):
        self.assertIsNone(angolo_articolare_3d(p(0,0,0),p(0,0,0),p(1,0,1)))
    def test_nan(self):
        self.assertIsNone(angolo_articolare_3d(p(0,0,float("nan")),p(0,0,1),p(1,0,1)))
    def test_pointing_lungo_z(self):
        self.assertEqual(dita_estese(mano()),(True,False))
    def test_indice_piegato(self):
        self.assertEqual(dita_estese(mano(False)),(False,False))
    def test_medio_esteso(self):
        self.assertEqual(dita_estese(mano(True,True)),(True,True))
    def test_mano_incompleta(self):
        self.assertEqual(dita_estese([]),(False,True))
    def test_altro_dito_incerto(self):
        a=mano()
        a[14]=p(0,0,None)
        self.assertEqual(dita_estese(a),(True,True))
    def test_legacy(self):
        a=mano()
        with patch("configurazione.METODO_DITA","2d"):
            self.assertEqual(dita_estese(a),dita_estese_2d(a))
    def test_invarianza_rotazione_scala(self):
        a=mano()
        b=[p(3*q.z+9,-3*q.x+7,3*q.y-2) for q in a]
        self.assertEqual(dita_estese(a),dita_estese(b))

    def test_csv_angoli(self):
        import csv, json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from eventi import Eventi, fmt_video
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/"registro.csv"
            e=Eventi(str(f),fmt_video,100.0)
            e.diagnostica_frame(0,0.,1,{"Destra":{
                "angoli_dita_3d": angoli_dita(mano()),
                "indice_esteso_2d": False, "altre_estese_2d": False}},
                {"Destra":"Pointing"},{"Destra":"Pointing"})
            e.chiudi()
            with f.with_name("registro_diagnostica.csv").open() as h:
                rows=list(csv.DictReader(h))
            self.assertEqual(json.loads(rows[1]["angoli_dita_3d"])["indice"],[180.,180.])
            self.assertEqual(rows[1]["indice_esteso_2d"],"False")
