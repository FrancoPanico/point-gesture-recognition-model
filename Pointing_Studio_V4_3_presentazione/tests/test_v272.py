import unittest
from geometria_sperimentale import indice_dominante, recupera_record
class TestV272(unittest.TestCase):
    def d(self):
        return dict(stato_pose='braccio_visibile', mano_xyz=[(0,0,0)], braccio_compatibile=True, angoli_dita_3d=dict(indice=(175,170), medio=(159,160), anulare=(120,130), mignolo=(140,150)))
    def test_promuove(self):
        d=self.d(); r=[dict(nome='Destra',gesto='Altro')]; recupera_record(r,{'Destra':d}); self.assertEqual(r[0]['gesto'],'Pointing');self.assertEqual(d['recupero_geometrico'],'indice_dominante_10')
    def test_no_braccio(self):
        d=self.d();d['braccio_compatibile']=False;self.assertFalse(indice_dominante(d))
    def test_no_mano(self):
        d=self.d();d['mano_xyz']=[];self.assertFalse(indice_dominante(d))
    def test_due_altre(self):
        d=self.d();d['angoli_dita_3d']['anulare']=(156,160);self.assertFalse(indice_dominante(d))
    def test_margine(self):
        d=self.d();d['angoli_dita_3d']['medio']=(165,166);self.assertFalse(indice_dominante(d))
    def test_invalido(self):
        d=self.d();d['angoli_dita_3d']['medio']=(None,160);self.assertFalse(indice_dominante(d))
    def test_non_modifica_pointing(self):
        d=self.d();r=[dict(nome='Destra',gesto='Pointing')];recupera_record(r,{'Destra':d});self.assertNotIn('recupero_geometrico',d)
