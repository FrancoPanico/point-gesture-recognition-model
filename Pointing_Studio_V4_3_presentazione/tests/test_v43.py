"""Test di regressione con video e landmark sintetici (senza modello MediaPipe)."""
import csv, json, tempfile, unittest, sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import cv2
import numpy as np
import motore_v43

class TestV43(unittest.TestCase):
    def test_dispatch(self):
        a=NS(scenario='Multipersona'); ui=object()
        with patch('motore_v42.analizza_video',return_value='multi') as multi:
            self.assertEqual(motore_v43.analizza_video(a,ui),'multi'); multi.assert_called_once_with(a,ui)
        a.scenario='Monosoggetto'
        with patch('motore_v43.analizza_monosoggetto',return_value='mono') as mono:
            self.assertEqual(motore_v43.analizza_video(a,ui),'mono'); mono.assert_called_once_with(a,ui)

    def test_batch_parity(self):
        from persone import RilevatorePersone, TrackerPersone
        from batch import analizza_video as baseline, leggi_triplette
        from temporale import ParametriTempo
        from revisione_v41 import carica
        from tempo_validazione_v42 import restore_clock, validate
        import rilevamento
        n=100
        # Gaps, 2 valid poses, 2 raw poses but only one valid descriptor,
        # large shifts and eventual tracker ID changes.
        def pose(x,valid=True):
            pts=[NS(x=x+(j%2)*.10,y=.22+(j//2)*.018,z=0.,visibility=1.) for j in range(33)]
            if not valid: pts[11].visibility=pts[12].visibility=.1
            return pts
        def raw(i):
            if i in (27,28,65):return []
            if 35<=i<=38:return [pose(.2),pose(.65)]
            if i==52:return [pose(.2),pose(.65,False)]
            return [pose(.12 if i<40 else .65)]
        class Detector:
            def __init__(self):self.i=0
            def detect(self,_):p=raw(self.i); self.i+=1; return NS(pose_landmarks=p)
            def close(self):pass
        class Hands:
            def __init__(self,**kw):self.i=0
            def __enter__(self):return self
            def __exit__(self,*_):pass
        def init(self,model,num):
            self.detector=Detector();self.tracker=TrackerPersone();self.mp=NS(Image=lambda **kw:kw,ImageFormat=NS(SRGB=0))
        def analysis(frame,_,rit,*a,**kw):
            # Synthetic observations in accepted frames only, identical for the two engines.
            i=rit.i;rit.i+=1; pointing=8<=i%24<17
            kw['movimento']['Destra']=(65 if pointing else 5,False)
            return [dict(nome='Destra',gesto='Pointing' if pointing else 'Altro',pts=None)],[]
        class UI:
            def __init__(self):self.rows=[]
            def presenta(self,img,meta,seleziona):
                self.rows.append(meta); assert seleziona((10,10)) is None;return False
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); video=p/'video100.avi'; tempos=p/'tempos100.txt'; model=p/'fake.task';model.touch()
            w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(160,120));self.assertTrue(w.isOpened())
            for i in range(n):w.write(np.zeros((120,160,3),np.uint8))
            w.release();tempos.write_text(''.join(f'{1000+i*.11}\n' for i in range(n)))
            base=p/'base';base.mkdir(); args=NS(scenario='Monosoggetto',video=str(video),rotazione=0,modello_pose=model,output=p/'new',modalita='originale',tempos=tempos,offset_frame_tempos=0);ui=UI()
            param=ParametriTempo(.12,.22,.65,.80,.45,'finestra',.75)
            with patch.object(RilevatorePersone,'__init__',init),patch.object(rilevamento,'mp_hands',NS(Hands=Hands)),patch.object(rilevamento,'analizza',analysis),redirect_stdout(StringIO()):
                r=baseline(video,base,model,0,'soggetto-unico','rigida',param,'i10')
                motore_v43.analizza_video(args,ui)
            meta=json.loads((args.output/'motore_v43.json').read_text());self.assertEqual(meta['frame_accettati'],n-7);self.assertEqual(meta['frame_ambigui'],4);self.assertEqual(meta['frame_assenti'],3);self.assertEqual(meta['cambi_id_logici'],0)
            self.assertEqual(meta['frame_accettati'],r['frame_letti']-r['frame_assenti']-r['frame_ambigui'])
            self.assertEqual(len(ui.rows),n);self.assertEqual(ui.rows[39]['stato'],'ATTIVA');self.assertEqual(ui.rows[52]['stato'],'ATTIVA');self.assertEqual(ui.rows[66]['stato'],'ATTIVA')
            seg=args.output/'segmento_001';self.assertEqual(len(list(args.output.glob('segmento_*'))),1)
            def diag(path):
                with path.open() as f:return [{k:v for k,v in row.items() if k!='timestamp_unix'} for row in csv.DictReader(f)]
            self.assertEqual(diag(base/'registro_diagnostica.csv'),diag(seg/'registro_diagnostica.csv'))
            basepred=leggi_triplette(base/'registro.txt');self.assertTrue(basepred)
            pre=seg/'registro_pre_raffinamento.txt'; newpred=leggi_triplette(pre if pre.exists() else seg/'registro.txt');self.assertEqual(len(basepred),len(newpred))
            for a,b in zip(basepred,newpred):
                for x,y in zip(a,b):self.assertAlmostEqual(x-1000,y,places=7)
            clock=restore_clock(args.output,10,n); events,_=carica(args.output);self.assertTrue(events)
            gt=p/'gt.txt';gt.write_text(''.join(f'{x+1000:.9f} {lab}\n' for e in events for x,lab in zip((e.start,e.pointing,e.end),('start','pointing','end')))); metrics,_=validate(args.output,clock,events,gt,'Unix Kinect');self.assertEqual(metrics['TP'],len(events));self.assertEqual(metrics['frame_non_attivi'],7)

if __name__=='__main__':
    # Solo per test senza installazione MediaPipe: le inferenze sono simulate.
    if 'mediapipe' not in sys.modules:
        try: import mediapipe
        except ImportError: sys.modules['mediapipe']=NS(solutions=NS(hands=NS(),pose=NS()))
    unittest.main()
