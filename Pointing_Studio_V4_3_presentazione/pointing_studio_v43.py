"""Pointing Studio V4.3 — interfaccia giorno/notte con motori distinti V2.7.4 e V3.6."""
import argparse
import csv
import json
import queue
import shutil
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace

import cv2
from PIL import Image, ImageTk
from motore_v43 import analizza_video
from tempo_validazione_v42 import make_clock, restore_clock, validate
from revisione_v41 import Revisione, carica, tracking_summary
import math
import zipfile

THEMES = {
    'Giorno': dict(bg='#eef2f6', panel='#ffffff', fg='#172536', muted='#52677c',
                   border='#d2dce6', accent='#087e61', btn='#e4ebf2', video='#182332',
                   danger='#ac3b40', warn='#9b6507'),
    'Notte': dict(bg='#101720', panel='#1b2633', fg='#edf3f9', muted='#a5b7c8',
                   border='#354657', accent='#69d9b0', btn='#2a3949', video='#090e15',
                   danger='#ff9297', warn='#f4c572'),
}
PREF = Path.home()/'.pointing_studio_v40.json'


def load_theme():
    try:
        v=json.loads(PREF.read_text())['theme']
        return v if v in THEMES else 'Giorno'
    except (OSError, ValueError, KeyError, TypeError):
        return 'Giorno'



class Bridge:
    """Un solo thread di analisi. I comandi della GUI non chiamano MediaPipe."""
    def __init__(self):
        self.commands=queue.Queue(); self.frames=queue.Queue(maxsize=1)
        self.messages=queue.Queue(); self.paused=True

    def publish(self,img,meta):
        item=(img,dict(meta,paused=self.paused))
        try: self.frames.put_nowait(item)
        except queue.Full:
            try: self.frames.get_nowait()
            except queue.Empty: pass
            self.frames.put_nowait(item)

    def presenta(self,img,meta,seleziona):
        self.publish(img,meta)
        while True:
            try: cmd=self.commands.get(block=self.paused,timeout=.1 if self.paused else None)
            except queue.Empty:
                if self.paused: continue
                return False
            action=cmd[0]
            if action=='stop': return True
            if action=='pause': self.paused=True; self.publish(img,meta)
            elif action=='play': self.paused=False; self.publish(img,meta)
            elif action=='select' and self.paused and cmd[1]==meta['frame']:
                pid=seleziona(cmd[2])
                if pid is None:
                    self.messages.put(('note','Selezione ambigua: clicca sul centro di un altro riquadro valido.'))
                else:
                    meta=dict(meta,target=pid,stato='SELEZIONATO',destra='NON_OSSERVABILE',sinistra='NON_OSSERVABILE')
                    self.messages.put(('note',f'Target ID {pid} selezionato. Premi Riprendi.'))
                    self.publish(img,meta)


class Studio(tk.Tk):
    def __init__(self):
        super().__init__(); self.title('Pointing Studio · V4.3'); self.geometry('1350x850'); self.minsize(1100,760)
        self.theme=load_theme(); self.style=ttk.Style(self); self.style.theme_use('clam')
        self.widgets=[]; self.bridge=None; self.running=False; self.paused=True
        self.last_img=None; self.meta=None; self.photo=None; self.image_rect=None
        self.folder=None; self.video=None; self.rotation=0; self.events=[]; self.total_seconds=0
        self.closing=False; self.review=None
        self.clock=None; self.review_cap=None; self.review_play=False; self.play_job=None; self.zoom_start=0.; self.gt_rows=[]; self.validation_result=None
        self.tempos_var=tk.StringVar(); self.offset_var=tk.StringVar(); self.gt_var=tk.StringVar(); self.gt_kind=tk.StringVar(value="Unix Kinect"); self.sync_text=tk.StringVar(value="Tempo video (FPS)"); self.zoom_var=tk.StringVar(value="1x")
        self.revision=Revisione(); self.summary={}; self.review_ready=False; self.review_frame=0; self.fps=0.; self.nframes=0; self.edit_id=None; self.dirty=False; self.table_refresh=False
        self.analysis_scenario='Non specificato'; self.scenario=tk.StringVar(value='Multipersona'); self.quality_text=tk.StringVar(value='Nessuna analisi'); self.review_text=tk.StringVar(value='Revisione non disponibile'); self.edit_status=tk.StringVar(value='Seleziona un evento oppure aggiungine uno.'); self.edit_values=[tk.StringVar() for _ in range(3)]; self.edit_hand=tk.StringVar(value='Non specificata')
        self.video_path_var=tk.StringVar(); self.rotation_var=tk.StringVar(value='0'); self.mode_var=tk.StringVar(value='originale')
        self.status=tk.StringVar(value='Apri un video per iniziare.'); self.path_text=tk.StringVar(value='Nessun video caricato')
        self.frame_text=tk.StringVar(value='—'); self.tracking=tk.StringVar(value='In attesa'); self.target=tk.StringVar(value='—')
        self.right=tk.StringVar(value='—'); self.left=tk.StringVar(value='—'); self.count=tk.StringVar(value='—')
        self.build(); self.apply_theme(); self.after(40,self.poll); self.protocol('WM_DELETE_WINDOW',self.close)

    def frame(self,parent,role='panel',**kw):
        w=tk.Frame(parent,**kw); self.widgets.append((w,role,None)); return w

    def label(self,parent,text='',var=None,role='panel',fg='fg',size=11,bold=False,**kw):
        w=tk.Label(parent,text=text,textvariable=var,font=('Helvetica',size,'bold' if bold else 'normal'),**kw)
        self.widgets.append((w,role,fg)); return w

    def button(self,parent,text,command,**kw):
        return ttk.Button(parent,text=text,command=command,**kw)

    def build(self):
        self.configure(padx=18,pady=14)
        header=self.frame(self,'bg'); header.pack(fill='x',pady=(0,12))
        self.label(header,'POINTING STUDIO',role='bg',size=22,bold=True).pack(side='left')
        self.label(header,'V4.3  /  Analisi e validazione',role='bg',fg='muted').pack(side='left',padx=14)
        self.theme_btn=self.button(header,'',self.toggle_theme); self.theme_btn.pack(side='right')
        bar=self.frame(self); bar.pack(fill='x',pady=(0,12),ipadx=8,ipady=8)
        self.open_btn=self.button(bar,'Apri video',self.open_video); self.open_btn.pack(side='left',padx=6)
        self.label(bar,'Rotazione').pack(side='left',padx=(10,4)); self.rot=ttk.Combobox(bar,textvariable=self.rotation_var,values=('0','90','180','270'),width=5,state='readonly'); self.rot.pack(side='left')
        self.label(bar,'Scenario').pack(side='left',padx=(12,4)); self.mode=ttk.Combobox(bar,textvariable=self.scenario,values=('Multipersona','Monosoggetto'),width=14,state='readonly'); self.mode.pack(side='left')
        self.start_btn=self.button(bar,'Avvia analisi',self.start,state='disabled'); self.start_btn.pack(side='left',padx=10)
        self.zip_btn=self.button(bar,'Esporta ZIP',self.export,state='disabled'); self.zip_btn.pack(side='right',padx=6)
        self.validation_btn=self.button(bar,'Valida GT',self.validation,state='disabled'); self.validation_btn.pack(side='right',padx=4)
        self.sync_btn=self.button(bar,'Sincronizzazione',self.sync_dialog); self.sync_btn.pack(side='right',padx=4)
        pathbar=self.frame(self,'bg'); pathbar.pack(fill='x',pady=(0,8))
        self.label(pathbar,'Percorso video',role='bg',fg='muted').pack(side='left',padx=(0,8))
        self.path_entry=ttk.Entry(pathbar,textvariable=self.video_path_var); self.path_entry.pack(side='left',fill='x',expand=True)
        self.path_entry.bind('<Return>',lambda e:self.load_video(self.video_path_var.get()))
        self.path_btn=self.button(pathbar,'Carica percorso',lambda:self.load_video(self.video_path_var.get())); self.path_btn.pack(side='left',padx=(8,0))
        self.restore_btn=self.button(pathbar,'Apri risultati ZIP',self.choose_archive); self.restore_btn.pack(side='left',padx=(8,0))
        self.rot.bind('<<ComboboxSelected>>',lambda e:self.preview())
        self.label(self,var=self.sync_text,role='bg',fg='muted',anchor='w',size=10).pack(fill='x',pady=(0,5))
        main=self.frame(self,'bg'); main.pack(fill='both',expand=True)
        side=self.frame(main); side.pack(side='right',fill='y',padx=(12,0)); side.configure(width=245); side.pack_propagate(False)
        self.label(side,'TARGET',fg='muted',size=10,bold=True).pack(anchor='w',padx=12,pady=(8,2))
        self.label(side,var=self.target,size=18,bold=True).pack(anchor='w',padx=15)
        for title,var in [('Stato tracking',self.tracking),('Mano destra',self.right),('Mano sinistra',self.left),('Triplette esportate',self.count)]:
            self.label(side,title,fg='muted',size=10).pack(anchor='w',padx=12,pady=(7,1))
            lab=self.label(side,var=var,size=11,bold=True,wraplength=220,justify='left'); lab.pack(anchor='w',padx=15)
            if var in (self.tracking,self.right,self.left):
                var.trace_add('write',lambda *_: self.color_status())
                setattr(self, 'label_'+('tracking' if var is self.tracking else 'right' if var is self.right else 'left'),lab)
        # Le istruzioni sono nella barra di stato; la dashboard resta compatta.
        self.label(side,'QUALITÀ ANALISI',fg='muted',bold=True,size=10).pack(anchor='w',padx=15,pady=(8,2))
        self.label(side,var=self.quality_text,size=10,wraplength=220,justify='left').pack(anchor='w',padx=12)
        self.label(side,'Metriche dettagliate: Valida GT',fg='muted',size=9,wraplength=220).pack(anchor='w',padx=12,pady=4)
        area=self.frame(main); area.pack(side='left',fill='both',expand=True)
        self.canvas=tk.Canvas(area,highlightthickness=0,background='#182332'); self.canvas.pack(fill='both',expand=True,padx=8,pady=8)
        self.canvas.bind('<Configure>',lambda e:self.draw_image()); self.canvas.bind('<Button-1>',self.select)
        controls=self.frame(area); controls.pack(fill='x',padx=8,pady=(0,8))
        self.play_btn=self.button(controls,'Riprendi',self.play_pause,state='disabled'); self.play_btn.pack(side='left')
        self.stop_btn=self.button(controls,'Termina e salva',self.stop,state='disabled'); self.stop_btn.pack(side='left',padx=8)
        self.label(controls,var=self.frame_text,fg='muted').pack(side='right')
        self.progress=ttk.Progressbar(area,mode='determinate',maximum=100); self.progress.pack(fill='x',padx=8,pady=(0,8))
        bottom=self.frame(self); bottom.pack(fill='x',pady=(8,0))
        self.label(bottom,'REVISIONE EVENTI  /  Verde: rigoroso · Ambra: stimato/misto · Blu: manuale',fg='muted',bold=True,size=10).pack(anchor='w',padx=10,pady=(5,2))
        self.label(bottom,'Fascia inferiore: verde = mano · ambra = senza mani · rosso = target non attivo · grigio = non analizzato · viola = GT',fg='muted',size=9).pack(anchor='w',padx=10)
        self.timeline=tk.Canvas(bottom,height=61,highlightthickness=0); self.timeline.pack(fill='x',padx=10); self.timeline.bind('<Configure>',lambda e:self.draw_timeline()); self.timeline.bind('<Button-1>',self.timeline_click)
        nav=self.frame(bottom); nav.pack(fill='x',padx=8,pady=2)
        self.review_controls=[]
        self.review_play_btn=self.button(nav,'▶ Revisione',self.toggle_review_play,state='disabled',style='Compact.TButton'); self.review_play_btn.pack(side='left',padx=2); self.review_controls.append(self.review_play_btn)
        self.zoom_box=ttk.Combobox(nav,textvariable=self.zoom_var,values=('1x','2x','4x','8x'),width=4,state='disabled'); self.zoom_box.pack(side='left',padx=3); self.zoom_box.bind('<<ComboboxSelected>>',lambda e:self.zoom_changed())
        for text,step in [('−15',-15),('−1',-1),('+1',1),('+15',15)]:
            btn=self.button(nav,text,lambda step=step:self.seek(self.review_frame+step),state='disabled',style='Compact.TButton'); btn.pack(side='left',padx=2); self.review_controls.append(btn)
        self.seek_var=tk.DoubleVar(value=0); self.seekbar=ttk.Scale(nav,from_=0,to=1,variable=self.seek_var,command=self.slider_seek,state='disabled'); self.seekbar.pack(side='left',fill='x',expand=True,padx=8); self.review_controls.append(self.seekbar)
        self.label(nav,var=self.review_text,fg='muted',size=10).pack(side='right')
        tablebox=self.frame(bottom); tablebox.pack(fill='x',padx=10)
        cols=('id','mano','start','pointing','end','qualita','origine','segmento'); self.table=ttk.Treeview(tablebox,columns=cols,show='headings',height=3,selectmode='browse')
        for col,txt,width in zip(cols,('ID','Mano','START (s)','POINTING (s)','END (s)','Qualità*','Origine','Segmento'),(55,105,95,95,95,100,100,115)):
            self.table.heading(col,text=txt); self.table.column(col,width=width,anchor='center',minwidth=45)
        scroll=ttk.Scrollbar(tablebox,orient='vertical',command=self.table.yview); self.table.configure(yscrollcommand=scroll.set); scroll.pack(side='right',fill='y'); self.table.pack(side='left',fill='x',expand=True); self.table.bind('<<TreeviewSelect>>',self.review_event)
        edits=self.frame(bottom); edits.pack(fill='x',padx=8,pady=3)
        for i,phase in enumerate(('START','POINTING','END')):
            self.label(edits,phase,size=9).pack(side='left',padx=(3,1)); entry=ttk.Entry(edits,textvariable=self.edit_values[i],width=9,state='disabled'); entry.pack(side='left'); self.review_controls.append(entry)
            btn=self.button(edits,'Qui',lambda i=i:self.mark(i),state='disabled',style='Compact.TButton'); btn.pack(side='left',padx=(1,3)); self.review_controls.append(btn)
        hand=ttk.Combobox(edits,textvariable=self.edit_hand,values=('Destra','Sinistra','Entrambe','Non specificata'),width=14,state='disabled'); hand.pack(side='left',padx=3); self.hand_box=hand
        tools=self.frame(bottom); tools.pack(fill='x',padx=8,pady=(0,4))
        for text,fn in [('Nuovo',self.new_event),('Applica',self.apply_edit),('Elimina',self.delete_event),('Annulla',self.undo),('Salva revisione',self.save_review)]:
            btn=self.button(tools,text,fn,state='disabled',style='Compact.TButton'); btn.pack(side='left',padx=2); self.review_controls.append(btn)
        self.label(tools,var=self.edit_status,fg='muted',size=9,anchor='w').pack(side='left',padx=6)
        self.label(self,var=self.status,role='bg',fg='muted',anchor='w',wraplength=1100,justify='left',size=10).pack(fill='x',pady=(5,0))
        self.bind('<space>',lambda e:self.play_pause() if self.running and e.widget not in (self.rot,self.mode) else None)

    def toggle_theme(self):
        self.theme='Notte' if self.theme=='Giorno' else 'Giorno'; self.apply_theme()
        try: PREF.write_text(json.dumps({'theme':self.theme}))
        except OSError: pass

    def apply_theme(self):
        p=THEMES[self.theme]; self.configure(bg=p['bg'])
        for w,role,fg in self.widgets:
            opts={'bg':p[role]}
            if fg: opts['fg']=p[fg]
            if isinstance(w,tk.Button): opts.update(activebackground=p['border'],activeforeground=p['fg'],disabledforeground=p['muted'],highlightbackground=p[role])
            w.configure(**opts)
        self.theme_btn.configure(text='Tema: '+self.theme+'  |  Cambia')
        self.style.configure('.',background=p['panel'],foreground=p['fg'],fieldbackground=p['panel'])
        self.style.configure('TButton',background=p['btn'],foreground=p['fg'],padding=(9,5),font=('Helvetica',11,'bold'),borderwidth=0)
        self.style.map('TButton',background=[('active',p['border']),('disabled',p['panel'])],foreground=[('disabled',p['muted'])])
        self.style.configure('Compact.TButton',padding=(6,3),font=('Helvetica',10)); self.style.configure('TCombobox',fieldbackground=p['panel'],background=p['btn'],foreground=p['fg'],arrowcolor=p['fg'])
        self.style.map('TCombobox',fieldbackground=[('readonly',p['panel'])],foreground=[('readonly',p['fg'])])
        self.style.configure('Treeview',background=p['panel'],fieldbackground=p['panel'],foreground=p['fg'],rowheight=23)
        self.style.configure('Treeview.Heading',background=p['btn'],foreground=p['fg'])
        self.style.map('Treeview',background=[('selected',p['accent'])],foreground=[('selected',p['video'] if self.theme=='Notte' else '#ffffff')])
        self.style.configure('Horizontal.TProgressbar',troughcolor=p['btn'],background=p['accent'],bordercolor=p['border'],lightcolor=p['accent'],darkcolor=p['accent'])
        for name in ('TEntry','TCombobox','Treeview','Treeview.Heading','Horizontal.TScale','Vertical.TScrollbar'):
            self.style.configure(name,bordercolor=p['border'],lightcolor=p['border'],darkcolor=p['border'],troughcolor=p['btn'],arrowcolor=p['fg'],insertcolor=p['fg'],selectbackground=p['accent'],selectforeground=p['video'] if self.theme=='Notte' else '#ffffff')
        self.canvas.configure(bg=p['video']); self.timeline.configure(bg=p['panel']); self.color_status(); self.draw_image(); self.draw_timeline()

    def color_status(self):
        p=THEMES[self.theme]
        for name,var in [('tracking',self.tracking),('right',self.right),('left',self.left)]:
            lab=getattr(self,'label_'+name,None)
            if lab is None:continue
            val=var.get().upper()
            role='accent' if val in ('ATTIVA','POINTING','SELEZIONATO') else 'danger' if 'PERSA' in val else 'warn' if 'INCROCIO' in val or 'ATTESA BREVE' in val else 'muted' if 'NON OSSERVABILE' in val else 'fg'
            lab.configure(fg=p[role])

    def open_video(self):
        if self.running:return
        try:
            path=filedialog.askopenfilename(parent=self,title='Apri video',filetypes=[('Video MP4','*.mp4'),('Video MOV','*.mov'),('Video AVI','*.avi'),('Video MKV','*.mkv'),('Tutti i file','*')])
        except tk.TclError as exc:
            self.status.set('Finder non disponibile. Incolla il percorso del video.'); print(exc); return
        if path:self.load_video(path)

    def read_preview(self,path):
        if not path.is_file():raise ValueError(f'File non trovato: {path}')
        cap=cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():raise ValueError(f'OpenCV non riesce ad aprire: {path}')
            ok,img=cap.read()
            if not ok or img is None:raise ValueError('Il video è aperto, ma il primo fotogramma non è leggibile.')
            return img
        finally:cap.release()

    def preview(self):
        if self.running or self.video is None:return
        if self.review_ready:
            self.rotation_var.set(str(self.rotation)); self.status.set('Rotazione fissata per questa analisi. Ricarica il video per cambiarla.'); return
        try:
            img=self.read_preview(self.video)
            rot=int(self.rotation_var.get())
            if rot:img=cv2.rotate(img,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[rot])
            self.last_img=img; self.draw_image()
        except Exception as exc:
            self.status.set(f'Errore anteprima: {exc}'); print(traceback.format_exc())

    def load_video(self,raw_path):
        if self.running:return False
        if self.dirty and not messagebox.askyesno('Revisione non salvata','Abbandonare le modifiche non salvate?',parent=self):return False
        raw_path=raw_path.strip().strip('"').strip("'")
        if not raw_path:return False
        path=Path(raw_path).expanduser().resolve()
        try:self.read_preview(path)
        except Exception as exc:
            self.status.set(f'Errore apertura video: {exc}'); print(traceback.format_exc())
            messagebox.showerror('Impossibile aprire il video',str(exc),parent=self); return False
        self.video=path; self.tempos_var.set(''); self.offset_var.set(''); self.gt_var.set(''); self.gt_kind.set('Unix Kinect'); self.sync_text.set('Tempo video (FPS) · Sincronizzazione per caricare tempos'); self.video_path_var.set(str(path)); self.path_text.set(str(path)); self.start_btn.configure(state='normal')
        self.status.set('Video caricato. Imposta la rotazione, poi avvia l’analisi.'); self.last_img=None; self.meta=None
        self.reset_review(); self.events=[]; self.table.delete(*self.table.get_children()); self.total_seconds=0; self.draw_timeline(); self.folder=None; self.zip_btn.configure(state='disabled'); self.progress['value']=0
        self.target.set('—'); self.tracking.set('In attesa'); self.right.set('—'); self.left.set('—'); self.count.set('—'); self.frame_text.set('Anteprima'); self.preview(); return True

    def start(self):
        if self.running or not self.video:return
        if self.dirty and not messagebox.askyesno('Revisione non salvata','Abbandonare le modifiche non salvate?',parent=self):return
        try:
            self.pending_clock=self.config_clock()
        except Exception as exc:
            messagebox.showerror('Sincronizzazione',str(exc),parent=self); return
        self.reset_review()
        parent=Path(__file__).resolve().parent/'risultati_pointing'
        try:parent.mkdir(parents=True,exist_ok=True)
        except OSError as exc:
            self.status.set(f'Impossibile creare la cartella risultati: {exc}'); messagebox.showerror('Cartella risultati',str(exc),parent=self); return
        self.rotation=int(self.rotation_var.get()); self.analysis_scenario=self.scenario.get(); stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.folder=Path(parent)/f'pointing_{self.video.stem}_{stamp}'
        args=SimpleNamespace(video=str(self.video),rotazione=self.rotation,modello_pose=Path(__file__).with_name('pose_landmarker_full.task'),output=self.folder,modalita=self.mode_var.get(),scenario=self.scenario.get(),tempos=self.tempos_var.get().strip() or None,offset_frame_tempos=self.pending_clock.offset)
        self.events=[]; self.table.delete(*self.table.get_children()); self.total_seconds=0; self.draw_timeline()
        self.last_img=None; self.meta=None; self.target.set('—'); self.tracking.set('Caricamento'); self.right.set('—'); self.left.set('—'); self.count.set('—'); self.frame_text.set('—'); self.progress['value']=0; self.draw_image()
        self.sync_btn.configure(state='disabled'); self.restore_btn.configure(state='disabled'); self.validation_btn.configure(state='disabled'); self.sync_text.set(self.clock_label(self.pending_clock)); self.bridge=Bridge(); self.bridge.paused=self.scenario.get()!='Monosoggetto'; self.running=True; self.paused=self.bridge.paused
        self.path_entry.configure(state='disabled'); self.path_btn.configure(state='disabled'); self.open_btn.configure(state='disabled'); self.start_btn.configure(state='disabled'); self.zip_btn.configure(state='disabled'); self.rot.configure(state='disabled'); self.mode.configure(state='disabled'); self.play_btn.configure(state='disabled',text='Riprendi'); self.stop_btn.configure(state='normal')
        self.status.set('Caricamento del motore V2.7.4 monosoggetto…' if self.analysis_scenario=='Monosoggetto' else 'Caricamento del motore V3.6 multipersona…'); bridge=self.bridge
        def worker():
            try: result=analizza_video(args,bridge); bridge.messages.put(('done',result))
            except Exception as exc: traceback.print_exc(); bridge.messages.put(('error',str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def play_pause(self):
        if not self.running or self.meta is None or str(self.play_btn['state'])=='disabled':return
        self.bridge.commands.put(('play' if self.paused else 'pause',)); self.play_btn.configure(state='disabled')

    def stop(self):
        if self.running:
            self.bridge.commands.put(('stop',)); self.stop_btn.configure(state='disabled'); self.play_btn.configure(state='disabled'); self.status.set('Chiusura degli eventi e raffinamento offline…')

    def select(self,e):
        if self.analysis_scenario == "Monosoggetto": return
        if not (self.running and self.paused and self.meta and self.image_rect and str(self.stop_btn['state'])!='disabled'):return
        x,y,w,h=self.image_rect
        if x<=e.x<x+w and y<=e.y<y+h:
            H,W=self.last_img.shape[:2]; self.bridge.commands.put(('select',self.meta['frame'],((e.x-x)*W/w,(e.y-y)*H/h)))

    def poll(self):
        if self.bridge:
            try:
                img,meta=self.bridge.frames.get_nowait(); self.last_img=img; self.meta=meta; self.paused=meta['paused']; self.draw_image()
                self.target.set('ID '+str(meta['target']) if meta['target'] is not None else 'Non selezionato')
                self.tracking.set(meta['stato'].replace('_',' ')); self.right.set(meta['destra'].replace('_',' ')); self.left.set(meta['sinistra'].replace('_',' '))
                self.frame_text.set(f"Frame {meta['frame']} · analisi {meta['tempo']:.2f}s · video {meta['tempo_video']:.2f}s · pose {meta['pose']}")
                if meta['totale']>0: self.progress['value']=100*(meta['frame']+1)/meta['totale']; self.total_seconds=meta['durata_analisi']
                if self.running and str(self.stop_btn['state'])!='disabled':
                    self.play_btn.configure(state='normal',text='Riprendi' if self.paused else 'Pausa')
                    if meta['stato'] in ('SELEZIONA','PERSA_O_AMBIGUA','INCROCIO_POSSIBILE','PIU_PERSONE_RILEVATE') and self.paused: self.status.set('Clicca sul target, poi premi Riprendi.')
            except queue.Empty: pass
            while True:
                try: typ,val=self.bridge.messages.get_nowait()
                except queue.Empty: break
                if typ=='note':self.status.set(val)
                else: self.finish(typ,val)
        if not self.closing or self.running:self.after(40,self.poll)

    def finish(self,typ,val):
        self.running=False; self.sync_btn.configure(state='normal'); self.restore_btn.configure(state='normal'); self.path_entry.configure(state='normal'); self.path_btn.configure(state='normal'); self.play_btn.configure(state='disabled'); self.stop_btn.configure(state='disabled'); self.open_btn.configure(state='normal'); self.start_btn.configure(state='normal'); self.rot.configure(state='readonly'); self.mode.configure(state='readonly')
        if typ=='error':
            self.status.set('Errore: '+val+' — eventuali file parziali non sono risultati definitivi.'); messagebox.showerror('Analisi interrotta',val)
        else:
            self.folder=Path(val); self.zip_btn.configure(state='normal')
            try:
                self.open_review(self.folder); self.status.set('Risultati automatici salvati. Puoi revisionare gli eventi senza rieseguire MediaPipe.')
            except Exception as exc:
                self.status.set('Risultati automatici salvati, ma revisione non disponibile: '+str(exc)); messagebox.showerror('Revisione',str(exc),parent=self)
        if self.closing:self.destroy()

    def draw_image(self):
        if not hasattr(self,'canvas'):return
        self.canvas.delete('all'); cw,ch=self.canvas.winfo_width(),self.canvas.winfo_height(); self.image_rect=None
        if cw<5 or ch<5:return
        if self.last_img is None:
            self.canvas.create_text(cw/2,ch/2,text='Nessun video in visualizzazione',fill='#acbacc',font=('Helvetica',14)); return
        im=Image.fromarray(cv2.cvtColor(self.last_img,cv2.COLOR_BGR2RGB)); scale=min(cw/im.width,ch/im.height); w=max(1,round(im.width*scale)); h=max(1,round(im.height*scale)); im=im.resize((w,h),Image.Resampling.BILINEAR); self.photo=ImageTk.PhotoImage(im); x=(cw-w)//2;y=(ch-h)//2; self.canvas.create_image(x,y,image=self.photo,anchor='nw'); self.image_rect=(x,y,w,h)

    def reset_review(self):
        self.pause_review(); self.release_review_cap(); self.clock=None; self.gt_rows=[]; self.validation_result=None; self.zoom_var.set('1x'); self.zoom_start=0.; self.zoom_box.configure(state='disabled'); self.validation_btn.configure(state='disabled')
        self.review_ready=False; self.revision=Revisione(); self.summary={}; self.dirty=False; self.edit_id=None
        self.quality_text.set('Nessuna analisi'); self.review_text.set('Revisione non disponibile'); self.edit_status.set('Seleziona un evento oppure aggiungine uno.')
        for v in self.edit_values:v.set('')
        self.edit_hand.set('Non specificata')
        for w in self.review_controls:w.configure(state='disabled')
        self.hand_box.configure(state='disabled')

    def open_review(self,folder):
        cap=cv2.VideoCapture(str(self.video))
        try:self.fps=float(cap.get(cv2.CAP_PROP_FPS)); self.nframes=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:cap.release()
        if not math.isfinite(self.fps) or self.fps<=0 or self.nframes<=0:raise ValueError('Durata o FPS non validi per la revisione.')
        self.clock=restore_clock(folder,self.fps,self.nframes); self.total_seconds=self.clock.end
        self.sync_text.set(self.clock_label(self.clock))
        auto,details=carica(folder); self.revision=Revisione(auto); self.revision.restore(folder); self.summary=tracking_summary(folder); self.details=details; self.review_ready=True
        self.seekbar.configure(to=max(1,self.nframes-1)); self.review_frame=0
        for w in self.review_controls:w.configure(state='normal')
        self.hand_box.configure(state='readonly'); self.zoom_box.configure(state='readonly'); self.validation_btn.configure(state='normal'); self.refresh_events(); self.seek(0)

    def refresh_events(self,selected=None):
        self.table_refresh=True
        self.table.delete(*self.table.get_children())
        for e in self.revision.eventi:
            self.table.insert('', 'end',iid=e.id,values=(e.id,e.mano,f'{e.start:.3f}',f'{e.pointing:.3f}',f'{e.end:.3f}',e.qualita,e.origine,e.segmento))
        self.table_refresh=False
        self.count.set(f'{len(self.revision.automatici)} auto / {len(self.revision.eventi)} revis.')
        q=self.summary; n=q.get('frames',0); act=q.get('active',0); hands=q.get('hands',0); ex=sum(x.get('qualita')=='escluso_interruzione' for x in getattr(self,'details',[]));
        self.quality_text.set(f'{n} frame elaborati\nTracking attivo: {act/n:.1%}\nAlmeno una mano: {hands/act:.1%} dei frame attivi\nInterruzioni escluse: {ex} (per mano)' if n and act else f'{n} frame · nessun tracking attivo')
        if selected and self.table.exists(selected):self.table.selection_set(selected); self.table.see(selected)
        self.draw_timeline()

    def draw_timeline(self):
        if not hasattr(self,'timeline'):return
        p=THEMES[self.theme]; c=self.timeline;c.delete('all'); w=c.winfo_width(); t=self.total_seconds
        if w<30 or t<=0:return
        lo,hi=self.timeline_range(); span=max(hi-lo,1e-9); left=8; usable=w-16; x=lambda sec:left+min(span,max(0,sec-lo))*usable/span
        c.create_rectangle(left,6,w-8,20,fill=p['btn'],outline='')
        for e in self.revision.eventi:
            if e.end<lo or e.start>hi:continue
            col=p['accent'] if e.qualita=='Rigoroso' else '#4c86ca' if e.qualita=='Manuale' else p['warn'] if e.qualita in ('Stimato','Mista') else p['muted']
            c.create_rectangle(x(e.start),6,max(x(e.start)+2,x(e.end)),20,fill=col,outline=''); c.create_line(x(e.pointing),4,x(e.pointing),22,fill=p['fg']) if lo<=e.pointing<=hi else None
        c.create_rectangle(left,26,w-8,34,fill=p['btn'],outline='')
        for a,b,state in self.summary.get('runs',[]):
            stop=self.clock.next_time(b) if self.clock else b+1/max(1,self.fps)
            if stop<lo or a>hi:continue
            col=p['danger'] if state=='target' else p['warn'] if state=='mani' else p['accent']
            c.create_rectangle(x(a),26,max(x(a)+1,x(stop)),34,fill=col,outline='')
        for a,b,cend in self.gt_rows:
            if cend>=lo and a<=hi:c.create_rectangle(x(a),21,max(x(a)+1,x(cend)),25,fill='#8b7bdc',outline='')
        if self.review_ready and lo<=self.clock.time(self.review_frame)<=hi:c.create_line(x(self.clock.time(self.review_frame)),2,x(self.clock.time(self.review_frame)),37,fill=p['fg'],width=2)
        for i in range(5):
            v=lo+span*i/4;c.create_text(left+usable*i/4,46,text=f'{v:.1f}s',fill=p['muted'],anchor='w' if i==0 else 'e' if i==4 else 'center',font=('Helvetica',9))

    def timeline_click(self,e):
        if not self.review_ready or self.running:return
        lo,hi=self.timeline_range(); t=lo+max(0,min(1,(e.x-8)/max(1,self.timeline.winfo_width()-16)))*(hi-lo)
        self.seek(self.clock.frame(t))

    def slider_seek(self,value):
        if self.review_ready and not getattr(self,'seeking',False):self.seek(round(float(value)))

    def seek(self,frame):
        if self.running or not self.review_ready:return
        frame=max(0,min(self.nframes-1,int(frame)))
        if self.review_cap is None:self.review_cap=cv2.VideoCapture(str(self.video))
        cap=self.review_cap
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=frame:cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
        ok,img=cap.read()
        if not ok:self.pause_review(); self.status.set('Fotogramma non leggibile.'); return
        if self.rotation:img=cv2.rotate(img,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[self.rotation])
        self.review_frame=frame; self.seeking=True; self.seek_var.set(frame); self.seeking=False; self.last_img=img; self.draw_image(); self.follow_zoom(); self.draw_timeline()
        t=self.clock.time(frame); last=self.summary.get('last'); suffix=' · NON ANALIZZATO' if last is None or t>last+1e-6 else ''
        self.review_text.set(f'Frame {frame} · {t:.3f} s'); self.frame_text.set(f'Analisi {t:.3f} s · video {frame/self.fps:.3f} s'+suffix)
        self.tracking.set('Revisione'); self.target.set('—'); self.right.set('—'); self.left.set('—')

    def review_event(self,e=None):
        if self.running or not self.review_ready or self.table_refresh or not self.table.selection():return
        id=self.table.selection()[0]; ev=next((x for x in self.revision.eventi if x.id==id),None)
        if ev is None:return
        self.edit_id=id
        for v,x in zip(self.edit_values,(ev.start,ev.pointing,ev.end)):v.set(f'{x:.9f}')
        self.edit_hand.set(ev.mano); self.edit_status.set('Modifica '+id); self.pause_review(); self.seek(self.clock.frame(ev.pointing))

    def new_event(self):
        if not self.review_ready:return
        self.edit_id=None; self.table.selection_remove(*self.table.selection()); self.edit_values[0].set(f'{self.clock.time(self.review_frame):.9f}'); self.edit_values[1].set(''); self.edit_values[2].set(''); self.edit_hand.set('Non specificata'); self.edit_status.set('Nuovo evento: imposta le tre fasi.')

    def mark(self,i):
        if self.review_ready:self.edit_values[i].set(f'{self.clock.time(self.review_frame):.9f}')

    def apply_edit(self):
        if not self.review_ready:return
        try:id=self.revision.update(self.edit_id,*(v.get().replace(',','.') for v in self.edit_values),self.edit_hand.get(),self.total_seconds)
        except ValueError as exc:messagebox.showerror('Triplette non valide',str(exc),parent=self); return
        self.dirty=True; self.refresh_events(id); self.edit_status.set('Applicato '+id+' · da salvare')

    def delete_event(self):
        if not self.review_ready or not self.table.selection():return
        id=self.table.selection()[0]
        if messagebox.askyesno('Elimina evento',f'Eliminare {id} dalla revisione? Il risultato automatico resta intatto.',parent=self) and self.revision.delete(id):
            self.dirty=True; self.refresh_events(); self.new_event()

    def undo(self):
        if self.revision.undo():self.dirty=True; self.refresh_events(); self.new_event(); self.edit_status.set('Ultima modifica annullata.')

    def save_review(self):
        if not self.review_ready or not self.folder:return False
        try:
            self.revision.save(self.folder,dict(video=self.video.name,rotazione=self.rotation,fps=self.fps,scenario=self.analysis_scenario,ultimo_frame_analizzato_s=self.summary.get('last')))
            meta_path=self.folder/'revisione_v41'/'metadati.json'; md=json.loads(meta_path.read_text(encoding='utf-8')); md.update(self.clock.metadata(),unita_annotazioni='secondi relativi al primo frame analizzato (frame zero)',versione_gui='4.3'); meta_path.write_text(json.dumps(md,indent=2,ensure_ascii=False),encoding='utf-8')
            self.dirty=False; self.status.set('Revisione salvata in '+str(self.folder/'revisione_v41')); return True
        except OSError as exc:messagebox.showerror('Salvataggio',str(exc),parent=self); return False

    def choose_archive(self):
        if self.running:return
        if not self.video:messagebox.showinfo('Apri risultati','Carica prima il video originale.',parent=self); return
        if self.dirty and not messagebox.askyesno('Revisione non salvata','Abbandonare le modifiche non salvate?',parent=self):return
        self.pause_review()
        path=filedialog.askopenfilename(parent=self,title='Apri risultati',filetypes=[('Archivio ZIP','*.zip')])
        if path:self.restore_archive(path)

    def restore_archive(self,source):
        # Importa in una cartella nuova: non altera lo ZIP o il risultato precedente.
        if not self.video:return
        try:
            parent=Path(__file__).resolve().parent/'risultati_pointing'; parent.mkdir(exist_ok=True)
            dst=parent/f'revisione_{self.video.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}'; dst.mkdir()
            source=Path(source).expanduser().resolve()
            if source.is_dir():shutil.copytree(source,dst,dirs_exist_ok=True)
            else:
                with zipfile.ZipFile(source) as z:
                    names=[n for n in z.namelist() if not n.endswith('/') and not n.startswith('__MACOSX/')]
                    roots=[n for n in names if n.endswith('/tracking.csv') or n=='tracking.csv']
                    if len(roots)!=1:raise ValueError('Lo ZIP deve contenere una sola analisi con tracking.csv.')
                    prefix=roots[0][:-len('tracking.csv')]
                    for n in names:
                        if not n.startswith(prefix):continue
                        rel=Path(n[len(prefix):]); out=(dst/rel).resolve()
                        if dst.resolve() not in out.parents:raise ValueError('Percorso non valido nello ZIP.')
                        out.parent.mkdir(parents=True,exist_ok=True); out.write_bytes(z.read(n))
            if not (dst/'tracking.csv').is_file():raise ValueError('tracking.csv mancante.')
            # Le correzioni di una precedente revisione non vengono importate come automatiche.
            self.reset_review(); self.folder=dst; self.rotation=int(self.rotation_var.get()); self.analysis_scenario='Non specificato (importazione)'; self.open_review(dst); self.zip_btn.configure(state='normal'); self.status.set('Analisi precedente caricata. Verifica che video e rotazione corrispondano; i registri automatici restano immutati.')
        except Exception as exc:messagebox.showerror('Importa risultati',str(exc),parent=self)

    def export(self):
        if not self.folder or self.running:return
        if self.review_ready and not self.save_review():return
        dst=filedialog.asksaveasfilename(defaultextension='.zip',initialfile=self.folder.name+'.zip',filetypes=[('Archivio ZIP','*.zip')]);
        if not dst:return
        path=Path(dst)
        if self.folder.resolve() in path.resolve().parents:messagebox.showerror('Esportazione','Scegli una destinazione esterna alla cartella dei risultati.');return
        try: shutil.make_archive(str(path.with_suffix('')),'zip',root_dir=self.folder.parent,base_dir=self.folder.name); self.status.set('ZIP esportato: '+str(path.with_suffix('.zip')))
        except OSError as exc:messagebox.showerror('Esportazione',str(exc))

    def clock_label(self,clock):
        if clock.kind=='tempos':
            return f'Kinect · offset {clock.offset} · {clock.n}/{clock.source_count} frame/timestamp · durata analisi {clock.end:.2f} s (video {((clock.n-1)/clock.fps):.2f} s)'
        return 'Tempo video (FPS nominali) · nessun tempos applicato'

    def config_clock(self):
        if not self.video:raise ValueError('Apri prima un video.')
        cap=cv2.VideoCapture(str(self.video))
        try:fps=float(cap.get(cv2.CAP_PROP_FPS)); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:cap.release()
        off=self.offset_var.get().strip()
        return make_clock(fps,n,self.tempos_var.get().strip() or None,int(off) if off else None)

    def sync_dialog(self):
        if self.running:return
        if not self.video:messagebox.showinfo('Sincronizzazione','Apri prima un video.',parent=self); return
        win=tk.Toplevel(self); win.title('Sincronizzazione e riferimento'); win.geometry('760x320'); win.transient(self); win.grab_set()
        p=THEMES[self.theme]; win.configure(bg=p['panel'],padx=14,pady=12)
        def label(t):tk.Label(win,text=t,bg=p['panel'],fg=p['fg'],anchor='w',justify='left',wraplength=710).pack(fill='x',pady=4)
        label('La mappa tempos è opzionale e viene applicata prima della nuova analisi. Gli ZIP già elaborati mantengono il proprio orologio.')
        temp=tk.StringVar(value=self.tempos_var.get()); off=tk.StringVar(value=self.offset_var.get())
        if not temp.get() and self.video.stem.startswith('video'):
            cand=self.video.with_name('tempos'+self.video.stem[5:]+'.txt')
            if cand.is_file():temp.set(str(cand))
        label('File tempos (lascia vuoto per usare FPS nominali)')
        r=ttk.Frame(win); r.pack(fill='x'); ttk.Entry(r,textvariable=temp).pack(side='left',fill='x',expand=True)
        ttk.Button(r,text='Sfoglia',command=lambda:self.choose_file(temp,'Seleziona tempos',win)).pack(side='left'); ttk.Button(r,text='Rimuovi',command=lambda:temp.set('')).pack(side='left')
        label('Offset frame → riga tempos (indice da zero; obbligatorio se le lunghezze differiscono)')
        ttk.Entry(win,textvariable=off,width=10).pack(anchor='w')
        def apply():
            old=(self.tempos_var.get(),self.offset_var.get()); self.tempos_var.set(temp.get()); self.offset_var.set(off.get())
            try:clock=self.config_clock()
            except Exception as exc:
                self.tempos_var.set(old[0]); self.offset_var.set(old[1]); messagebox.showerror('Sincronizzazione',str(exc),parent=win);return
            self.sync_text.set(('Prossima analisi: ' if self.review_ready else '')+self.clock_label(clock)); win.destroy()
        ttk.Button(win,text='Verifica e applica alla prossima analisi',command=apply).pack(anchor='e',pady=8)

    def choose_file(self,var,title,parent):
        try:path=filedialog.askopenfilename(parent=parent,title=title,filetypes=[('File di testo','*.txt'),('Tutti i file','*')])
        except tk.TclError:return
        if path:var.set(path)

    def validation(self):
        if not self.review_ready or self.running:return
        self.pause_review()
        win=tk.Toplevel(self); win.title('Validazione automatica · tIoU 0.50'); win.geometry('780x490'); win.transient(self); win.grab_set()
        p=THEMES[self.theme]; win.configure(bg=p['panel'],padx=15,pady=12)
        def label(t):tk.Label(win,text=t,bg=p['panel'],fg=p['fg'],anchor='w',justify='left',wraplength=730).pack(fill='x',pady=4)
        label('Confronto delle sole predizioni automatiche, non delle annotazioni revisionate. Verifica che il ground truth appartenga allo stesso video e allo stesso target.')
        label(self.clock_label(self.clock))
        if not self.gt_var.get():
            cand=self.video.with_name('visual_analysis.txt')
            if cand.is_file():self.gt_var.set(str(cand))
        r=ttk.Frame(win); r.pack(fill='x'); ttk.Entry(r,textvariable=self.gt_var).pack(side='left',fill='x',expand=True); ttk.Button(r,text='Sfoglia GT',command=lambda:self.choose_file(self.gt_var,'Ground truth',win)).pack(side='left')
        r=ttk.Frame(win); r.pack(fill='x',pady=5); ttk.Combobox(r,textvariable=self.gt_kind,values=('Unix Kinect','Relativo (secondi)'),state='readonly',width=22).pack(side='left')
        confirmed=tk.BooleanVar(value=False); ttk.Checkbutton(win,text='Confermo video, target e riferimento temporale del ground truth',variable=confirmed).pack(anchor='w')
        output=tk.Label(win,bg=p['bg'],fg=p['fg'],justify='left',anchor='nw',font=('Helvetica',12),padx=12,pady=10); output.pack(fill='both',expand=True,pady=8)
        def run():
            if not confirmed.get():messagebox.showerror('Validazione','Conferma la corrispondenza del ground truth.',parent=win);return
            try:r,gt=validate(self.folder,self.clock,self.revision.automatici,self.gt_var.get().strip(),self.gt_kind.get())
            except Exception as exc:messagebox.showerror('Validazione',str(exc),parent=win);return
            self.gt_rows=gt; self.validation_result=r; self.draw_timeline()
            fmt=lambda v: 'n.d.' if v is None else f'{v:.2%}'
            ms=lambda v: 'n.d.' if v is None else f'{1000*v:.1f} ms'
            output.configure(text=f"GT: {r['ground_truth']}    Predizioni: {r['predizioni']}    TP: {r['TP']}    FP: {r['FP']}    FN: {r['FN']}\n\nPrecision: {fmt(r['precision'])}    Recall: {fmt(r['recall'])}    F1: {fmt(r['f1'])}\n\ntIoU medio TP: {fmt(r['tiou_media_TP'])}\nMAE START: {ms(r['MAE_START_s'])}    POINTING: {ms(r['MAE_POINTING_s'])}    END: {ms(r['MAE_END_s'])}\n\nFrame non attivi: {r['frame_non_attivi']} / {r['frame_analizzati']}\nReport in validazione_v42 · fascia viola = ground truth")
            self.status.set('Validazione salvata (solo predizioni automatiche). Esporta ZIP per includerla.')
        ttk.Button(win,text='Calcola metriche e salva report',command=run).pack(anchor='e')

    def timeline_range(self):
        zoom=int(self.zoom_var.get().rstrip('x')); span=self.total_seconds/zoom
        lo=max(0,min(self.zoom_start,self.total_seconds-span)); return lo,lo+span

    def zoom_changed(self):
        if not self.review_ready:return
        span=self.total_seconds/int(self.zoom_var.get().rstrip('x')); self.zoom_start=self.clock.time(self.review_frame)-span/2; self.draw_timeline()

    def follow_zoom(self):
        lo,hi=self.timeline_range(); t=self.clock.time(self.review_frame)
        if t<lo or t>hi:self.zoom_start=t-(hi-lo)/2

    def release_review_cap(self):
        if self.review_cap is not None:self.review_cap.release(); self.review_cap=None

    def pause_review(self):
        self.review_play=False
        if self.play_job is not None:self.after_cancel(self.play_job); self.play_job=None
        if hasattr(self,'review_play_btn'):self.review_play_btn.configure(text='▶ Revisione')

    def toggle_review_play(self):
        if not self.review_ready or self.running:return
        if self.review_play:self.pause_review();return
        if self.review_frame>=self.nframes-1:self.seek(0)
        self.review_play=True; self.review_play_btn.configure(text='⏸ Revisione'); self.review_tick()

    def review_tick(self):
        self.play_job=None
        if not self.review_play:return
        if self.review_frame>=self.nframes-1:self.pause_review();return
        prev=self.review_frame; self.seek(prev+1)
        if self.review_play and self.review_frame>prev:self.play_job=self.after(max(1,round(1000/self.fps)),self.review_tick)
        else:self.pause_review()

    def close(self):
        if self.running:
            if not messagebox.askyesno('Termina analisi','Terminare e salvare i risultati elaborati finora?'):return
            self.closing=True; self.stop()
        else:
            if self.dirty and not messagebox.askyesno('Revisione non salvata','Uscire senza salvare le modifiche?',parent=self):return
            self.pause_review(); self.release_review_cap(); self.destroy()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Pointing Studio V4.3')
    parser.add_argument('--video',help='Percorso del video da caricare senza Finder')
    parser.add_argument('--rotazione',type=int,choices=(0,90,180,270),default=0)
    parser.add_argument('--tempos',help='File timestamps Kinect (opzionale)')
    parser.add_argument('--offset-frame-tempos',type=int,default=None)
    parser.add_argument('--ground-truth',help='File annotazioni di riferimento (opzionale)')
    parser.add_argument('--scenario',choices=('Monosoggetto','Multipersona'),default='Multipersona')
    parser.add_argument('--risultati',help='Cartella o ZIP di una precedente analisi da revisionare')
    args=parser.parse_args()
    if args.risultati and not args.video:parser.error('--risultati richiede --video')
    app=Studio(); app.rotation_var.set(str(args.rotazione)); app.scenario.set(args.scenario)
    if args.video:
        def startup():
            if app.load_video(args.video):
                app.tempos_var.set(args.tempos or ''); app.offset_var.set('' if args.offset_frame_tempos is None else str(args.offset_frame_tempos)); app.gt_var.set(args.ground_truth or '')
                if args.tempos:
                    try:app.sync_text.set(app.clock_label(app.config_clock()))
                    except Exception as exc:app.status.set(str(exc))
                if args.risultati:app.restore_archive(args.risultati)
        app.after(100,startup)
    app.mainloop()
