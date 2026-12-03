"""Costanti del rilevatore e impostazioni del video."""




# ----------------------------- Configurazione -----------------------------
VIDEO_PREDEFINITO = None    # oppure "/percorso/video.avi" (utile col tasto Play di VS Code)
LARGHEZZA_CAMERA, ALTEZZA_CAMERA = 1280, 720
LARGHEZZA_VISTA_MAX = 1280  # dimensioni massime dell'immagine mostrata
ALTEZZA_VISTA_MAX = 800
FRAME_SMOOTHING = 9         # frame usati per stabilizzare il risultato
TOLLERANZA_ASSENZA = 8      # frame di assenza prima di chiudere un evento
MIN_DURATA_RIEPILOGO = 0.3  # secondi: eventi piu' brevi non compaiono nel riepilogo
NOME_FINESTRA = "Rilevatore di pointing"


GESTI_ATTIVI = ("Pointing", "Braccio teso")

# Landmark delle mani
POLSO = 0
INDICE_MCP, INDICE_PIP, INDICE_TIP = 5, 6, 8
MEDIO_MCP, MEDIO_PIP, MEDIO_TIP = 9, 10, 12
ANULARE_PIP, ANULARE_TIP = 14, 16
MIGNOLO_PIP, MIGNOLO_TIP = 18, 20

# (spalla, gomito, polso) di ogni braccio, con etichetta anatomica
BRACCIA = {"Sinistra": (11, 13, 15), "Destra": (12, 14, 16)}

# Corpo intero SENZA testa (indici MediaPipe Pose: 11-12 spalle, 13-14 gomiti, 15-16 polsi,
# 23-24 anche, 25-26 ginocchia, 27-28 caviglie). I landmark del viso (0-10) non si usano.
SEGMENTI_CORPO = [(11, 12), (11, 23), (12, 24), (23, 24),          # busto
                  (11, 13), (13, 15), (12, 14), (14, 16),          # braccia
                  (23, 25), (25, 27), (24, 26), (26, 28)]          # gambe
VISIBILITA_MIN = 0.5

# Vincolo "braccio staccato dal corpo" (pointing valido solo se il braccio e' lontano dal busto)
STACCO_ANGOLO_MIN = 40      # gradi minimi tra braccio (spalla->polso) e asse del busto (in 2D)
ROI_FATTORE = 3.6           # lato della zona di ricerca mani = fattore x lunghezza del busto

# Codici delle frecce restituiti da cv2.waitKeyEx (cambiano da sistema a sistema)
FRECCIA_SX = (2424832, 63234, 65361, 2)
FRECCIA_DX = (2555904, 63235, 65363, 3)

DIREZIONI = ["destra", "alto-destra", "alto", "alto-sinistra",
             "sinistra", "basso-sinistra", "basso", "basso-destra"]

# Angolo di profondità stimato del braccio rispetto al piano immagine.
# z negativa: verso camera; z positiva: lontano dalla camera.
SOGLIA_PROFONDITA = 25.0
SOGLIA_Z_DOMINANTE = 60.0

# Annotazioni temporali TXT (soglie iniziali da validare sul dataset).
ANGOLO_INIZIO_MOVIMENTO = 25.0
ANGOLO_RIPOSO = 20.0
DURATA_RIPOSO = 0.12
DURATA_CONFERMA_POINTING = 0.12
MAX_ATTESA_POINTING = 3.0
MAX_GAP_OSSERVAZIONI = 0.5

# Segmentazione cinematica: velocità in larghezze delle spalle al secondo.
# Valori sperimentali, non ancora calibrati su video reali.
VELOCITA_MOVIMENTO = 0.45
VELOCITA_QUIETE = 0.20
DURATA_MOVIMENTO = 0.12
DURATA_QUIETE_CINEMATICA = 0.20
FINESTRA_FINE_MOVIMENTO = 1.5
MAX_GAP_CINEMATICA = 0.30

# V2.2: soglie sperimentali per gli angoli interni PIP e DIP (in gradi).
# Metodo "2d" per confrontare la V2.1 senza cambiare il resto del programma.
METODO_DITA = "3d"
ANGOLO_INDICE_PIP_MIN = 145.0
ANGOLO_INDICE_DIP_MIN = 145.0
ANGOLO_ALTRE_PIP_MIN = 155.0
ANGOLO_ALTRE_DIP_MIN = 155.0

# V2.3: geometria del braccio. Metodo "2d" ripristina la V2.2.
METODO_BRACCIO = "3d"
# Postura compatibile con un appoggio: tutti i criteri devono essere veri.
RIPOSO_BRACCIO_SUP_2D_MAX = 35.0
RIPOSO_BRACCIO_SUP_3D_MAX = 60.0
RIPOSO_GOMITO_MAX = 125.0
RIPOSO_POLSO_BASSO_MIN = 0.25  # proiezione verso il basso / lunghezza dei segmenti
# Recupero prudente di un braccio proteso lungo Z, anche lontano dalla camera.
BRACCIO_Z_MIN = 60.0
BRACCIO_Z_REACH_MIN = 0.85
BRACCIO_Z_SOLLEVAMENTO_MIN = 45.0
BRACCIO_Z_STACCO_MIN = 55.0

# V2.5: soglie sperimentali, utilizzate solo in batch monosoggetto.
VISIBILITA_MARGINALE_MIN = 0.30
VISIBILITA_DISTANZA_MANO_MAX = 0.15  # frazione della lunghezza stimata del busto
VISIBILITA_MARGINE_RIVALE = 0.12
