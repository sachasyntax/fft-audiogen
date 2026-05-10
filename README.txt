═══════════════════════════════════════════════════════════════
TRAINGENERATE — usage reference
═══════════════════════════════════════════════════════════════

PIPELINE MONO
─────────────
monotrainer → monogenerate / livegenerate

PIPELINE STEREO
───────────────
stereotrainer → stereogenerate / livegenerate (mono fallback)


───────────────────────────────────────────────────────────────
MONOTRAINER
───────────────────────────────────────────────────────────────

python monotrainer.py --dataset ./wavs --output model.npz

python monotrainer.py --dataset ./wavs --output model.npz \
  --clusters 16 --mel-bands 64 --pca-dims 24 --chunk-size 16

python monotrainer.py --dataset ./wavs --output model.npz \
  --clusters 48 --mel-bands 128 --pca-dims 40 --chunk-size 24

--clusters      numero di regioni sonore apprese
                basso (8-16): meno varietà, transizioni più prevedibili
                alto (32-64): più varietà, struttura più fine
                consigliato: dataset piccolo → 16, grande/vario → 48

--mel-bands     risoluzione frequenziale dell'analisi
                64: default, ok per texture e noise
                128: meglio per materiale timbrico ricco (jazz, acustico)

--pca-dims      dimensioni dello spazio latente
                16-24: compresso, cluster più coesi
                32-48: più dettaglio, utile con mel-bands alto

--chunk-size    frame per chunk (1 frame ≈ 11.6ms a 44.1kHz/hop512)
                16 ≈ 185ms: granularità fine, buono per texture e glitch
                24 ≈ 278ms: cattura fraseggio, buono per jazz/melodico
                32 ≈ 371ms: segmenti lunghi, transizioni lente

--max-frames    cap RAM durante training
                200000: default
                alzare se dataset grande e RAM disponibile (400000-800000)


───────────────────────────────────────────────────────────────
STEREOTRAINER
───────────────────────────────────────────────────────────────

python stereotrainer.py --dataset ./wavs --output model_stereo.npz

python stereotrainer.py --dataset ./wavs --output model_stereo.npz \
  --clusters 32 --mel-bands 128 --pca-dims 32 --chunk-size 16

stessi parametri di monotrainer.
salva mag_chunks_L e mag_chunks_R separati.
il clustering avviene sul canale mid — la stereo info è preservata
solo nella sintesi, non influenza la struttura Markov.
se il dataset è mono i due canali saranno identici.


───────────────────────────────────────────────────────────────
MONOGENERATE
───────────────────────────────────────────────────────────────

python monogenerate.py --model model.npz --output out.wav --duration 60

python monogenerate.py --model model.npz --output out.wav \
  --duration 120 --k 4 --temp 0.3 --chaos 0.0

python monogenerate.py --model model.npz --output out.wav \
  --duration 60 --k 20 --temp 2.0 --chaos 0.5

python monogenerate.py --model model.npz --output out.wav \
  --duration 30 --k 50 --temp 5.0 --chaos 1.0 --start-cluster 3

--duration      secondi di output

--k             candidati chunk per selezione
                basso (3-6): ripete pattern simili, timbro stabile
                alto (20-50): più varietà nella selezione locale

--temp          temperatura della distribuzione di selezione chunk
                basso (0.1-0.5): sceglie sempre il più simile, coerente
                alto (2.0-5.0): selezione più casuale tra i candidati

--chaos         influenza sulla navigazione tra cluster
                0.0: segue la matrice Markov appresa dal dataset
                0.5: blend tra Markov e contiguità spettrale
                1.0: random uniforme, ignora struttura appresa

--start-cluster forza cluster iniziale (0 a n_clusters-1)
                -1: random (default)

intenzioni:
  texture coerente e lenta    →  --k 4 --temp 0.3 --chaos 0.0
  deriva libera                →  --k 8 --temp 1.0 --chaos 0.3
  glitch e discontinuità       →  --k 30 --temp 4.0 --chaos 0.8
  rumore puro                  →  --k 50 --temp 5.0 --chaos 1.0


───────────────────────────────────────────────────────────────
STEREOGENERATE
───────────────────────────────────────────────────────────────

python stereogenerate.py --model model_stereo.npz --output out.wav --duration 60

stessi parametri di monogenerate.
richiede modello generato con stereotrainer (mag_chunks_L/R).
se il modello è mono fa fallback su entrambi i canali identici.
output: wav stereo a 2 canali.


───────────────────────────────────────────────────────────────
LIVEGENERATE
───────────────────────────────────────────────────────────────

python livegenerate.py --model model.npz

compatibile con modelli mono e stereo (output sempre mono).

CONTROLLI
  click + trascina nel canvas   aggiorna parametri in tempo reale
  asse X (sinistra→destra)      k basso→alto, chaos basso→alto
  asse Y (alto→basso)           temp alto→basso, stay alto→basso
  ESC                           chiudi

--k / chaos (asse X)
  sinistra:  k=3, chaos=0   → selezione deterministica, cluster stabili
  destra:    k=50, chaos=1  → massima varietà e deriva

--temp / stay (asse Y)
  alto:      temp=5, stay=3   → selezione chunk casuale, cluster persistenti
  basso:     temp=0.1, stay=0.1 → chunk più simile, cambio cluster frequente

stay moltiplica il dwell medio appreso dal dataset.
valori alti = rimane più a lungo nello stesso cluster prima di spostarsi.

intenzioni live:
  drone stabile              →  sinistra + alto (basso chaos, alto stay)
  improvvisazione guidata    →  centro, muovere lentamente
  texture caotica            →  destra + basso (alto chaos, basso stay)
  esplorazione cluster       →  destra + alto (alto k, stay lungo)


───────────────────────────────────────────────────────────────
NOTE
───────────────────────────────────────────────────────────────

SR atteso: 44100Hz. file a SR diverso vengono accettati ma non
resampliati — usare sox o ffmpeg prima del training se necessario.

  ffmpeg -i input.wav -ar 44100 output.wav

modelli npz non sono compatibili tra mono e stereotrainer se si
vogliono usare i canali L/R separati in STEREOGENERATE.
monogenerate funziona con entrambi i tipi di modello.

dimensione modello su disco ≈ n_chunks × chunk_size × N_FFT × 4 byte
con chunk_size=16, 100k frame, clusters=32: circa 800MB–1.5GB.