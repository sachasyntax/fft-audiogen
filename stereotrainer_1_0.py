"""
train.py — mel + PCA + MiniBatchKMeans + chunk Markov
usage: python train.py --dataset ./wavs --output model.npz
       python train.py --dataset ./wavs --output model.npz --clusters 32 --mel-bands 128 --pca-dims 32 --chunk-size 16
"""
import argparse
import numpy as np
import soundfile as sf
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import normalize

# ── costanti ──────────────────────────────────────────────────────────────────
SR_TARGET = 44100
WIN       = 2048
HOP       = 512
N_FFT     = WIN // 2 + 1

def resample_mono(audio, sr):
    """converti a mono, lascia sr (resample esterno se necessario)"""
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)

def split_channels(audio):
    """ritorna (L, R) — se mono duplica"""
    if audio.ndim == 1:
        return audio.astype(np.float32), audio.astype(np.float32)
    return audio[:, 0].astype(np.float32), audio[:, 1].astype(np.float32)

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def build_mel_filterbank(n_fft, n_mels, sr):
    """filterbank mel numpy-only"""
    low  = hz_to_mel(0)
    high = hz_to_mel(sr / 2)
    mels = np.linspace(low, high, n_mels + 2)
    hz   = mel_to_hz(mels)
    bins = np.floor((n_fft) * hz / (sr / 2)).astype(int)
    bins = np.clip(bins, 0, n_fft - 1)
    fb   = np.zeros((n_mels, n_fft), dtype=np.float32)
    for m in range(1, n_mels + 1):
        lo, center, hi = bins[m-1], bins[m], bins[m+1]
        if center > lo:
            fb[m-1, lo:center] = (np.arange(lo, center) - lo) / (center - lo + 1e-8)
        if hi > center:
            fb[m-1, center:hi] = (hi - np.arange(center, hi)) / (hi - center + 1e-8)
    return fb

def extract_frames(audio):
    """FFT magnitude su tutti i frame, batch via stride"""
    n = (len(audio) - WIN) // HOP
    if n <= 0:
        return None, None
    idx    = np.arange(n)[:, None] * HOP + np.arange(WIN)
    frames = audio[idx] * np.hanning(WIN).astype(np.float32)
    mags   = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
    return mags  # (N, N_FFT)

def mags_to_mel(mags, fb):
    """applica filterbank mel → log"""
    mel = mags @ fb.T  # (N, n_mels)
    return np.log1p(mel)

def group_chunks(features, chunk_size):
    """
    raggruppa frame in chunk sovrapposti 50%
    ritorna array (n_chunks, chunk_size, n_features) e indici frame
    """
    n = len(features)
    step = chunk_size // 2
    chunks, starts = [], []
    for i in range(0, n - chunk_size + 1, step):
        chunks.append(features[i:i+chunk_size])
        starts.append(i)
    if not chunks:
        return None, None
    return np.array(chunks, dtype=np.float32), np.array(starts)

def chunk_centroid(chunks):
    """rappresentazione chunk = media dei frame nel chunk"""
    return chunks.mean(axis=1)  # (n_chunks, n_features)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset",    required=True)
    ap.add_argument("--output",     default="model.npz")
    ap.add_argument("--clusters",   type=int, default=16)
    ap.add_argument("--mel-bands",  type=int, default=64)
    ap.add_argument("--pca-dims",   type=int, default=24)
    ap.add_argument("--chunk-size", type=int, default=16,
                    help="frame per chunk (16=~185ms a 44.1kHz/hop512)")
    ap.add_argument("--max-frames", type=int, default=200000,
                    help="cap frame totali per RAM")
    args = ap.parse_args()

    fb = build_mel_filterbank(N_FFT, args.mel_bands, SR_TARGET)

    all_mags   = []   # FFT magnitude grezze per sintesi (mid)
    all_mags_L = []
    all_mags_R = []
    all_mel    = []   # mel per feature space
    sr_set     = set()

    print("── estrazione frame ──")
    for f in sorted(Path(args.dataset).glob("**/*.wav")):
        if f.name.startswith("."):
            continue
        print(f"  {f.name}")
        audio, sr = sf.read(f, always_2d=False)
        sr_set.add(sr)
        ch_L, ch_R = split_channels(audio)
        mid   = (ch_L + ch_R) * 0.5
        mags  = extract_frames(mid)
        mags_L = extract_frames(ch_L)
        mags_R = extract_frames(ch_R)
        n = min(len(mags), len(mags_L), len(mags_R))
        if n < args.chunk_size:
            continue
        mags, mags_L, mags_R = mags[:n], mags_L[:n], mags_R[:n]
        mel = mags_to_mel(mags, fb)
        all_mags.append(mags)
        all_mags_L.append(mags_L)
        all_mags_R.append(mags_R)
        all_mel.append(mel)

    if not all_mags:
        print("nessun wav trovato"); return

    sr = list(sr_set)[0]
    if len(sr_set) > 1:
        print(f"warning: SR misti {sr_set} — uso {sr}")

    all_mags   = np.concatenate(all_mags,   axis=0)
    all_mags_L = np.concatenate(all_mags_L, axis=0)
    all_mags_R = np.concatenate(all_mags_R, axis=0)
    all_mel    = np.concatenate(all_mel,    axis=0)
    print(f"frame totali: {all_mags.shape[0]}")

    # subsampling se troppi frame
    if len(all_mags) > args.max_frames:
        idx = np.random.choice(len(all_mags), args.max_frames, replace=False)
        idx.sort()
        all_mags   = all_mags[idx]
        all_mags_L = all_mags_L[idx]
        all_mags_R = all_mags_R[idx]
        all_mel    = all_mel[idx]
        print(f"subsampled a {args.max_frames} frame")

    # ── PCA su mel ────────────────────────────────────────────────────────────
    print(f"PCA {args.mel_bands}→{args.pca_dims} dim...")
    pca = IncrementalPCA(n_components=args.pca_dims, batch_size=4096)
    pca.fit(all_mel)
    features = pca.transform(all_mel).astype(np.float32)
    features_norm = normalize(features, norm="l2")

    # ── chunk ─────────────────────────────────────────────────────────────────
    print(f"chunking (size={args.chunk_size})...")
    feat_chunks, chunk_starts = group_chunks(features_norm, args.chunk_size)
    mag_chunks,  _            = group_chunks(all_mags,      args.chunk_size)
    mag_chunks_L, _           = group_chunks(all_mags_L,    args.chunk_size)
    mag_chunks_R, _           = group_chunks(all_mags_R,    args.chunk_size)

    if feat_chunks is None:
        print("troppo pochi frame per chunk"); return

    chunk_reps = normalize(chunk_centroid(feat_chunks), norm="l2")  # (n_chunks, pca_dims)
    print(f"chunk totali: {len(chunk_reps)}")

    # ── clustering ────────────────────────────────────────────────────────────
    print(f"clustering {args.clusters} cluster...")
    km = MiniBatchKMeans(n_clusters=args.clusters, batch_size=2048,
                         n_init=10, random_state=42)
    chunk_labels = km.fit_predict(chunk_reps)

    # ── matrice transizione + dwell ───────────────────────────────────────────
    trans = np.zeros((args.clusters, args.clusters), dtype=np.float32)
    for a, b in zip(chunk_labels[:-1], chunk_labels[1:]):
        trans[a, b] += 1
    row_sums = trans.sum(axis=1, keepdims=True) + 1e-8
    trans /= row_sums

    run_lengths = []
    cur, count = chunk_labels[0], 1
    for l in chunk_labels[1:]:
        if l == cur:
            count += 1
        else:
            run_lengths.append((cur, count))
            cur, count = l, 1
    run_lengths.append((cur, count))

    cluster_dwell = np.zeros(args.clusters, dtype=np.float32)
    cluster_count = np.zeros(args.clusters, dtype=np.float32)
    for c, length in run_lengths:
        cluster_dwell[c] += length
        cluster_count[c] += 1
    cluster_dwell /= (cluster_count + 1e-8)

    print(f"dwell medio per cluster (chunk): {np.round(cluster_dwell, 1)}")

    # ── salva ─────────────────────────────────────────────────────────────────
    np.savez(
        args.output,
        mag_chunks=mag_chunks,           # (n_chunks, chunk_size, N_FFT) — mid, per compatibilità
        mag_chunks_L=mag_chunks_L,
        mag_chunks_R=mag_chunks_R,
        chunk_reps=chunk_reps,           # (n_chunks, pca_dims) — per similarità
        chunk_labels=chunk_labels,
        centroids=km.cluster_centers_.astype(np.float32),
        trans_matrix=trans,
        cluster_dwell=cluster_dwell,
        sr=np.array([sr]),
        win=np.array([WIN]),
        hop=np.array([HOP]),
        chunk_size=np.array([args.chunk_size]),
        n_clusters=np.array([args.clusters]),
    )
    print(f"salvato: {args.output}")

if __name__ == "__main__":
    main()
