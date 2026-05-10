"""
generate.py — chunk Markov + chaos + phase vocoder
usage: python generate.py --model model.npz --duration 60 --output out.wav
       python generate.py --model model.npz --duration 60 --k 8 --temp 0.5 --chaos 0.0
"""
import argparse
import numpy as np
import soundfile as sf

def build_contiguity(centroids):
    norms = np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8
    c = centroids / norms
    return c @ c.T  # (n_clusters, n_clusters)

def pick_next_cluster(cur, trans_matrix, contiguity, cluster_dwell, dwell_count, chaos):
    expected = cluster_dwell[cur]
    effective = expected * (1.0 - chaos) + 1.0 * chaos
    p_leave = 1.0 - np.exp(-dwell_count / (effective + 1e-8))

    if np.random.rand() < p_leave:
        n = len(trans_matrix)

        learned = trans_matrix[cur].copy()
        learned[cur] = 0
        s = learned.sum()
        learned = learned / s if s > 1e-8 else learned

        cont = np.clip(contiguity[cur].copy(), 0, None)
        cont[cur] = 0
        s = cont.sum()
        cont = cont / s if s > 1e-8 else cont

        uniform = np.ones(n, dtype=np.float32)
        uniform[cur] = 0
        uniform /= uniform.sum()

        # chaos=0 → learned, chaos=0.5 → blend contiguo, chaos=1 → uniform
        if chaos < 0.5:
            t = chaos * 2
            probs = (1 - t) * learned + t * cont
        else:
            t = (chaos - 0.5) * 2
            probs = (1 - t) * cont + t * uniform

        probs[cur] = 0
        s = probs.sum()
        probs = probs / s if s > 1e-8 else uniform

        return np.random.choice(n, p=probs), 0

    return cur, dwell_count + 1

def pick_next_chunk(cur_idx, chunk_reps, cluster_mask, k, temp, chaos):
    candidates = np.where(cluster_mask)[0]
    if len(candidates) < 2:
        return int(candidates[0]) if len(candidates) else cur_idx

    mask = candidates != cur_idx
    candidates = candidates[mask]
    if len(candidates) == 0:
        return cur_idx

    sims = chunk_reps[candidates] @ chunk_reps[cur_idx]

    effective_k   = max(2, int(k + chaos * (len(candidates) - k)))
    effective_temp = temp + chaos * 4.0

    if len(candidates) > effective_k:
        top = np.argpartition(sims, -effective_k)[-effective_k:]
        candidates = candidates[top]
        sims = sims[top]

    w = np.exp(sims / (effective_temp + 1e-8))
    w /= w.sum()
    return int(np.random.choice(candidates, p=w))

def propagate_phase(phase, hop, win):
    bin_freqs = np.arange(len(phase)) * 2 * np.pi * hop / win
    return phase + bin_freqs

def render_chunk(mag_chunk, prev_mag_chunk, phase, win, hop, xfade_len=8):
    """
    sintetizza chunk con crossfade magnitude sui primi xfade_len frame
    """
    chunk_size = len(mag_chunk)
    n_out = hop * chunk_size + win
    audio = np.zeros(n_out, dtype=np.float32)
    window = np.hanning(win).astype(np.float32)

    for i in range(chunk_size):
        mag = mag_chunk[i]
        if i < xfade_len and prev_mag_chunk is not None:
            t = (xfade_len - i) / xfade_len
            mag = (1.0 - t) * mag + t * prev_mag_chunk[min(i, len(prev_mag_chunk)-1)]
        ph   = np.random.uniform(0, 2 * np.pi, len(mag))
        spec = mag * np.exp(1j * ph)
        frame = np.fft.irfft(spec, n=win).astype(np.float32)
        audio[i*hop : i*hop + win] += frame * window

    return audio, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",         required=True)
    ap.add_argument("--output",        default="out.wav")
    ap.add_argument("--duration",      type=float, default=30.0)
    ap.add_argument("--k",             type=int,   default=8)
    ap.add_argument("--temp",          type=float, default=1.0)
    ap.add_argument("--chaos",         type=float, default=0.0)
    ap.add_argument("--start-cluster", type=int,   default=-1)
    args = ap.parse_args()

    args.chaos = float(np.clip(args.chaos, 0.0, 1.0))

    m             = np.load(args.model, allow_pickle=True)
    sr            = int(m["sr"][0])
    win           = int(m["win"][0])
    hop           = int(m["hop"][0])
    chunk_size    = int(m["chunk_size"][0])
    n_clusters    = int(m["n_clusters"][0])
    mag_chunks    = m["mag_chunks"]
    mag_chunks_L  = m["mag_chunks_L"] if "mag_chunks_L" in m else mag_chunks
    mag_chunks_R  = m["mag_chunks_R"] if "mag_chunks_R" in m else mag_chunks
    chunk_reps    = m["chunk_reps"]       # (n_chunks, pca_dims)
    chunk_labels  = m["chunk_labels"]
    trans_matrix  = m["trans_matrix"]
    cluster_dwell = m["cluster_dwell"]
    centroids     = m["centroids"]

    contiguity    = build_contiguity(centroids)
    cluster_masks = [chunk_labels == c for c in range(n_clusters)]

    # chunk mask: scarta il 20% con RMS più bassa
    chunk_rms  = np.sqrt((mag_chunks**2).mean(axis=(1,2)))
    chunk_mask = chunk_rms >= np.percentile(chunk_rms, 20)

    # durata in chunk
    chunk_dur_s  = (chunk_size * hop) / sr
    n_chunks_out = max(1, int(args.duration / chunk_dur_s))

    print(f"generando {n_chunks_out} chunk ({args.duration:.1f}s) — chaos={args.chaos}")
    print(f"dwell medio cluster (chunk): {np.round(cluster_dwell, 1)}")

    cur_cluster = args.start_cluster if args.start_cluster >= 0 else np.random.randint(n_clusters)
    cur_idx     = int(np.random.choice(np.where(cluster_masks[cur_cluster])[0]))
    dwell_count = 0
    phase_L = np.random.uniform(0, 2 * np.pi, mag_chunks.shape[2])
    phase_R = np.random.uniform(0, 2 * np.pi, mag_chunks.shape[2])

    # overlap-add tra chunk: step = chunk_size/2 * hop
    chunk_hop  = (chunk_size // 2) * hop
    chunk_samp = chunk_size * hop + win
    total_samp = chunk_hop * n_chunks_out + chunk_samp
    audio_out_L = np.zeros(total_samp, dtype=np.float32)
    audio_out_R = np.zeros(total_samp, dtype=np.float32)

    prev_idx = cur_idx
    for i in range(n_chunks_out):
        prev_idx = cur_idx
        cur_cluster, dwell_count = pick_next_cluster(
            cur_cluster, trans_matrix, contiguity,
            cluster_dwell, dwell_count, args.chaos
        )
        cm = cluster_masks[cur_cluster] & chunk_mask
        if cm.sum() == 0:
            cm = cluster_masks[cur_cluster]
        cur_idx = pick_next_chunk(
            cur_idx, chunk_reps, cm,
            k=args.k, temp=args.temp, chaos=args.chaos
        )

        prev_L = mag_chunks_L[prev_idx] if i > 0 else None
        prev_R = mag_chunks_R[prev_idx] if i > 0 else None
        chunk_L, _ = render_chunk(mag_chunks_L[cur_idx], prev_L, phase_L, win, hop)
        chunk_R, _ = render_chunk(mag_chunks_R[cur_idx], prev_R, phase_R, win, hop)
        start = i * chunk_hop
        end   = start + len(chunk_L)
        if end > len(audio_out_L):
            extra = end - len(audio_out_L)
            audio_out_L = np.pad(audio_out_L, (0, extra))
            audio_out_R = np.pad(audio_out_R, (0, extra))
        audio_out_L[start:end] += chunk_L
        audio_out_R[start:end] += chunk_R

        if i % 20 == 0:
            print(f"  chunk {i}/{n_chunks_out} cluster={cur_cluster}")

    # normalizzazione con compressore offline
    def compress(audio, attack=0.08, release=0.001, cap=10.0, target=0.9):
        out = audio.copy()
        gain = 2.0
        block = 4096
        for i in range(0, len(out), block):
            blk = out[i:i+block]
            peak = np.max(np.abs(blk))
            if peak > 1e-6:
                t = target / peak
                if t < gain:
                    gain += attack * (t - gain)
                else:
                    gain += release * (t - gain)
            gain = min(gain, cap)
            blk *= gain
            np.clip(blk, -1.0, 1.0, out=blk)
            blk *= 0.99
        return out
    audio_out_L = compress(audio_out_L)
    audio_out_R = compress(audio_out_R)

    stereo = np.stack([audio_out_L, audio_out_R], axis=1)
    sf.write(args.output, stereo, sr)
    print(f"salvato: {args.output} — {sr}Hz stereo, {len(stereo)/sr:.1f}s")

if __name__ == "__main__":
    main()
