"""
livegenerate.py — generazione real-time frame-by-frame, zero giunture
usage: python3 livegenerate.py --model model.npz
"""
import argparse
import threading
import queue
import numpy as np
import sounddevice as sd
import tkinter as tk
import sys

W, H     = 600, 600
BUF_FRAMES = 512   # frame in coda 

K_MIN, K_MAX         = 3, 20
CHAOS_MIN, CHAOS_MAX = 0.0, 0.3
TEMP_MIN, TEMP_MAX   = 0.1, 3.0
STAY_MIN, STAY_MAX   = 0.5, 10.0
MASTER_DWELL = 2

def map_x(px):
    t = px / W
    return int(K_MIN + t*(K_MAX-K_MIN)), CHAOS_MIN + t*(CHAOS_MAX-CHAOS_MIN)

def map_y(py):
    t = 1.0 - py / H
    return TEMP_MIN + t*(TEMP_MAX-TEMP_MIN), STAY_MIN + t*(STAY_MAX-STAY_MIN)

def load_model(path):
    m = np.load(path, allow_pickle=True)
    return {
        "sr":            int(m["sr"][0]),
        "win":           int(m["win"][0]),
        "hop":           int(m["hop"][0]),
        "chunk_size":    int(m["chunk_size"][0]),
        "n_clusters":    int(m["n_clusters"][0]),
        "mag_chunks":    m["mag_chunks"],
        "chunk_mask":    np.sqrt((m["mag_chunks"]**2).mean(axis=(1,2))) >= np.percentile(np.sqrt((m["mag_chunks"]**2).mean(axis=(1,2))), 20),
        "chunk_reps":    m["chunk_reps"],
        "chunk_labels":  m["chunk_labels"],
        "trans_matrix":  m["trans_matrix"],
        "cluster_dwell": m["cluster_dwell"],
        "centroids":     m["centroids"],
    }

def build_contiguity(centroids):
    n = np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8
    c = centroids / n
    return c @ c.T

def build_masks(labels, n_clusters):
    return [labels == c for c in range(n_clusters)]

def pick_next_cluster(cur, trans, cont, dwell, dwell_count, chaos, stay_mult):
    p_leave = 1.0 - np.exp(-dwell_count / (dwell[cur]*stay_mult*MASTER_DWELL+ 1e-8))
    if np.random.rand() < p_leave:
        n = len(trans)
        learned = trans[cur].copy(); learned[cur] = 0
        s = learned.sum(); learned = learned/s if s > 1e-8 else learned
        co = np.clip(cont[cur].copy(), 0, None); co[cur] = 0
        s = co.sum(); co = co/s if s > 1e-8 else co
        uni = np.ones(n, dtype=np.float32); uni[cur] = 0; uni /= uni.sum()
        if chaos < 0.5:
            t = chaos*2; probs = (1-t)*learned + t*co
        else:
            t = (chaos-0.5)*2; probs = (1-t)*co + t*uni
        probs[cur] = 0; s = probs.sum()
        probs = probs/s if s > 1e-8 else uni
        return int(np.random.choice(n, p=probs)), 0
    return cur, dwell_count+1

def pick_next_chunk(cur_idx, reps, mask, k, temp, chaos):
    cands = np.where(mask)[0]
    if len(cands) < 2:
        return int(cands[0]) if len(cands) else cur_idx
    cands = cands[cands != cur_idx]
    if len(cands) == 0: return cur_idx
    sims = reps[cands] @ reps[cur_idx]
    eff_k = max(2, int(k + chaos*(len(cands)-k)))
    eff_t = temp + chaos*4.0
    if len(cands) > eff_k:
        top = np.argpartition(sims, -eff_k)[-eff_k:]
        cands = cands[top]; sims = sims[top]
    w = np.exp(sims/(eff_t+1e-8)); w /= w.sum()
    return int(np.random.choice(cands, p=w))

class Generator(threading.Thread):
    """genera un frame audio alla volta → queue"""
    def __init__(self, model, frame_q, params, lock):
        super().__init__(daemon=True)
        self.m       = model
        self.q       = frame_q
        self.params  = params
        self.lock    = lock
        self._stop   = False

        self.cont    = build_contiguity(model["centroids"])
        self.masks   = build_masks(model["chunk_labels"], model["n_clusters"])

        self.cur_cluster  = np.random.randint(model["n_clusters"])
        self.cur_chunk    = int(np.random.choice(
            np.where(self.masks[self.cur_cluster])[0]))
        self.dwell_count  = 0
        self.frame_idx    = 0
        self.prev_chunk   = self.cur_chunk
        self.xfade_pos    = 0
        self.xfade_len    = 8

    def stop(self): self._stop = True

    def run(self):
        m   = self.m
        win = m["win"]; hop = m["hop"]
        window = np.hanning(win).astype(np.float32)
        chunk_size = m["chunk_size"]

        while not self._stop:
            if self.q.qsize() >= BUF_FRAMES:
                threading.Event().wait(0.002)
                continue

            with self.lock:
                k         = self.params["k"]
                chaos     = self.params["chaos"]
                temp      = self.params["temp"]
                stay_mult = self.params["stay_mult"]

            # avanza frame dentro chunk corrente
            if self.frame_idx >= chunk_size:
                self.frame_idx = 0
                self.prev_chunk = self.cur_chunk
                self.cur_cluster, self.dwell_count = pick_next_cluster(
                    self.cur_cluster, m["trans_matrix"], self.cont,
                    m["cluster_dwell"], self.dwell_count, chaos, stay_mult
                )
                cluster_mask = self.masks[self.cur_cluster] & self.m["chunk_mask"]
                if cluster_mask.sum() == 0:
                    cluster_mask = self.masks[self.cur_cluster]
                self.cur_chunk = pick_next_chunk(
                    self.cur_chunk, m["chunk_reps"],
                    cluster_mask, k, temp, chaos
                )
                self.xfade_pos = self.xfade_len

            fi  = self.frame_idx
            mag = m["mag_chunks"][self.cur_chunk][fi]

            # crossfade magnitude con chunk precedente
            if self.xfade_pos > 0:
                t = self.xfade_pos / self.xfade_len
                mag_prev = m["mag_chunks"][self.prev_chunk][min(fi, chunk_size - 1)]
                mag = (1.0 - t) * mag + t * mag_prev
                self.xfade_pos -= 1

            self.frame_idx += 1

            spec = mag * np.exp(1j * np.random.uniform(0, 2*np.pi, len(mag)))
            frame = np.fft.irfft(spec, n=win).astype(np.float32)
            frame *= window

            self.q.put(frame)

class AudioPlayer:
    """overlap-add continuo dal frame queue → output"""
    def __init__(self, sr, hop, win, frame_q):
        self.hop     = hop
        self.win     = win
        self.frame_q = frame_q
        self.buf     = np.zeros(win * 16, dtype=np.float32) # ex 4
        self.write   = 0
        self.read    = 0
        self.gain    = 2.0

    def callback(self, outdata, frames, time, status):
        # scrivi frame dalla queue nel buf overlap-add
        while self.write - self.read < frames + self.win:
            try:
                frame = self.frame_q.get_nowait()
                pos   = self.write % len(self.buf)
                # overlap-add con wrap
                end = pos + self.win
                if end <= len(self.buf):
                    self.buf[pos:end] += frame
                else:
                    split = len(self.buf) - pos
                    self.buf[pos:] += frame[:split]
                    self.buf[:end-len(self.buf)] += frame[split:]
                self.write += self.hop
            except:
                break

        # leggi frames dal buf
        out = np.zeros(frames, dtype=np.float32)
        for i in range(frames):
            out[i] = self.buf[self.read % len(self.buf)]
            self.buf[self.read % len(self.buf)] = 0.0
            self.read += 1

        # compressore morbido
        peak = np.max(np.abs(out))
        if peak > 1e-6:
            target = 0.9 / peak
            if target < self.gain:
                self.gain += 0.08 * (target - self.gain)   # attack
            else:
                self.gain += 0.001 * (target - self.gain)  # release 
        self.gain = min(self.gain, 10.0) # cap
        out *= self.gain
        np.clip(out, -1.0, 1.0, out=out)
        out *= 0.99
        outdata[:, 0] = out

class LiveUI:
    def __init__(self, root, model, gen, params, lock):
        self.root       = root
        self.gen        = gen
        self.params     = params
        self.lock       = lock
        self.n_clusters = model["n_clusters"]

        root.title("livegenerate")
        root.resizable(False, False)
        root.configure(bg="#0a0a0f")

        self.canvas = tk.Canvas(root, width=W, height=H,
                                bg="#0a0a0f", cursor="crosshair",
                                highlightthickness=0)
        self.canvas.pack()

        self.info = tk.Label(root, text="", font=("Courier", 12),
                             bg="#0a0a0f", fg="#00dc8c", justify=tk.LEFT)
        self.info.pack(anchor="w", padx=8, pady=4)

        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<Button-1>",  self.on_drag)
        root.bind("<Escape>", lambda e: self.quit())

        self.cx, self.cy = W//2, H//2
        self.redraw()
        self.root.after(100, self.tick)

    def quit(self):
        self.gen.stop()
        self.root.destroy()

    def on_drag(self, event):
        self.cx = max(0, min(W-1, event.x))
        self.cy = max(0, min(H-1, event.y))
        k, chaos   = map_x(self.cx)
        temp, stay = map_y(self.cy)
        with self.lock:
            self.params["k"]         = k
            self.params["chaos"]     = chaos
            self.params["temp"]      = temp
            self.params["stay_mult"] = stay
        self.redraw()

    def redraw(self):
        c = self.canvas
        c.delete("all")
        # griglia
        for i in range(0, W, W//8):
            c.create_line(i, 0, i, H, fill="#191923")
        for i in range(0, H, H//8):
            c.create_line(0, i, W, i, fill="#191923")
        # label
        c.create_text(4,   H-6,  anchor="sw", text="k=3  chaos=0",    font=("Courier",9), fill="#404055")
        c.create_text(W-4, H-6,  anchor="se", text="k=50  chaos=1",   font=("Courier",9), fill="#404055")
        c.create_text(4,   6,    anchor="nw", text="temp=5  stay=3",   font=("Courier",9), fill="#404055")
        c.create_text(4,   H-18, anchor="sw", text="temp=0.1  stay=0.1", font=("Courier",9), fill="#404055")
        # crosshair
        cx, cy = self.cx, self.cy
        c.create_line(cx, 0, cx, H, fill="#00dc8c", width=1)
        c.create_line(0, cy, W, cy, fill="#00dc8c", width=1)
        c.create_oval(cx-10, cy-10, cx+10, cy+10, outline="#00dc8c", width=2)
        c.create_oval(cx-3,  cy-3,  cx+3,  cy+3,  fill="#00dc8c")

    def tick(self):
        with self.lock:
            p = dict(self.params)
        txt = (f"k={p['k']}  chaos={p['chaos']:.2f}  "
               f"temp={p['temp']:.2f}  stay={p['stay_mult']:.2f}  "
               f"cluster={self.gen.cur_cluster}/{self.n_clusters-1}")
        self.info.config(text=txt)
        self.root.after(100, self.tick)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    print("caricamento modello...")
    model = load_model(args.model)
    sr, hop, win = model["sr"], model["hop"], model["win"]
    print(f"SR={sr} clusters={model['n_clusters']} chunks={len(model['mag_chunks'])}")

    frame_q = queue.Queue()
    params  = {"k": 8, "chaos": 0.0, "temp": 1.0, "stay_mult": 1.0}
    lock    = threading.Lock()

    gen = Generator(model, frame_q, params, lock)
    gen.start()

    player = AudioPlayer(sr, hop, win, frame_q)
    stream = sd.OutputStream(
        samplerate=sr, channels=1, dtype="float32",
        blocksize=4096, callback=player.callback
    )
    stream.start()
    print("avviato — click e trascina nel canvas, ESC per uscire")

    root = tk.Tk()
    app  = LiveUI(root, model, gen, params, lock)
    root.protocol("WM_DELETE_WINDOW", app.quit)
    root.mainloop()

    stream.stop()

if __name__ == "__main__":
    main()
