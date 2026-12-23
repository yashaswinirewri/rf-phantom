"""HackRF spectrum input. Measures the bands beside your own VTX, so co-channel interference is NOT detected."""
import subprocess, threading, time
from collections import deque
import numpy as np

def parse(line, freq):
    """Powers (dB) of one hackrf_sweep CSV line that lie 10-30 MHz from freq (MHz)."""
    p = line.strip().split(",")
    if len(p) < 7: return []
    lo, width = float(p[2])/1e6, float(p[4])/1e6
    return [float(v) for i, v in enumerate(p[6:]) if 10 <= abs(lo + (i+.5)*width - freq) <= 30]

class HackRF:
    def __init__(self, freq):
        self.freq, self.hist, self.base, self.start, self.last = freq, deque(), [], None, 0
        self.proc = subprocess.Popen(["hackrf_sweep", "-f", f"{int(freq)-40}:{int(freq)+40}", "-w", "1000000"],
                                     stdout=subprocess.PIPE, text=True)
        threading.Thread(target=lambda: [self.add(l, time.time()) for l in self.proc.stdout], daemon=True).start()
    def add(self, line, now):
        v = parse(line, self.freq)
        if not v: return
        self.start = self.start or now; self.last = now
        if now - self.start < 10:                  # first 10 s: quiet baseline, VTX on
            self.base += v; return
        self.floor, self.peak = np.median(self.base), np.percentile(self.base, 99)
        self.hist.append((now, np.median(v), max(v), np.mean(np.array(v) > self.floor + 10)))
        while now - self.hist[0][0] > 1: self.hist.popleft()
    def read(self):
        """Features on the model's scale, or None while calibrating or if the sweep stopped."""
        h = list(self.hist)
        if not h or time.time() - self.last > 2: return None
        busy = np.array([x[3] > .1 for x in h])
        return dict(noise=-95 + float(np.mean([x[1] for x in h]) - self.floor),
                    interf=-85 + max(0., float(max(x[2] for x in h) - self.peak)),
                    occupancy=.12 + float(np.mean([x[3] for x in h])),
                    bursts=1 + float(np.sum(busy[1:] & ~busy[:-1])))
