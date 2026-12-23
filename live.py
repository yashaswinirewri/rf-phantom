"""Live monitor: ArduPilot telemetry over MAVLink, plus optional FPV video capture.
Without --sdr, RF inputs are held at a quiet baseline, so RF causes cannot be detected."""
import argparse, csv, math, time
from collections import deque
import numpy as np, pandas as pd
from pymavlink import mavutil
import core

class Video:
    def __init__(self, src):
        import cv2
        self.cv, self.cap = cv2, cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not self.cap.isOpened(): raise SystemExit(f"Cannot open video source {src}")
        self.prev, self.best, self.frozen, self.static = None, 1.0, 0, False
    def read(self):
        """Placeholder quality score 0..100 from sharpness and freeze; calibrate on real feeds."""
        ok, frame = self.cap.read()
        if not ok: self.static = False; return 0.0, 1.0
        g = self.cv.resize(self.cv.cvtColor(frame, self.cv.COLOR_BGR2GRAY), (320, 240))
        # Static has little similarity between neighbouring pixels; a real picture has a lot.
        raw = self.cv.cvtColor(frame, self.cv.COLOR_BGR2GRAY).astype(float)
        corr = np.corrcoef(raw[:, :-2].ravel(), raw[:, 2:].ravel())[0, 1] if raw.std() > 1 else 1.0
        clean = float(np.clip((corr - .3)/.4, 0, 1))      # thresholds need calibration on your receiver
        self.static = clean < .5
        sharp = self.cv.Laplacian(g, self.cv.CV_64F).var()
        if clean == 1: self.best = max(self.best, sharp)  # static must not raise the reference
        same = self.prev is not None and np.mean(self.cv.absdiff(g, self.prev)) < .5
        self.frozen = self.frozen + 1 if same else 0; self.prev = g
        freeze = min(self.frozen/core.HZ, 1.0)
        return float(100*min(sharp/self.best, 1)*(1-freeze)*clean), freeze

def receiver_cause(s, static, q2, rule):
    if s["quality"] >= core.CRIT:
        if q2 is not None and q2 < core.CRIT: return "Feed B degraded, feed A usable"
        return rule if rule == "Telemetry-link degradation" else "No fault indicated"
    if q2 is not None and q2 < core.CRIT: return "Both feeds degraded: check distance, attitude, receiver power"
    other = ", feed B usable" if q2 is not None else ""
    return ("Feed A static: weak or blocked signal" if static else "Feed A picture frozen or blank") + other

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mavlink", default="tcp:127.0.0.1:5760", help="SITL, udp:..., or serial port")
    p.add_argument("--baud", type=int, default=57600)
    p.add_argument("--video", help="capture index or file")
    p.add_argument("--video2", help="capture index of the second receiver")
    p.add_argument("--seconds", type=float, default=0, help="0 = run until Ctrl+C")
    p.add_argument("--log", default="flight_log.csv")
    p.add_argument("--sdr", type=float, metavar="MHZ", help="use a HackRF; your VTX frequency in MHz")
    a = p.parse_args()
    link = mavutil.mavlink_connection(a.mavlink, baud=a.baud)
    if not link.wait_heartbeat(timeout=30): raise SystemExit("No heartbeat from the autopilot")
    print("Connected to system", link.target_system)
    # Only request sent to the vehicle: ask for telemetry streams.
    link.mav.request_data_stream_send(link.target_system, link.target_component,
                                      mavutil.mavlink.MAV_DATA_STREAM_ALL, core.HZ, 1)
    video = Video(a.video) if a.video else None
    if not video: print("No video source: video quality assumed healthy, no degradation can be detected")
    radio = None
    if a.sdr:
        import sdr
        radio = sdr.HackRF(a.sdr)
    video2 = Video(a.video2) if a.video2 else None
    models = core.train(core.datasets()[0])
    s = dict(noise=-95, occupancy=.12, interf=-85, bursts=1, quality=85, freeze=0, sync=1,
             roll=0, pitch=0, yaw=0, speed=0, tlq=100, alt_ft=-1)          # -1 = no altitude yet
    window, start, tick, last_msg, seen = deque(maxlen=10*core.HZ), time.time(), time.time(), time.time(), set()
    with open(a.log, "w", newline="") as f:
        out = csv.DictWriter(f, ["time", *s, "p1", "p3", "p5", "cause", "quality2"]); out.writeheader()
        while not a.seconds or time.time() - start < a.seconds:
            while (m := link.recv_match(blocking=False)) is not None:
                if m.get_srcSystem() != link.target_system: continue
                kind, last_msg = m.get_type(), time.time(); seen.add(kind)
                if kind == "ATTITUDE":
                    s.update(roll=math.degrees(m.roll), pitch=math.degrees(m.pitch), yaw=math.degrees(m.yaw) % 360)
                elif kind == "GLOBAL_POSITION_INT": s["alt_ft"] = round(m.relative_alt/304.8, 1)
                elif kind == "VFR_HUD": s["speed"] = m.groundspeed
                elif kind == "RADIO_STATUS": s["tlq"] = 100*min(m.rssi, m.remrssi)/254
            if video: s["quality"], s["freeze"] = video.read(); s["sync"] = min(s["quality"]/80, 1)
            if radio:
                rf = radio.read()
                if rf: s.update(rf)
                elif int(time.time()-start) % 5 == 0 and len(window) % core.HZ == 0: print("SDR: calibrating or no data")
            if time.time() - last_msg > 2: s["tlq"] = 0
            window.append(dict(s))
            df = pd.DataFrame(window); now = core.predict(models, df).iloc[-1]
            why = core.cause(df)[0]
            q2 = video2.read()[0] if video2 else None
            if not radio:          # no spectrum sensor: report only what the receivers show
                why = receiver_cause(s, video.static if video else False, q2, why)
            out.writerow(dict(time=round(time.time(), 2), **s, p1=now.p1, p3=now.p3, p5=now.p5, cause=why, quality2=q2)); f.flush()
            if len(window) % core.HZ == 0 or int((time.time()-start)*core.HZ) % core.HZ == 0:
                print(("HEIGHT LIMIT " if s['alt_ft'] >= 20 else "") + f"alt {s['alt_ft']:4.1f} ft roll {s['roll']:6.1f} yaw {s['yaw']:5.1f} video {s['quality']:3.0f} " +
                      ('CRITICAL' if s['quality'] < core.CRIT else f'risk3s {now.p3:4.0%}') + (f' | B {q2:3.0f}' if q2 is not None else '') + f' | {why}', flush=True)
            tick += 1/core.HZ; time.sleep(max(0, tick - time.time()))
    print("Messages received:", ", ".join(sorted(seen & {"HEARTBEAT","ATTITUDE","VFR_HUD","RADIO_STATUS","SYS_STATUS","GPS_RAW_INT","GLOBAL_POSITION_INT"})))

if __name__ == "__main__": main()
