# RF-PHANTOM prototype
Python 3.10+:

    pip install -r requirements.txt
    streamlit run app.py

First start trains the models. `core.py`: simulator, features, XGBoost, cause rules, channel risk. `app.py`: dashboard.

**Limits:** all data is simulated, so the scores show the pipeline works, not real-world performance. Not yet built: HackRF reader, temporal (LSTM/TCN) model, MARS integration. Channel list shows only the two configured feeds; adjacent-channel energy is set to 0.

## Live with ArduPilot
    python live.py                                          # ArduPilot SITL on tcp 5760
    python live.py --mavlink /dev/ttyUSB0 --baud 57600      # telemetry radio (COMx on Windows)
    python live.py --mavlink udp:127.0.0.1:14551 --video 0  # shared link plus capture card

To share the radio with your ground station: `mavproxy.py --master=/dev/ttyUSB0 --out=udp:127.0.0.1:14550 --out=udp:127.0.0.1:14551`.
No firmware change is needed. Live mode has no SDR input and its video score is uncalibrated, so its predictions are not validated.

## Garud 2.0 hardware (two RC832H receivers, no SDR)
    python live.py --mavlink COM5 --video 0 --video2 1
Each receiver needs its own USB capture device. The monitor compares the two feeds; it does not measure the spectrum.

## Live dashboard and optional HackRF
Run `python live.py ...` in one terminal and `streamlit run app.py` in another, then pick **Live log**.
With a HackRF (hackrf tools installed): add `--sdr 5800` (your VTX frequency). Keep the first 10 s free of interference.
