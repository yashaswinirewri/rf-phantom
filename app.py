import time, pandas as pd, streamlit as st
import core

st.set_page_config(page_title="RF-PHANTOM", layout="wide")

@st.cache_resource
def load():
    train, test = core.datasets(); m = core.train(train)
    return m, core.evaluate(m, test)

models, metrics = load()
st.title("RF-PHANTOM link monitor")
if st.sidebar.radio("Source", ["Simulation", "Live log"]) == "Live log":
    path = st.sidebar.text_input("Log file written by live.py", "flight_log.csv")
    st.info("Live readings. Risk figures are for feed A only. Advisory only; predictions are not validated on real flights.")
    @st.fragment(run_every=1)
    def live():
        try:
            d = pd.read_csv(path, on_bad_lines="skip").dropna(subset=["cause"]).tail(300)
            now = d.iloc[-1]
        except (OSError, IndexError, pd.errors.EmptyDataError):
            st.write("Waiting for data. Start live.py in another terminal."); return
        age = time.time() - now.time
        if age > 3: st.error(f"Stale: no new data for {age:.0f} s"); return
        if "alt_ft" in d:
            st.metric("Height above takeoff point (ft)", "no data" if now.alt_ft == -1 else f"{now.alt_ft:.1f}")
            if now.alt_ft >= 20: st.error("Near the 25 ft limit: descend")
        if now.quality < core.CRIT: st.error("Critical: feed unreliable now")
        elif now.p3 > .5: st.warning("Degradation likely soon")
        else: st.success("No near-term degradation predicted")
        for c, h in zip(st.columns(3), core.HORIZONS): c.metric(f"Risk in {h} s", f"{now[f'p{h}']:.0%}")
        st.write(f"Probable cause: **{now.cause}**")
        for col in ("quality", "quality2", "occupancy", "roll"):
            if col not in d or d[col].isna().all(): continue
            st.caption(col); st.line_chart(d.set_index("time")[[col]], height=150)
    live(); st.stop()
st.warning("Simulated data. Advisory only: this software sends no commands to the aircraft.")
a = st.sidebar.selectbox("FPV-A scenario", core.SCENARIOS, index=1)
b = st.sidebar.selectbox("FPV-B scenario", core.SCENARIOS, index=0)
speed = st.sidebar.slider("Replay speed", 1, 8, 2)
feeds = {n: core.predict(models, core.simulate(k, s)) for n, k, s in (("FPV-A", a, 900), ("FPV-B", b, 901))}
run = st.sidebar.toggle("Play")
pos = st.sidebar.slider("Time (s)", 1, 90, 20)
screen = st.empty()

def draw(sec):
    with screen.container():
        risk = {}
        for col, (name, df) in zip(st.columns(2), feeds.items()):
            w = df.iloc[:int(sec*core.HZ)]; now = w.iloc[-1]; why, conf = core.cause(w)
            with col:
                st.subheader(name)
                if now.quality < core.CRIT: st.error("Critical: feed unreliable now")
                elif now.p3 > .5: st.warning(f"Degradation likely in about {now.ttd:.0f} s")
                else: st.success("No near-term degradation predicted")
                for c, h in zip(st.columns(3), core.HORIZONS):
                    c.metric(f"Risk in {h} s", f"{now[f'p{h}']:.0%}")
                st.write(f"Probable cause: **{why}**" + (f" (score {conf:.2f})" if conf else ""))
                st.line_chart(w.set_index("t")[["quality"]].tail(300), height=180)
                clip = lambda v: min(max(float(v), 0), 1)
                risk[name] = core.channel_risk(clip(now.occupancy), clip((now.interf+85)/35),
                    clip(now.bursts/15), 0, clip((85-now.quality)/85))
        st.subheader("Measured channel risk (0 to 100, lower is better)")
        st.dataframe(pd.DataFrame(sorted(risk.items(), key=lambda x: x[1]), columns=["Channel", "Risk"]), hide_index=True)
        st.caption(f"Replay at {sec:.0f} s. Scores on held-out simulated sessions:")
        st.json({k: round(float(v), 2) if not isinstance(v, str) else v for k, v in metrics.items()}, expanded=False)

if run:
    for i in range(pos*2, 181):
        draw(i/2); time.sleep(.5/speed)
else:
    draw(pos)
