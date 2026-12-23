"""SITL ONLY. Arms and flies the simulated copter so live.py has motion to read. Never use on a real aircraft."""
import time
from pymavlink import mavutil
m = mavutil.mavlink_connection("tcp:127.0.0.1:5762")   # fixed to the local simulator
m.wait_heartbeat()
m.mav.request_data_stream_send(m.target_system, m.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 4, 1)
end = time.time() + 70
while time.time() < end and not m.motors_armed():       # retry until GPS and EKF are ready
    m.set_mode("GUIDED"); m.arducopter_arm()
    t = time.time() + 3
    while time.time() < t:
        x = m.recv_match(type=["STATUSTEXT", "HEARTBEAT"], blocking=True, timeout=1)
        if x and x.get_type() == "STATUSTEXT": print(x.text, flush=True)
def cmd(c, *p): m.mav.command_long_send(m.target_system, m.target_component, c, 0, *p)
print("armed:", bool(m.motors_armed()), flush=True)
cmd(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 10); time.sleep(12)
cmd(mavutil.mavlink.MAV_CMD_CONDITION_YAW, 180, 30, 1, 1, 0, 0, 0); time.sleep(8)
