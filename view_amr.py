import time
import mujoco
import mujoco.viewer
from test_amr import make_model

model = make_model(1.0)  # 일반 바닥(1.0) — 0.05로 바꾸면 빙판 주행!
data = mujoco.MjData(model)
data.ctrl[:] = [5.0, 5.0]  # 양쪽 바퀴 앞으로 굴리기

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0, model.opt.timestep - (time.time() - step_start)))