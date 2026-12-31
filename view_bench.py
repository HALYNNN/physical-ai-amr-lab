import argparse
import time
import mujoco
import mujoco.viewer
from amr_model import make_amr_model

parser = argparse.ArgumentParser()
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--slope", type=float, default=0.0)
parser.add_argument("--payload", type=float, default=5.0)
parser.add_argument("--cargo", action="store_true")
parser.add_argument("--cargo-friction", type=float, default=0.6)
args = parser.parse_args()

model = make_amr_model(
    friction=args.friction,
    slope_deg=args.slope,
    payload_kg=args.payload,
    with_cargo=args.cargo,
    cargo_friction=args.cargo_friction,
)
data = mujoco.MjData(model)
data.ctrl[:] = [5.0, 5.0]

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        start = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0, model.opt.timestep - (time.time() - start)))