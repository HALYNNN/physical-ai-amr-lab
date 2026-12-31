"""Watch the trained PPO AMR drive with cargo in MuJoCo 3D viewer.

Includes the PyTorch 2.16 + SB3 2.9.2 workaround (load policy.pth directly from zip).
"""
import io
import math
import time
import zipfile
import numpy as np
import torch as th
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from amr_rl_env import AmrCargoEnv


def draw_goal_marker(viewer, goal_x: float, goal_y: float, slope_deg: float):
    """Draw a bright green target pad + beacon in the passive viewer (no XML edit needed)."""
    z_floor = goal_x * math.tan(math.radians(slope_deg))
    viewer.user_scn.ngeom = 0

    # 1) Green target pad on the floor
    g0 = viewer.user_scn.geoms[0]
    mujoco.mjv_initGeom(
        g0,
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=np.array([0.18, 0.012, 0.0], dtype=np.float64),
        pos=np.array([goal_x, goal_y, z_floor + 0.012], dtype=np.float64),
        mat=np.eye(3, dtype=np.float64).flatten(),
        rgba=np.array([0.1, 0.85, 0.35, 0.75], dtype=np.float32),
    )

    # 2) Thin vertical beacon pin so the target stands out clearly
    g1 = viewer.user_scn.geoms[1]
    mujoco.mjv_initGeom(
        g1,
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=np.array([0.02, 0.25, 0.0], dtype=np.float64),
        pos=np.array([goal_x, goal_y, z_floor + 0.25], dtype=np.float64),
        mat=np.eye(3, dtype=np.float64).flatten(),
        rgba=np.array([0.1, 0.85, 0.35, 0.55], dtype=np.float32),
    )
    viewer.user_scn.ngeom = 2


def load_policy_only(zip_path: str, env):
    model = PPO("MlpPolicy", env)
    with zipfile.ZipFile(zip_path) as z:
        state = th.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
        model.policy.load_state_dict(state)
    return model


def main():
    # Test on a moderate slope & cargo friction to see smooth driving
    env = AmrCargoEnv(goal_x=1.5, friction=0.8, slope_deg=5.0, payload_kg=10.0, cargo_friction=0.5)
    model = load_policy_only("rl/ppo_amr.zip", env)
    obs, info = env.reset()

    print(f"Start params: {info['params']}")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        draw_goal_marker(viewer, env.goal_x, env.goal_y, info["params"]["slope_deg"])
        total_reward = 0.0
        while viewer.is_running():
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            viewer.sync()
            time.sleep(0.02)

            if terminated or truncated:
                print(
                    f"Episode end -> reason={info['reason']}, "
                    f"dist={info['dist']:.2f}m, reward={total_reward:.2f}"
                )
                break


if __name__ == "__main__":
    main()