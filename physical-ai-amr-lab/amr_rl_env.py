"""Custom Gymnasium environment wrapping the 2-wheel MuJoCo AMR with cargo."""
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from amr_model import make_amr_model


def _quat_to_yaw(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class AmrCargoEnv(gym.Env):
    """Drive the 2-wheel AMR from (0, 0) to goal_x without dropping the orange cargo."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        goal_x: float = 1.5,
        friction: float = 1.0,
        slope_deg: float = 0.0,
        payload_kg: float = 5.0,
        cargo_friction: float = 0.6,
        randomize: bool = False,
        max_steps: int = 250,
    ):
        super().__init__()
        self.goal_x = goal_x
        self.goal_y = 0.0
        self.base_params = dict(
            friction=friction,
            slope_deg=slope_deg,
            payload_kg=payload_kg,
            cargo_friction=cargo_friction,
        )
        self.randomize = randomize
        self.max_steps = max_steps
        self.substeps = 10  # 10 * 0.002s = 0.02s per RL step (50 Hz)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(8,), dtype=np.float32)

        self.model = None
        self.data = None
        self.amr_id = -1
        self.cargo_id = -1
        self.step_count = 0
        self.prev_dist = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.last_params = dict(self.base_params)

    def _sample_params(self, rng):
        if not self.randomize:
            return dict(self.base_params)
        return dict(
            friction=float(rng.uniform(0.3, 1.0)),
            slope_deg=float(rng.uniform(0.0, 10.0)),
            payload_kg=float(rng.uniform(5.0, 20.0)),
            cargo_friction=float(rng.uniform(0.2, 0.8)),
        )

    def _get_obs(self):
        amr_pos = self.data.xpos[self.amr_id]
        amr_quat = self.data.xquat[self.amr_id]
        amr_vel = self.data.qvel[:2]
        cargo_pos = self.data.xpos[self.cargo_id]

        yaw = _quat_to_yaw(amr_quat)
        dx = self.goal_x - amr_pos[0]
        dy = self.goal_y - amr_pos[1]
        cargo_rel_x = cargo_pos[0] - amr_pos[0]
        cargo_rel_z = cargo_pos[2] - amr_pos[2]

        return np.array(
            [dx, dy, math.sin(yaw), math.cos(yaw), amr_vel[0], amr_vel[1], cargo_rel_x, cargo_rel_z],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        params = self._sample_params(self.np_random)
        self.last_params = params

        self.model = make_amr_model(
            friction=params["friction"],
            slope_deg=params["slope_deg"],
            payload_kg=params["payload_kg"],
            with_cargo=True,
            cargo_friction=params["cargo_friction"],
        )
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.amr_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "amr")
        self.cargo_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cargo")

        self.step_count = 0
        self.prev_action = np.zeros(2, dtype=np.float32)
        amr_pos = self.data.xpos[self.amr_id]
        self.prev_dist = math.hypot(self.goal_x - amr_pos[0], self.goal_y - amr_pos[1])
        return self._get_obs(), {"params": params}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        # Scale [-1, 1] -> wheel target velocity [-6, 6] rad/s
        self.data.ctrl[:] = action * 6.0
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        amr_pos = self.data.xpos[self.amr_id]
        cargo_pos = self.data.xpos[self.cargo_id]
        dist = math.hypot(self.goal_x - amr_pos[0], self.goal_y - amr_pos[1])

        # Reward: move toward goal + keep motion smooth (avoid jerky acceleration)
        progress = (self.prev_dist - dist) * 15.0
        jerk_penalty = float(np.sum((action - self.prev_action) ** 2)) * 0.05
        reward = progress - jerk_penalty - 0.01

        self.prev_dist = dist
        self.prev_action = action

        cargo_dropped = bool(cargo_pos[2] < 0.16 or abs(cargo_pos[0] - amr_pos[0]) > 0.25)
        reached = bool(dist < 0.15)
        terminated = False
        reason = "running"

        if cargo_dropped:
            reward -= 10.0
            terminated = True
            reason = "cargo_dropped"
        elif reached:
            reward += 20.0
            terminated = True
            reason = "reached"

        truncated = self.step_count >= self.max_steps
        if truncated and reason == "running":
            reason = "timeout"

        info = {
            "dist": dist,
            "cargo_z": float(cargo_pos[2]),
            "cargo_dropped": cargo_dropped,
            "reached": reached,
            "reason": reason,
            "params": self.last_params,
        }
        return self._get_obs(), float(reward), terminated, truncated, info
