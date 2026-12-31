import io, zipfile
import gymnasium as gym
import torch as th
from stable_baselines3 import PPO

env = gym.make("CartPole-v1", render_mode="human")
model = PPO("MlpPolicy", env)

with zipfile.ZipFile("rl/ppo_cartpole.zip") as z:
    state = th.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    model.policy.load_state_dict(state)

obs, _ = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, _, terminated, truncated, _ = env.step(action)
    if terminated or truncated:
        obs, _ = env.reset()
env.close()