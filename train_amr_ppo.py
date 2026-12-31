"""Train PPO on the custom MuJoCo 2-wheel AMR cargo environment."""
import os
from stable_baselines3 import PPO
from amr_rl_env import AmrCargoEnv


def main():
    os.makedirs("rl", exist_ok=True)
    # randomize=True exposes the agent to varying friction, slope, payload, and cargo friction
    env = AmrCargoEnv(goal_x=1.5, randomize=True, max_steps=250)
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4, n_steps=1024, batch_size=64)
    model.learn(total_timesteps=25000)
    model.save("rl/ppo_amr")
    print("Saved trained AMR PPO model -> rl/ppo_amr.zip")


if __name__ == "__main__":
    main()
