"""Test a trained SB3 PPO policy."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
import numpy as np
from stable_baselines3 import PPO

from environment import DictObsFlattenWrapper, HFMSimulator
from examples.example_reward import example_reward_fn

from tools.tracking_plot import plot_ip_r_z_tracking, make_hfm_gif

def main():
    root = Path(__file__).resolve().parents[1]

    config_path = root / "configs" / "env_default.yaml"
    model_path = root / "song_train" / "ppo_hfm.zip"

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 测试时只需要一个端口
    config["predictor"]["port"] = 5558

    env = HFMSimulator(config, reward_fn=example_reward_fn)
    # 这步有个包装
    env = DictObsFlattenWrapper(env)

    model = PPO.load(model_path, device="cpu")

    obs, info = env.reset(seed=0)

    rewards = []
    actions = []
    observations = []
    info_history = []

    terminated = False
    truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        # 由于包装，obs不再是原本的obs，需要记录的内容需要存到info里面
        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(reward)
        actions.append(action)
        info_history.append(info)
        

    print("Episode finished.")
    print("Total reward:", np.sum(rewards))
    print("Episode length:", len(rewards)) #max_step = 100 in Config

    save_dir = root / "song_train" / "eval_plots"

    rmse_results = plot_ip_r_z_tracking(
        info_history,
        save_dir=save_dir,
    )
    
    make_hfm_gif(
        info_history,
        save_path=save_dir / "hfm_field.gif",
        interval=200,
)
    
    env.close()


if __name__ == "__main__":
    main()