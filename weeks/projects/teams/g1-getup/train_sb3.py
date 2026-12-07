"""Train the get-up policy on the laptop: SB3 PPO on CPU MuJoCo, many processes.

    uv run weeks/projects/teams/g1-getup/train_sb3.py --steps 30000000            # main: ~3 h (measured ~2,700 steps/s, 12 procs)
    uv run weeks/projects/teams/g1-getup/train_sb3.py --fall-mode supine --out checkpoints/getup_sb3_supine
    uv run weeks/projects/teams/g1-getup/train_sb3.py --steps 200000 --envs 4 --out checkpoints/smoke   # smoke test

The laptop route of the project: the same task as the Colab run (getup_core.py),
roughly 3-10x fewer samples. Week 9's SB3 call is the starting point (SubprocVecEnv,
log_std_init below 0 so exploration does not drown the signal); the network is
Playground's size and the discount is Brax's 0.97 so the two routes compare fairly.
Saves `<out>.zip` (the policy), `<out>_vecnorm.pkl` (observation normaliser) and
`<out>.csv` (episode reward and standing steps, every 100k steps).
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def make_env(fall_mode, rank, seed):
    def _init():
        import torch

        torch.set_num_threads(1)
        from stable_baselines3.common.monitor import Monitor

        from getup_env import G1GetUpEnv

        env = Monitor(G1GetUpEnv(fall_mode=fall_mode, obs_noise=True), info_keywords=())
        env.reset(seed=seed + 1000 * rank)
        return env
    return _init


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=30_000_000)
    p.add_argument("--envs", type=int, default=12)
    p.add_argument("--fall-mode", choices=["any", "supine"], default="any")
    p.add_argument("--out", default="checkpoints/getup_sb3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="where PPO's network updates run: cpu or cuda")
    a = p.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    out = pathlib.Path(a.out)
    out = out if out.is_absolute() else HERE / out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    venv = SubprocVecEnv([make_env(a.fall_mode, i, a.seed) for i in range(a.envs)])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=0.97, clip_obs=10.0)
    model = PPO(
        "MlpPolicy", venv, seed=a.seed, device=a.device, verbose=0,
        n_steps=512, batch_size=512 * a.envs // 4,   # 4 minibatches per epoch
        n_epochs=5, learning_rate=3e-4,
        gamma=0.97, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=1.0,
        policy_kwargs=dict(net_arch=dict(pi=[512, 256, 128], vf=[512, 256, 128]),
                           activation_fn=torch.nn.ELU, log_std_init=-1.0),
    )

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.rows, self.t0, self.next = [], time.time(), 0
            self.ep_reward, self.ep_stand = [], []
            self.acc_r = [0.0] * a.envs
            self.acc_s = [0] * a.envs

        def _on_step(self):
            for i, (r, info, done) in enumerate(zip(self.locals["rewards"], self.locals["infos"],
                                                     self.locals["dones"])):
                self.acc_r[i] += float(venv.get_original_reward()[i])
                self.acc_s[i] += int(info.get("standing", False))
                if done:
                    self.ep_reward.append(self.acc_r[i]); self.ep_stand.append(self.acc_s[i])
                    self.acc_r[i], self.acc_s[i] = 0.0, 0
            if self.num_timesteps >= self.next and self.ep_reward:
                n = min(len(self.ep_reward), 50)
                row = dict(steps=self.num_timesteps, seconds=round(time.time() - self.t0),
                           reward=round(sum(self.ep_reward[-n:]) / n, 3),
                           standing=round(sum(self.ep_stand[-n:]) / n, 1),
                           std=round(float(self.model.policy.log_std.detach().exp().mean()), 3))
                self.rows.append(row)
                print(f"{row['steps']:>11,} steps {row['seconds']:>6} s  reward {row['reward']:8.3f}  "
                      f"standing steps/ep {row['standing']:6.1f}  action std {row['std']}", flush=True)
                self.next += 100_000
            return True

    log = Log()
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=log)
    print(f"trained {a.steps:,} steps in {time.time() - t0:.0f} s")
    model.save(out.with_suffix(".zip"))
    venv.save(str(out) + "_vecnorm.pkl")
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["steps", "seconds", "reward", "standing", "std"])
        w.writeheader()
        w.writerows(log.rows)
    venv.close()
    print("saved", out.with_suffix(".zip"))


if __name__ == "__main__":
    main()
