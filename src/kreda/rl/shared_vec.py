from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from stable_baselines3.common.vec_env import DummyVecEnv


class SharedVecEnv(DummyVecEnv):
    def __init__(self, factories):
        super().__init__(factories)
        self.pool = ThreadPoolExecutor(max_workers=self.num_envs)

    def step_wait(self):
        jobs = [self.pool.submit(env.step, action) for env, action in zip(self.envs, self.actions)]
        for i, job in enumerate(jobs):
            obs, self.buf_rews[i], term, trunc, info = job.result()
            self.buf_dones[i] = term or trunc
            self.buf_infos[i] = dict(info, **{"TimeLimit.truncated": trunc and not term})
            if self.buf_dones[i]:
                self.buf_infos[i]["terminal_observation"] = obs
                obs, self.reset_infos[i] = self.envs[i].reset()
            self._save_obs(i, obs)
        return (
            self._obs_from_buf(),
            self.buf_rews.copy(),
            self.buf_dones.copy(),
            deepcopy(self.buf_infos),
        )

    def close(self):
        self.pool.shutdown()
        super().close()
