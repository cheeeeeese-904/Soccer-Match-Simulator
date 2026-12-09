import haxballgym
import numpy as np

env = haxballgym.make_default_env(n_envs=1)
obs = env.reset()
print("Observation shape:",  obs.shape)
print("Raw Values:\n", obs)
