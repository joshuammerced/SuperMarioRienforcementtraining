import torch
import torchvision
import numpy
import gymnasium
import stable_retro

env = stable_retro.make(game='SuperMarioWorld-Snes-v0', state='YoshiIsland1',render_mode='human')
env.reset()
for _ in range(500000):
    action = env.action_space.sample()
    print(action)
    observe,reward,terminate,truncate,info = env.step(action)
    if terminate:
        env.reset()
env.close()