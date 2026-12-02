import torch
import torchvision
import gymnasium
import stable_retro
import stable_baselines3
import scripts
from scripts import MarioActions

menu = [
    ["LEFT"], ["RIGHT"], ["UP"], ["DOWN"], ["B"],
    ["RIGHT", "Y"], ["RIGHT", "B"], ["RIGHT", "Y", "B"],
    ["LEFT","Y"], ["LEFT", "B"], ["LEFT", "Y", "B"],
]

env = stable_retro.make(game='SuperMarioWorld-Snes-v0', state='YoshiIsland1',render_mode='human')
env = MarioActions(env,menu)
env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    print(action)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()