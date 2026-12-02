import gymnasium as gym
import stable_retro
from stable_baselines3 import PPO
from stable_baselines3.common.atari_wrappers import WarpFrame
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, SubprocVecEnv
from torch.utils.checkpoint import checkpoint

from scripts import MarioActions, MarioRewards, menu

def make_env(render_mode='None'):
    env = stable_retro.make(game='SuperMarioWorld-Snes-v0', state='YoshiIsland1',render_mode='human')
    env = MarioRewards(MarioActions(env,menu))
    env = WarpFrame(env)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=2000)
    return env

if __name__ == "__main__":
    env = VecFrameStack(DummyVecEnv([make_env]),n_stack=4)
    model = PPO('CnnPolicy',env,verbose=1,learning_rate=2.5e-4,n_steps=512,ent_coef=.01,tensorboard_log="./logs/")
    model.learn(total_timesteps=10_000)
    model.save("./models/smw_ppo2")
