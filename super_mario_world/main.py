import gymnasium as gym
import stable_retro
from stable_baselines3 import PPO
from stable_baselines3.common.atari_wrappers import WarpFrame
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from scripts import MarioActions, MarioRewards,Frameskip, menu

def make_env(render_mode='None'):
    env = stable_retro.make(game='SuperMarioWorld-Snes-v0', state='YoshiIsland1',render_mode=render_mode)
    env = Frameskip(MarioRewards(MarioActions(env,menu)))
    env = WarpFrame(env)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=1333)
    env = Monitor(env)
    return env

if __name__ == "__main__":
    env = VecFrameStack(SubprocVecEnv([make_env]*12),n_stack=4)
    model = PPO('CnnPolicy',env,verbose=1,learning_rate=2.5e-4,n_steps=512,batch_size=256, ent_coef=.05,tensorboard_log="./logs/")
    checkpoint = CheckpointCallback(save_freq=50_000//12, save_path="./checkpoints/")
    model.learn(total_timesteps=1_000_000,callback=checkpoint)
    model.save("./models/smw_ppo4")
