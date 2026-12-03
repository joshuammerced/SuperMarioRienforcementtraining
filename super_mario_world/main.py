from training import make_env
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, SubprocVecEnv

if __name__ == "__main__":
    env = VecFrameStack(SubprocVecEnv([make_env]*12),n_stack=4)
    model = PPO.load("./models/smw_ppo5.zip",env=env,custom_objects={'ent_coef':0.02})
    model.learn(total_timesteps=1_000_000)
    model.save("./models/smw_ppo6")