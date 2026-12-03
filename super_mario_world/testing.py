from main import make_env
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

model = PPO.load("./checkpoints/rl_model_750000_steps")
env = VecFrameStack(DummyVecEnv([lambda:make_env(render_mode='human')]),n_stack=4)
print(env)
obs = env.reset()
for _ in range(5000):
    action,_ = model.predict(obs,deterministic=True)
    obs,reward,done,info = env.step(action)
    print(reward)
env.close()