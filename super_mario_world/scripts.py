import gymnasium as gym

menu = [
    ["LEFT"], ["RIGHT"], ["UP"], ["DOWN"], ["B"],
    ["RIGHT", "Y"], ["RIGHT", "B"], ["RIGHT", "Y", "B"],
    ["LEFT","Y"], ["LEFT", "B"], ["LEFT", "Y", "B"],
]

def buttonconvr(combo,buttons):
    output = []
    for button in buttons:
        if button in combo:
            output.append(1)
        else: output.append(0)
    return output

class MarioActions(gym.ActionWrapper):
    def __init__(self,env,menu):
        super().__init__(env)
        buttons = env.unwrapped.buttons
        self.action_table = [buttonconvr(combo,buttons) for combo in menu]
        self.action_space = gym.spaces.Discrete(len(self.action_table))

    def action(self, a):
        return self.action_table[a]

class MarioRewards(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env)
        self.highest_x = 0
    def get_x(self):
        ram = self.env.unwrapped.get_ram()
        return int(ram[0x94])+int(ram[0x95]) * 256

    def reset(self,**kwargs):
        obs, info = self.env.reset(**kwargs)
        self.highest_x = self.get_x()
        return obs, info

    def step(self,a):
        ram = self.env.unwrapped.get_ram()
        obs, reward, terminated, truncated, info = self.env.step(a)
        x = self.get_x()
        if x > self.highest_x:
            reward =  (x-self.highest_x)
            self.highest_x = x
        if ram[0x71] == 9:
            reward = -5
            terminated = True
        return obs, reward, terminated, truncated, info