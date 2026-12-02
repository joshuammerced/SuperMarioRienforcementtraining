import gymnasium as gym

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
