import random
from dataclasses import dataclass
from typing import Optional
from fastapi import FASTAPI







class Guessingenv:
    def reset(self):
        self.target = random.randint(0, 10)
        self.steps = 0
        return {"steps_taken": self.steps, "last_guess": None, "hot_cold": None}
    def step(self, action):
        self.steps += 1
        guess = action["guess"]
        if guess == self.target:
            reward = 1.0
            done = True
            hint = "correct"
        elif abs(guess-self.target)<=2:
            reward = -0.1
            done = self.steps >=10
            hint = "warm"
        else:
            reward = -0.5
            done = self.steps >=5
            hint = "cold"
        
        obs = {"steps_taken": self.steps, "last_guess": guess, "hot_cold": hint}
        return obs, reward, done
        
    @property
    def state(self):
        return {"episode_steps": self.steps, "target": self.target}




