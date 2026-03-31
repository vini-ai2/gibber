from fastapi import FastAPI

from environment import Guessingenv
from models import GuessObs, GuessState, GuessingAction

app = FastAPI()
env = Guessingenv() 
@app.post("/reset")
def reset():
    obs = env.reset()
    return GuessObs(
        steps_taken = obs["steps_taken"],
        last_guess = obs["last_guess"],
        hot_cold = obs["hot_cold"],
        reward = 0.0,
        done = False
        )
    
@app.post("/step")
def step(action: GuessingAction):
    obs, reward, done = env.step({"guess": action.guess})
    return GuessObs(
        steps_taken = obs["steps_taken"],
        last_guess = obs["last_guess"],
        hot_cold = obs["hot_cold"],
        reward = reward,
        done = done
    )
    
@app.get("/state")
def state():
    return GuessState(episode_steps=env.state["episode_steps"])
    