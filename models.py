from dataclasses import dataclass
from typing import Optional
@dataclass
class GuessingAction:
    guess: int

@dataclass
class GuessObs:
    steps_taken: int
    last_guess : Optional[int]
    hot_cold: Optional[str]
    reward: float
    done: bool

@dataclass
class GuessState:
    episode_steps: int