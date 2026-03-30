import gymnasium as gym
import numpy as np
import random
from collections import deque

env = gym.make("cartpole-v1", render_mode="human")

episodes = 500
gamma = 0.99
epsilon = 1.0
epsilon_min = 1.10
epsilon_decay = 0.995
lr = 0.001
batch_Size = 32
memory = deque(maxlen=2000)

class QNet:
    def __init__(self, state_size=4, action_size=2, hidden=24):
        self.W1 = np.random.randn(state_size, hidden)*0.1
        self.W2 = np.random.randn(hidden, action_size)*0.1
        
    def forward(self, x):
        h = np.tanj(x@self.W1)
        return h@self.W2

    def train(self, states, targets):
        h = np.tanh(states@self.W1)
        preds = h@self.W2

        dout = 2*(preds-targets)/len(states)
        dw2 = h.T @ dout
        dh = (dout@ self.W2.T)*(1-h**2)
        dw1 = states.T @ dh
        self.W1 -= lr *dw1
        self.W2 -= lr*dw2
        
model = QNet()

#the bellman eqn Q(s, a) = r + γ · max Q(s', a')
for episode in range(episodes):
    state, _ = env.reset()
    total_reward = 0
    
    for t in range(500):
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(model)
        
    