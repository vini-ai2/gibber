import gymnasium as gym
import numpy as np
import random
from collections import deque

env = gym.make("CartPole-v1", render_mode="human")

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
        h = np.tanh(x@self.W1)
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
            action = np.argmax(model.forward(state))
            
        next_state, reward, done, _, _ = env.step(action)
        memory.append((state, action, reward, next_state, done))
        state = next_state
        total_reward +=reward
        
        if len(memory)>=batch_Size:
            batch = random.sample(memory, batch_Size)
            states = np.array([b[0] for b in batch])
            targets = model.forward(states)
            
            for i, (s, a, r, ns, d) in enumerate(batch):
                targets[i][a] = r if d else r+gamma*np.max(model.forward(ns))
            
            model.train(states, targets)
            
        if done:
            break

        epsilon = max(epsilon_min, epsilon*epsilon_decay)
        print(f"Episode {episode+1}: reward={total_reward:.0f}, epsilon={epsilon:.3f}")
        
    
env.close()
        
    