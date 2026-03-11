"""
Replay Buffer para almacenar y muestrear experiencias (transiciones).

Usa arrays NumPy con índice circular para eficiencia en memoria.
"""

import numpy as np
import torch


class ReplayBuffer:
    """
    Buffer de experiencia con capacidad fija.
    Almacena transiciones (s, a, r, s', done) y muestrea mini-batches.
    """

    def __init__(self, state_dim: int, action_dim: int, max_size: int = 1_000_000):
        self.max_size = max_size
        self.ptr = 0        # puntero de escritura
        self.size = 0       # cantidad actual de transiciones

        self.states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.actions = np.zeros((max_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros((max_size, 1), dtype=np.float32)
        self.next_states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)

    def store(self, state, action, reward, next_state, done):
        """Almacena una transición en el buffer."""
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, device: torch.device = None):
        """
        Muestrea un mini-batch aleatorio del buffer.
        Retorna tensores de PyTorch.
        """
        if device is None:
            device = torch.device("cpu")

        indices = np.random.randint(0, self.size, size=batch_size)

        return (
            torch.FloatTensor(self.states[indices]).to(device),
            torch.FloatTensor(self.actions[indices]).to(device),
            torch.FloatTensor(self.rewards[indices]).to(device),
            torch.FloatTensor(self.next_states[indices]).to(device),
            torch.FloatTensor(self.dones[indices]).to(device),
        )

    def __len__(self):
        return self.size

