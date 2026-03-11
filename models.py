"""
Redes neuronales Actor y Critic para el algoritmo DDPG.

Este módulo define las dos redes fundamentales del framework Actor-Critic:

- **Actor (política μ)**: Aproxima la política determinista óptima.
  Dado un estado s, produce la acción a = μ(s|θ^μ) que maximiza
  el retorno esperado. La salida usa tanh para acotar en [-1, 1].

- **Critic (función Q)**: Aproxima la función de valor acción Q(s, a|θ^Q).
  Estima el retorno esperado de tomar la acción a en el estado s
  y seguir la política μ en adelante.

Arquitectura de ambas redes:
    - 2 capas ocultas fully-connected con ReLU
    - Inicialización Xavier (capas ocultas) y uniforme (capa de salida)
    - Sin batch normalization para simplicidad

Referencias:
    Lillicrap et al. (2015). "Continuous control with deep reinforcement
    learning." arXiv:1509.02971
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """
    Red Actor: mapea estado → acción continua determinista.

    La red aprende la política μ(s) que directamente produce la acción
    óptima para cada estado. La capa final usa tanh para garantizar
    que las acciones estén en el rango [-1, 1].

    Architecture:
        Input(state_dim) → Linear(hidden) → ReLU → Linear(hidden) → ReLU
        → Linear(action_dim) → Tanh → Output

    Args:
        state_dim: Dimensión del espacio de estados.
        action_dim: Dimensión del espacio de acciones.
        hidden_dim: Número de neuronas en cada capa oculta.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

        # Inicialización Xavier para capas ocultas (mejor flujo de gradientes)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        # Inicialización pequeña para capa de salida (estabilidad inicial)
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass del Actor.

        Args:
            state: Tensor de forma (batch_size, state_dim).

        Returns:
            Tensor de forma (batch_size, action_dim) con valores en [-1, 1].
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    """
    Red Critic: estima Q(s, a) — el valor de tomar acción a en estado s.

    Recibe el estado y la acción concatenados como entrada. La salida es
    un escalar que representa el retorno esperado descontado.

    Architecture:
        Input(state_dim + action_dim) → Linear(hidden) → ReLU
        → Linear(hidden) → ReLU → Linear(1) → Output

    Args:
        state_dim: Dimensión del espacio de estados.
        action_dim: Dimensión del espacio de acciones.
        hidden_dim: Número de neuronas en cada capa oculta.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass del Critic.

        Args:
            state: Tensor de forma (batch_size, state_dim).
            action: Tensor de forma (batch_size, action_dim).

        Returns:
            Tensor de forma (batch_size, 1) con el valor Q estimado.
        """
        x = torch.cat([state, action], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
