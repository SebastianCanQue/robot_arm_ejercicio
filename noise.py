"""
Ruido Ornstein-Uhlenbeck para exploración en espacios de acción continuos.

Genera ruido temporalmente correlacionado, ideal para tareas de control físico
donde se necesitan movimientos suaves de exploración.
"""

import numpy as np


class OUNoise:
    """
    Proceso de Ornstein-Uhlenbeck.

    Parámetros:
        size: dimensión del vector de ruido (= dimensión de acción)
        mu: media a largo plazo (default: 0)
        theta: velocidad de reversión a la media
        sigma: volatilidad del ruido
    """

    def __init__(self, size: int, mu: float = 0.0, theta: float = 0.15, sigma: float = 0.2):
        self.size = size
        self.mu = mu * np.ones(size, dtype=np.float32)
        self.theta = theta
        self.sigma = sigma
        self.state = None
        self.reset()

    def reset(self):
        """Reinicia el estado interno del proceso."""
        self.state = np.copy(self.mu)

    def sample(self) -> np.ndarray:
        """Genera la siguiente muestra de ruido."""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.size).astype(np.float32)
        self.state += dx
        return self.state.copy()

