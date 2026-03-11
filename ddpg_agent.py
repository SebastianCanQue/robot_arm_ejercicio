"""
Agente DDPG (Deep Deterministic Policy Gradient).

Implementa el algoritmo DDPG con:
- Redes Actor y Critic (+ sus copias target)
- Soft update de target networks
- Replay buffer para experiencia
- Ruido OU para exploración
"""

import os
import copy
import numpy as np
import torch
import torch.nn.functional as F

from models import Actor, Critic
from replay_buffer import ReplayBuffer
from noise import OUNoise
from config import CONFIG


class DDPGAgent:
    """
    Agente que implementa DDPG para control continuo.
    """

    def __init__(self, state_dim: int, action_dim: int, device: torch.device = None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        hidden_dim = CONFIG["hidden_dim"]

        # ── Redes principales ──
        self.actor = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic = Critic(state_dim, action_dim, hidden_dim).to(self.device)

        # ── Redes target (copias) ──
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)

        # ── Optimizadores ──
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=CONFIG["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=CONFIG["critic_lr"])

        # ── Replay buffer ──
        self.replay_buffer = ReplayBuffer(state_dim, action_dim, CONFIG["buffer_size"])

        # ── Ruido de exploración ──
        self.noise = OUNoise(
            size=action_dim,
            mu=CONFIG["ou_mu"],
            theta=CONFIG["ou_theta"],
            sigma=CONFIG["ou_sigma"],
        )
        self.noise_scale = 1.0  # escala que decae durante entrenamiento
        self.noise_decay = CONFIG["noise_decay"]

        # Hiperparámetros
        self.gamma = CONFIG["gamma"]
        self.tau = CONFIG["tau"]
        self.batch_size = CONFIG["batch_size"]
        self.warmup_steps = CONFIG["warmup_steps"]
        self.total_steps = 0

    # ──────────────────── Selección de acción ───────────────────

    def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Selecciona una acción dado un estado.

        Args:
            state: vector de observación
            add_noise: si True, añade ruido OU para exploración

        Returns:
            acción en rango [-1, 1]
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy().flatten()
        self.actor.train()

        if add_noise:
            noise = self.noise.sample() * self.noise_scale
            action = action + noise
            # Decaer el ruido
            self.noise_scale = max(0.01, self.noise_scale * self.noise_decay)

        return np.clip(action, -1.0, 1.0)

    # ──────────────────── Almacenar experiencia ─────────────────

    def store_transition(self, state, action, reward, next_state, done):
        """Guarda una transición en el replay buffer."""
        self.replay_buffer.store(state, action, reward, next_state, done)
        self.total_steps += 1

    # ──────────────────── Aprendizaje ───────────────────────────

    def learn(self) -> dict | None:
        """
        Realiza un paso de aprendizaje DDPG.

        Returns:
            dict con métricas (critic_loss, actor_loss) o None si no hay
            suficientes datos.
        """
        if len(self.replay_buffer) < self.warmup_steps:
            return None

        # Muestrear mini-batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size, self.device
        )

        # ── Actualizar Critic ──
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            target_q = rewards + (1.0 - dones) * self.gamma * target_q

        current_q = self.critic(states, actions)
        critic_loss = F.mse_loss(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        # Gradient clipping para estabilidad
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # ── Actualizar Actor ──
        predicted_actions = self.actor(states)
        actor_loss = -self.critic(states, predicted_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # ── Soft update de target networks ──
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
        }

    def _soft_update(self, source: torch.nn.Module, target: torch.nn.Module):
        """Actualización suave: target = τ * source + (1-τ) * target."""
        for src_param, tgt_param in zip(source.parameters(), target.parameters()):
            tgt_param.data.copy_(self.tau * src_param.data + (1.0 - self.tau) * tgt_param.data)

    # ──────────────────── Guardar / Cargar ──────────────────────

    def save(self, path: str):
        """Guarda los modelos del agente."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "noise_scale": self.noise_scale,
            "total_steps": self.total_steps,
        }, path)
        print(f"  ✓ Modelo guardado en: {path}")

    def load(self, path: str):
        """Carga los modelos del agente."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.noise_scale = checkpoint.get("noise_scale", 0.01)
        self.total_steps = checkpoint.get("total_steps", 0)
        print(f"  ✓ Modelo cargado desde: {path}")

    def reset_noise(self):
        """Reinicia el proceso de ruido OU."""
        self.noise.reset()


