"""
Script de entrenamiento del agente DDPG en el entorno del brazo robótico.

Ejecuta episodios de entrenamiento, registra métricas y guarda el modelo.
"""

import os
import time
import numpy as np

from env import RobotArmEnv
from ddpg_agent import DDPGAgent
from config import CONFIG


def train():
    """Ejecuta el loop completo de entrenamiento DDPG."""

    print("=" * 60)
    print("  🤖 Entrenamiento DDPG — Brazo Robótico 2D")
    print("=" * 60)

    # ── Inicializar entorno y agente ──
    env = RobotArmEnv()
    agent = DDPGAgent(state_dim=env.state_dim, action_dim=env.action_dim)

    print(f"  Dispositivo: {agent.device}")
    print(f"  Estado dim:  {env.state_dim}")
    print(f"  Acción dim:  {env.action_dim}")
    print(f"  Episodios:   {CONFIG['num_episodes']}")
    print("-" * 60)

    # ── Métricas ──
    episode_rewards = []
    episode_distances = []
    success_count = 0
    best_avg_reward = -float("inf")

    start_time = time.time()

    for episode in range(1, CONFIG["num_episodes"] + 1):
        state = env.reset()
        agent.reset_noise()
        episode_reward = 0.0
        final_distance = None

        for step in range(CONFIG["max_steps"]):
            # Seleccionar acción con exploración
            action = agent.select_action(state, add_noise=True)

            # Ejecutar acción en el entorno
            next_state, reward, done, info = env.step(action)

            # Almacenar transición
            agent.store_transition(state, action, reward, next_state, done)

            # Aprender
            agent.learn()

            episode_reward += reward
            final_distance = info["distance"]
            state = next_state

            if done:
                break

        episode_rewards.append(episode_reward)
        episode_distances.append(final_distance)

        if info.get("reached", False):
            success_count += 1

        # ── Logging ──
        if episode % CONFIG["log_interval"] == 0:
            avg_reward = np.mean(episode_rewards[-CONFIG["log_interval"]:])
            avg_distance = np.mean(episode_distances[-CONFIG["log_interval"]:])
            success_rate = success_count / episode * 100
            elapsed = time.time() - start_time

            print(
                f"  Ep {episode:4d}/{CONFIG['num_episodes']} │ "
                f"Reward: {avg_reward:8.2f} │ "
                f"Dist: {avg_distance:.4f} │ "
                f"Éxito: {success_rate:5.1f}% │ "
                f"Ruido: {agent.noise_scale:.4f} │ "
                f"Tiempo: {elapsed:.0f}s"
            )

            # Guardar mejor modelo
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                checkpoint_path = os.path.join(CONFIG["checkpoint_dir"], "best_model.pth")
                agent.save(checkpoint_path)

    # ── Guardar modelo final ──
    final_path = os.path.join(CONFIG["checkpoint_dir"], "final_model.pth")
    agent.save(final_path)

    # ── Guardar métricas para visualización ──
    metrics_path = os.path.join(CONFIG["checkpoint_dir"], "training_metrics.npz")
    np.savez(
        metrics_path,
        rewards=np.array(episode_rewards),
        distances=np.array(episode_distances),
    )
    print(f"  ✓ Métricas guardadas en: {metrics_path}")

    # ── Resumen final ──
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("  📊 Resumen de Entrenamiento")
    print("=" * 60)
    print(f"  Episodios totales:     {CONFIG['num_episodes']}")
    print(f"  Tasa de éxito final:   {success_count / CONFIG['num_episodes'] * 100:.1f}%")
    print(f"  Mejor recompensa avg:  {best_avg_reward:.2f}")
    print(f"  Distancia final avg:   {np.mean(episode_distances[-50:]):.4f}")
    print(f"  Tiempo total:          {total_time:.1f}s")
    print("=" * 60)

    return episode_rewards, episode_distances


if __name__ == "__main__":
    train()

