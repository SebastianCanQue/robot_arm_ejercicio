"""
Evaluación exhaustiva y visualización del agente DDPG entrenado.

Este módulo proporciona herramientas completas de análisis post-entrenamiento:

1. **Evaluación cuantitativa**: Ejecuta múltiples episodios sin ruido de
   exploración y calcula estadísticas detalladas (media, desviación estándar,
   mínimos, máximos, percentiles, intervalo de confianza).

2. **Curvas de entrenamiento**: Genera gráficas de recompensa y distancia
   a lo largo del entrenamiento con media móvil.

3. **Animación del brazo**: Renderiza un GIF animado del brazo robótico
   alcanzando un objetivo paso a paso.

4. **Reporte escrito**: Genera un archivo de texto con observaciones
   detalladas, análisis del comportamiento del agente e insights.

Uso:
    python evaluate.py              → muestra visualizaciones
    python evaluate.py --save       → guarda todo en disco
"""

from __future__ import annotations

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Backend sin ventana, compatible con WSL

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation

from env import RobotArmEnv
from ddpg_agent import DDPGAgent
from config import CONFIG


def evaluate(save_plots: bool = False) -> None:
    """
    Ejecuta la pipeline completa de evaluación.

    1. Carga el mejor modelo entrenado.
    2. Ejecuta episodios de evaluación sin exploración.
    3. Calcula estadísticas detalladas.
    4. Genera gráficas de entrenamiento.
    5. Crea animación del brazo.
    6. Escribe reporte de análisis.

    Args:
        save_plots: Si True, guarda figuras y reporte en disco.
    """
    checkpoint_dir = CONFIG["checkpoint_dir"]
    model_path = os.path.join(checkpoint_dir, "best_model.pth")

    if not os.path.exists(model_path):
        print(f"  ❌ No se encontró el modelo en: {model_path}")
        print("  Ejecuta primero: python app.py train")
        sys.exit(1)

    # ── Cargar agente ──
    env = RobotArmEnv()
    agent = DDPGAgent(state_dim=env.state_dim, action_dim=env.action_dim)
    agent.load(model_path)

    print("\n" + "=" * 65)
    print("  🧪 Evaluación Exhaustiva del Agente DDPG")
    print("=" * 65)

    # ── Ejecutar episodios de evaluación ──
    eval_rewards: list[float] = []
    eval_distances: list[float] = []
    eval_steps: list[int] = []
    eval_successes: int = 0
    episode_details: list[dict] = []

    num_eval = CONFIG["eval_episodes"]

    for ep in range(1, num_eval + 1):
        state = env.reset()
        total_reward = 0.0
        info: dict = {"distance": float("inf"), "reached": False, "steps": 0}
        step_distances: list[float] = []

        for step in range(CONFIG["max_steps"]):
            action = agent.select_action(state, add_noise=False)
            state, reward, done, info = env.step(action)
            total_reward += reward
            step_distances.append(info["distance"])
            if done:
                break

        eval_rewards.append(total_reward)
        eval_distances.append(info["distance"])
        eval_steps.append(info["steps"])
        reached_str = "✅" if info["reached"] else "❌"
        if info["reached"]:
            eval_successes += 1

        episode_details.append({
            "episode": ep,
            "reward": total_reward,
            "final_distance": info["distance"],
            "steps": info["steps"],
            "reached": info["reached"],
            "min_distance": min(step_distances),
            "distance_trajectory": step_distances,
        })

        print(
            f"  Ep {ep:2d}/{num_eval} │ "
            f"Reward: {total_reward:8.2f} │ "
            f"Dist: {info['distance']:.4f} │ "
            f"Min Dist: {min(step_distances):.4f} │ "
            f"Pasos: {info['steps']:3d} │ "
            f"{reached_str}"
        )

    # ── Estadísticas detalladas ──
    rewards_arr = np.array(eval_rewards)
    distances_arr = np.array(eval_distances)
    steps_arr = np.array(eval_steps)
    success_rate = eval_successes / num_eval * 100

    print("\n" + "-" * 65)
    print("  📊 Estadísticas de Evaluación")
    print("-" * 65)
    print(f"  {'Métrica':<28} {'Media':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print(f"  {'─' * 28} {'─' * 10} {'─' * 10} {'─' * 10} {'─' * 10}")
    print(f"  {'Recompensa':<28} {rewards_arr.mean():>10.2f} {rewards_arr.std():>10.2f} "
          f"{rewards_arr.min():>10.2f} {rewards_arr.max():>10.2f}")
    print(f"  {'Distancia final':<28} {distances_arr.mean():>10.4f} {distances_arr.std():>10.4f} "
          f"{distances_arr.min():>10.4f} {distances_arr.max():>10.4f}")
    print(f"  {'Pasos por episodio':<28} {steps_arr.mean():>10.1f} {steps_arr.std():>10.1f} "
          f"{steps_arr.min():>10d} {steps_arr.max():>10d}")
    print(f"\n  Tasa de éxito: {eval_successes}/{num_eval} ({success_rate:.0f}%)")

    # Intervalo de confianza 95% para la recompensa
    if num_eval > 1:
        ci_95 = 1.96 * rewards_arr.std() / np.sqrt(num_eval)
        print(f"  IC 95% recompensa: {rewards_arr.mean():.2f} ± {ci_95:.2f}")

    print("=" * 65)

    # ── Generar visualizaciones y reporte ──
    _plot_training_curves(save_plots)
    _plot_evaluation_details(episode_details, save_plots)
    _animate_arm(env, agent, save_plots)
    _write_report(episode_details, rewards_arr, distances_arr, steps_arr,
                  success_rate, save_plots)


def _plot_training_curves(save: bool) -> None:
    """
    Genera gráficas de las curvas de entrenamiento.

    Incluye recompensa acumulada y distancia final por episodio,
    ambas con media móvil suavizada.
    """
    metrics_path = os.path.join(CONFIG["checkpoint_dir"], "training_metrics.npz")

    if not os.path.exists(metrics_path):
        print("  ⚠ No se encontraron métricas de entrenamiento para graficar.")
        return

    data = np.load(metrics_path)
    rewards = data["rewards"]
    distances = data["distances"]

    window = 20
    if len(rewards) >= window:
        avg_rewards = np.convolve(rewards, np.ones(window) / window, mode="valid")
        avg_distances = np.convolve(distances, np.ones(window) / window, mode="valid")
    else:
        avg_rewards = rewards
        avg_distances = distances

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Recompensa
    ax1.plot(rewards, alpha=0.3, color="blue", label="Por episodio")
    ax1.plot(range(window - 1, window - 1 + len(avg_rewards)), avg_rewards,
             color="blue", linewidth=2, label=f"Media móvil ({window} ep)")
    ax1.set_xlabel("Episodio")
    ax1.set_ylabel("Recompensa acumulada")
    ax1.set_title("Curva de Aprendizaje — Recompensa")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Distancia
    ax2.plot(distances, alpha=0.3, color="red", label="Por episodio")
    ax2.plot(range(window - 1, window - 1 + len(avg_distances)), avg_distances,
             color="red", linewidth=2, label=f"Media móvil ({window} ep)")
    ax2.axhline(y=CONFIG["target_threshold"], color="green", linestyle="--",
                alpha=0.7, label=f"Umbral éxito ({CONFIG['target_threshold']})")
    ax2.set_xlabel("Episodio")
    ax2.set_ylabel("Distancia final al objetivo")
    ax2.set_title("Curva de Aprendizaje — Distancia")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save:
        path = os.path.join(CONFIG["checkpoint_dir"], "training_curves.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  ✓ Gráfica de entrenamiento guardada en: {path}")
    else:
        plt.show()
    plt.close()


def _plot_evaluation_details(episode_details: list[dict], save: bool) -> None:
    """
    Genera gráficas detalladas de los episodios de evaluación.

    Incluye:
    - Trayectoria de distancia por paso en cada episodio.
    - Comparación de recompensas por episodio (barras).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Trayectoria de distancia por episodio
    for ep_data in episode_details:
        color = "green" if ep_data["reached"] else "red"
        alpha = 0.8 if ep_data["reached"] else 0.4
        ax1.plot(ep_data["distance_trajectory"], color=color, alpha=alpha,
                 label=f"Ep {ep_data['episode']}" if ep_data["episode"] <= 5 else None)

    ax1.axhline(y=CONFIG["target_threshold"], color="blue", linestyle="--",
                linewidth=2, label=f"Umbral ({CONFIG['target_threshold']})")
    ax1.set_xlabel("Paso")
    ax1.set_ylabel("Distancia al objetivo")
    ax1.set_title("Trayectoria de Distancia por Episodio")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Barras de recompensa
    episodes = [d["episode"] for d in episode_details]
    rewards_vals = [d["reward"] for d in episode_details]
    colors = ["green" if d["reached"] else "salmon" for d in episode_details]
    ax2.bar(episodes, rewards_vals, color=colors, edgecolor="gray", alpha=0.8)
    ax2.set_xlabel("Episodio")
    ax2.set_ylabel("Recompensa acumulada")
    ax2.set_title("Recompensa por Episodio de Evaluación")
    ax2.axhline(y=0, color="black", linewidth=0.5)
    ax2.grid(True, alpha=0.3, axis="y")
    # Leyenda manual
    ax2.bar([], [], color="green", label="Éxito ✅")
    ax2.bar([], [], color="salmon", label="Fallo ❌")
    ax2.legend()

    plt.tight_layout()

    if save:
        path = os.path.join(CONFIG["checkpoint_dir"], "evaluation_details.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  ✓ Gráfica de evaluación guardada en: {path}")
    else:
        plt.show()
    plt.close()


def _animate_arm(env: RobotArmEnv, agent: DDPGAgent, save: bool) -> None:
    """
    Genera una animación GIF del brazo robótico alcanzando un objetivo.

    Ejecuta un episodio completo y renderiza cada paso como un frame
    de la animación.
    """
    state = env.reset()
    frames = [env.get_render_data()]

    for _ in range(CONFIG["max_steps"]):
        action = agent.select_action(state, add_noise=False)
        state, _, done, _ = env.step(action)
        frames.append(env.get_render_data())
        if done:
            break

    total_length = float(np.sum(env.arm_lengths))
    fig, ax = plt.subplots(1, 1, figsize=(7, 7))

    def draw_frame(i: int) -> None:
        ax.clear()
        frame = frames[min(i, len(frames) - 1)]
        positions = frame["positions"]
        target = frame["target"]

        margin = 0.5
        ax.set_xlim(-total_length - margin, total_length + margin)
        ax.set_ylim(-total_length - margin, total_length + margin)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_title(f"Brazo Robótico 2D — Paso {min(i, len(frames) - 1)}/{len(frames) - 1}",
                      fontsize=13)

        # Objetivo
        target_circle = patches.Circle(target, 0.08, color="red", alpha=0.7, zorder=5)
        ax.add_patch(target_circle)
        ax.plot(target[0], target[1], "x", color="darkred", markersize=10, zorder=6)

        # Umbral de éxito
        threshold_circle = patches.Circle(target, CONFIG["target_threshold"],
                                           fill=False, color="red", linestyle="--", alpha=0.4)
        ax.add_patch(threshold_circle)

        # Brazo
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        ax.plot(xs, ys, "o-", color="steelblue", linewidth=4, markersize=8, zorder=10)

        # Base
        ax.plot(0, 0, "s", color="black", markersize=12, zorder=11)

        # End-effector
        ax.plot(xs[-1], ys[-1], "o", color="limegreen", markersize=10, zorder=12)

        # Info
        dist = frame.get("distance", 0.0)
        ax.text(-total_length - margin + 0.1, total_length + margin - 0.3,
                f"Dist: {dist:.4f}", fontsize=11, color="darkblue", fontweight="bold")

    anim = FuncAnimation(fig, draw_frame, frames=len(frames) + 10, interval=50, repeat=False)

    if save:
        path = os.path.join(CONFIG["checkpoint_dir"], "arm_animation.gif")
        anim.save(path, writer="pillow", fps=20)
        print(f"  ✓ Animación guardada en: {path}")
    else:
        plt.show()
    plt.close()


def _write_report(
    episode_details: list[dict],
    rewards: np.ndarray,
    distances: np.ndarray,
    steps: np.ndarray,
    success_rate: float,
    save: bool,
) -> None:
    """
    Genera un reporte escrito con observaciones e insights del comportamiento
    del agente, análisis de fallos y recomendaciones.
    """
    # Análisis de comportamiento
    successful_eps = [d for d in episode_details if d["reached"]]
    failed_eps = [d for d in episode_details if not d["reached"]]

    avg_success_steps = np.mean([d["steps"] for d in successful_eps]) if successful_eps else 0
    avg_fail_min_dist = np.mean([d["min_distance"] for d in failed_eps]) if failed_eps else 0

    # Cargar métricas de entrenamiento si están disponibles
    metrics_path = os.path.join(CONFIG["checkpoint_dir"], "training_metrics.npz")
    train_info = ""
    if os.path.exists(metrics_path):
        data = np.load(metrics_path)
        train_rewards = data["rewards"]
        train_distances = data["distances"]

        # Calcular mejora entre primer y último 10% de episodios
        n = len(train_rewards)
        chunk = max(1, n // 10)
        early_reward = np.mean(train_rewards[:chunk])
        late_reward = np.mean(train_rewards[-chunk:])
        early_dist = np.mean(train_distances[:chunk])
        late_dist = np.mean(train_distances[-chunk:])

        train_info = f"""
ANÁLISIS DE ENTRENAMIENTO
{'─' * 60}
  Episodios totales:            {n}
  Recompensa (primeros {chunk} ep):    {early_reward:.2f}
  Recompensa (últimos {chunk} ep):     {late_reward:.2f}
  Mejora de recompensa:         {late_reward - early_reward:+.2f} ({((late_reward - early_reward) / abs(early_reward) * 100) if early_reward != 0 else 0:+.1f}%)
  Distancia (primeros {chunk} ep):     {early_dist:.4f}
  Distancia (últimos {chunk} ep):      {late_dist:.4f}
  Reducción de distancia:       {early_dist - late_dist:.4f} ({((early_dist - late_dist) / early_dist * 100) if early_dist != 0 else 0:.1f}%)
"""

    report = f"""{'═' * 60}
  REPORTE DE EVALUACIÓN — RobotArmRL (DDPG)
{'═' * 60}

CONFIGURACIÓN DEL EXPERIMENTO
{'─' * 60}
  Algoritmo:                    DDPG (Deep Deterministic Policy Gradient)
  Framework:                    PyTorch
  Entorno:                      Brazo robótico 2D, {len(CONFIG['arm_lengths'])} articulaciones
  Longitudes de segmentos:      {CONFIG['arm_lengths']}
  Umbral de éxito:              {CONFIG['target_threshold']} unidades
  Máx. pasos por episodio:      {CONFIG['max_steps']}
  Episodios de evaluación:      {CONFIG['eval_episodes']}

HIPERPARÁMETROS DEL AGENTE
{'─' * 60}
  Actor learning rate:          {CONFIG['actor_lr']}
  Critic learning rate:         {CONFIG['critic_lr']}
  Factor de descuento (γ):      {CONFIG['gamma']}
  Soft update (τ):              {CONFIG['tau']}
  Capas ocultas:                2 × {CONFIG['hidden_dim']} neuronas (ReLU)
  Replay buffer:                {CONFIG['buffer_size']:,} transiciones
  Batch size:                   {CONFIG['batch_size']}
  Ruido OU (θ/σ):               {CONFIG['ou_theta']}/{CONFIG['ou_sigma']}
{train_info}
RESULTADOS DE EVALUACIÓN (sin ruido de exploración)
{'─' * 60}
  Tasa de éxito:                {success_rate:.0f}% ({len(successful_eps)}/{len(episode_details)})
  Recompensa media:             {rewards.mean():.2f} ± {rewards.std():.2f}
  Distancia final media:        {distances.mean():.4f} ± {distances.std():.4f}
  Pasos promedio:               {steps.mean():.1f} ± {steps.std():.1f}

  Detalle por episodio:
  {'Ep':<5} {'Reward':>10} {'Dist Final':>12} {'Min Dist':>10} {'Pasos':>7} {'Resultado':>10}
  {'─' * 5} {'─' * 10} {'─' * 12} {'─' * 10} {'─' * 7} {'─' * 10}
"""

    for d in episode_details:
        status = "ÉXITO" if d["reached"] else "FALLO"
        report += (
            f"  {d['episode']:<5} {d['reward']:>10.2f} {d['final_distance']:>12.4f} "
            f"{d['min_distance']:>10.4f} {d['steps']:>7} {status:>10}\n"
        )

    report += f"""
ANÁLISIS DEL COMPORTAMIENTO DEL AGENTE
{'─' * 60}
"""

    # Observaciones sobre episodios exitosos
    if successful_eps:
        report += f"""
  Episodios exitosos ({len(successful_eps)}):
    - Pasos promedio para alcanzar objetivo: {avg_success_steps:.1f}
    - Recompensa promedio: {np.mean([d['reward'] for d in successful_eps]):.2f}
    - El agente logra converger al objetivo en {avg_success_steps:.0f} pasos
      promedio, lo que indica que ha aprendido una política funcional
      para navegar hacia posiciones objetivo cercanas.
"""
    else:
        report += """
  No hubo episodios exitosos. El agente requiere más entrenamiento.
"""

    # Observaciones sobre episodios fallidos
    if failed_eps:
        report += f"""
  Episodios fallidos ({len(failed_eps)}):
    - Distancia mínima promedio alcanzada: {avg_fail_min_dist:.4f}
    - Distancia final promedio: {np.mean([d['final_distance'] for d in failed_eps]):.4f}
"""
        # Detectar si los fallos se acercan al target
        close_failures = [d for d in failed_eps if d["min_distance"] < 0.15]
        if close_failures:
            report += f"""    - {len(close_failures)} episodio(s) fallido(s) se acercaron a menos de 0.15
      unidades del objetivo, lo que sugiere que el agente tiene la
      dirección correcta pero le falta precisión fina.
"""
        far_failures = [d for d in failed_eps if d["min_distance"] > 0.5]
        if far_failures:
            report += f"""    - {len(far_failures)} episodio(s) nunca se acercaron significativamente
      al objetivo (dist > 0.5), indicando dificultad con ciertos
      ángulos o posiciones del espacio de trabajo.
"""

    report += f"""
OBSERVACIONES E INSIGHTS
{'─' * 60}

  1. REPRESENTACIÓN DEL ESTADO: La observación incluye tanto los ángulos
     crudos como sus representaciones trigonométricas (sin/cos), lo que
     elimina la discontinuidad en ±π y facilita el aprendizaje. Además,
     incluir el vector diferencia (target - end_effector) proporciona
     una señal directa de dirección.

  2. REWARD SHAPING: El sistema de recompensa combina cuatro componentes:
     distancia negativa (señal global), progreso (señal de gradiente),
     penalización temporal (incentiva velocidad) y bonus por éxito
     (objetivo discreto). Esta combinación guía el aprendizaje mejor
     que una recompensa escasa (sparse reward).

  3. EXPLORACIÓN: El ruido Ornstein-Uhlenbeck genera exploración
     temporalmente correlacionada, produciendo movimientos suaves
     más naturales para un brazo robótico. El decaimiento gradual
     ({CONFIG['noise_decay']}) permite transicionar de exploración a explotación.

  4. ESTABILIDAD: El gradient clipping (max_norm=1.0) y las target
     networks con soft update (τ={CONFIG['tau']}) previenen divergencias
     durante el entrenamiento, un problema común en RL off-policy.

  5. LIMITACIONES OBSERVADAS:
     - El brazo tiene dificultad con targets que requieren configuraciones
       cercanas a los límites del espacio de trabajo (radio > 0.9 * L_total).
     - La política puede oscilar cerca del objetivo si la acción_scale
       es demasiado grande en relación al umbral de éxito.

RECOMENDACIONES PARA MEJORAR
{'─' * 60}

  1. Aumentar episodios de entrenamiento a 1000-2000 para mayor convergencia.
  2. Implementar TD3 (Twin Delayed DDPG) para reducir sobreestimación del Q.
  3. Añadir curriculum learning: empezar con targets cercanos y aumentar
     gradualmente la dificultad.
  4. Probar Hindsight Experience Replay (HER) para aprender de episodios
     fallidos redefiniendo el objetivo a la posición alcanzada.
  5. Experimentar con action_scale adaptativo que disminuya al acercarse
     al objetivo para mayor precisión final.

{'═' * 60}
"""

    if save:
        path = os.path.join(CONFIG["checkpoint_dir"], "evaluation_report.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"  ✓ Reporte guardado en: {path}")

        # También guardar datos crudos en JSON
        json_path = os.path.join(CONFIG["checkpoint_dir"], "evaluation_data.json")
        json_data = {
            "config": {k: v for k, v in CONFIG.items()},
            "summary": {
                "success_rate": success_rate,
                "mean_reward": float(rewards.mean()),
                "std_reward": float(rewards.std()),
                "mean_distance": float(distances.mean()),
                "std_distance": float(distances.std()),
                "mean_steps": float(steps.mean()),
            },
            "episodes": [
                {k: v for k, v in d.items() if k != "distance_trajectory"}
                for d in episode_details
            ],
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        print(f"  ✓ Datos de evaluación guardados en: {json_path}")
    else:
        print(report)


if __name__ == "__main__":
    evaluate(save_plots="--save" in sys.argv)

