"""
Entorno simulado de un brazo robótico 2D con 2 articulaciones.

Este módulo implementa un entorno tipo Gymnasium para un brazo robótico planar
de 2 grados de libertad (2-DOF). El brazo está anclado en el origen y cada
segmento puede rotar libremente. La cinemática directa se calcula con
trigonometría estándar (numpy).

Espacio de observación (10 dimensiones):
    [θ1, θ2, sin(θ1), cos(θ1), sin(θ2), cos(θ2),
     dx_target, dy_target, x_end, y_end]

    - θ1, θ2: ángulos de las articulaciones (radianes, [-π, π])
    - sin/cos: representación trigonométrica para evitar discontinuidad en ±π
    - dx_target, dy_target: vector diferencia (target - end_effector)
    - x_end, y_end: posición actual del end-effector

Espacio de acción (2 dimensiones continuas):
    [Δθ1, Δθ2] en rango [-1, 1], escaladas por action_scale (radianes/paso)

Sistema de recompensa (reward shaping):
    - Componente de distancia: -distancia euclidiana al objetivo
    - Bonus de alcance:        +10 si distancia < target_threshold
    - Penalización temporal:   -0.01 por paso (incentiva soluciones rápidas)
    - Reward de progreso:      +Δdistancia (recompensa por acercarse)

Autor: Proyecto educativo RobotArmRL
"""

from __future__ import annotations

import numpy as np
from config import CONFIG


class RobotArmEnv:
    """
    Entorno Gym-like de brazo robótico 2D con 2 segmentos.

    Attributes:
        arm_lengths (np.ndarray): Longitud de cada segmento [L1, L2].
        n_joints (int): Número de articulaciones (2).
        max_steps (int): Pasos máximos permitidos por episodio.
        target_threshold (float): Distancia umbral para considerar "alcanzado".
        action_scale (float): Factor de escala para convertir acción [-1,1] a radianes.
        state_dim (int): Dimensión del vector de observación (10).
        action_dim (int): Dimensión del vector de acción (2).
        joint_angles (np.ndarray | None): Ángulos actuales de las articulaciones.
        target_pos (np.ndarray | None): Posición (x, y) del objetivo actual.
        steps (int): Contador de pasos en el episodio actual.
        prev_distance (float | None): Distancia al target en el paso anterior
            (para calcular reward de progreso).
        episode_trajectory (list[dict]): Historial de datos de renderizado del
            episodio actual (para análisis post-episodio).

    Example:
        >>> env = RobotArmEnv()
        >>> obs = env.reset()
        >>> action = np.array([0.5, -0.3])
        >>> next_obs, reward, done, info = env.step(action)
    """

    def __init__(self) -> None:
        self.arm_lengths: np.ndarray = np.array(CONFIG["arm_lengths"], dtype=np.float32)
        self.n_joints: int = len(self.arm_lengths)
        self.max_steps: int = CONFIG["max_steps"]
        self.target_threshold: float = CONFIG["target_threshold"]
        self.action_scale: float = CONFIG["action_scale"]

        # Dimensiones de estado y acción
        # estado: [θ1, θ2, sin(θ1), cos(θ1), sin(θ2), cos(θ2),
        #          dx_target, dy_target, x_end, y_end]
        self.state_dim: int = self.n_joints + self.n_joints * 2 + 2 + 2  # 2+4+2+2 = 10
        self.action_dim: int = self.n_joints

        # Variables internas
        self.joint_angles: np.ndarray | None = None
        self.target_pos: np.ndarray | None = None
        self.steps: int = 0
        self.prev_distance: float | None = None
        self.episode_trajectory: list[dict] = []

    # ──────────────────── Cinemática directa ────────────────────

    def _forward_kinematics(self) -> list[tuple[float, float]]:
        """
        Calcula la cinemática directa del brazo.

        Recorre cada segmento acumulando el ángulo y calculando la posición
        (x, y) del extremo de cada segmento mediante:
            x_i = x_{i-1} + L_i * cos(Σθ_j)
            y_i = y_{i-1} + L_i * sin(Σθ_j)

        Returns:
            Lista de tuplas (x, y) con n_joints + 1 posiciones:
            [(0, 0), (x_joint1, y_joint1), (x_end, y_end)].
        """
        positions: list[tuple[float, float]] = [(0.0, 0.0)]  # base fija en el origen
        cumulative_angle: float = 0.0

        for i in range(self.n_joints):
            cumulative_angle += self.joint_angles[i]
            x = positions[-1][0] + float(self.arm_lengths[i]) * np.cos(cumulative_angle)
            y = positions[-1][1] + float(self.arm_lengths[i]) * np.sin(cumulative_angle)
            positions.append((float(x), float(y)))

        return positions

    def _get_end_effector(self) -> np.ndarray:
        """
        Retorna la posición (x, y) del extremo del brazo (end-effector).

        Returns:
            np.ndarray de forma (2,) con [x, y] del end-effector.
        """
        positions = self._forward_kinematics()
        return np.array(positions[-1], dtype=np.float32)

    # ──────────────────── Interfaz Gym-like ─────────────────────

    def reset(self) -> np.ndarray:
        """
        Reinicia el entorno para un nuevo episodio.

        Genera ángulos iniciales aleatorios en [-π, π] y una posición objetivo
        aleatoria dentro del espacio alcanzable del brazo (entre 30% y 95%
        del radio máximo).

        Returns:
            Observación inicial como np.ndarray de forma (state_dim,).
        """
        # Ángulos iniciales aleatorios
        self.joint_angles = np.random.uniform(
            -np.pi, np.pi, size=self.n_joints
        ).astype(np.float32)

        # Objetivo aleatorio dentro del espacio alcanzable
        total_length = float(np.sum(self.arm_lengths))
        while True:
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.random.uniform(0.3 * total_length, 0.95 * total_length)
            self.target_pos = np.array(
                [radius * np.cos(angle), radius * np.sin(angle)],
                dtype=np.float32,
            )
            if np.linalg.norm(self.target_pos) <= total_length:
                break

        self.steps = 0
        self.prev_distance = float(np.linalg.norm(self._get_end_effector() - self.target_pos))
        self.episode_trajectory = [self.get_render_data()]

        return self._get_observation()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        """
        Ejecuta una acción en el entorno.

        Aplica el delta de ángulos, normaliza a [-π, π], calcula la nueva
        posición del end-effector y evalúa la recompensa con reward shaping.

        Args:
            action: np.array de forma (n_joints,) con valores en [-1, 1].

        Returns:
            Tupla (observation, reward, done, info):
                - observation: np.ndarray de forma (state_dim,)
                - reward: float con la recompensa del paso
                - done: bool indicando fin de episodio
                - info: dict con métricas detalladas del paso
        """
        # Aplicar acción (delta de ángulos)
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        self.joint_angles += action * self.action_scale

        # Normalizar ángulos a [-π, π] usando arctan2
        self.joint_angles = np.arctan2(
            np.sin(self.joint_angles), np.cos(self.joint_angles)
        ).astype(np.float32)

        self.steps += 1

        # ── Calcular recompensa (reward shaping) ──
        end_pos = self._get_end_effector()
        distance = float(np.linalg.norm(end_pos - self.target_pos))
        reached = distance < self.target_threshold

        # Componente 1: penalización por distancia
        reward_distance = -distance

        # Componente 2: reward de progreso (positivo si se acerca)
        reward_progress = 0.0
        if self.prev_distance is not None:
            reward_progress = (self.prev_distance - distance) * 10.0  # escalar

        # Componente 3: penalización temporal
        reward_time = -0.01

        # Componente 4: bonus por alcanzar el objetivo
        reward_bonus = 10.0 if reached else 0.0

        # Recompensa total
        reward = reward_distance + reward_progress + reward_time + reward_bonus

        self.prev_distance = distance

        done = reached or self.steps >= self.max_steps

        # Guardar trayectoria para análisis
        self.episode_trajectory.append(self.get_render_data())

        info = {
            "distance": distance,
            "reached": reached,
            "steps": self.steps,
            "reward_components": {
                "distance": reward_distance,
                "progress": reward_progress,
                "time_penalty": reward_time,
                "bonus": reward_bonus,
            },
        }

        return self._get_observation(), reward, done, info

    def _get_observation(self) -> np.ndarray:
        """
        Construye el vector de observación enriquecido.

        La observación incluye representaciones trigonométricas de los ángulos
        para evitar la discontinuidad en ±π, y el vector diferencia al target
        para facilitar el aprendizaje del agente.

        Returns:
            np.ndarray de forma (state_dim,) = (10,).
        """
        end_pos = self._get_end_effector()
        diff_to_target = self.target_pos - end_pos  # vector diferencia

        obs = np.concatenate([
            self.joint_angles,                         # θ1, θ2                (2)
            np.sin(self.joint_angles),                 # sin(θ1), sin(θ2)      (2)
            np.cos(self.joint_angles),                 # cos(θ1), cos(θ2)      (2)
            diff_to_target,                            # dx_target, dy_target   (2)
            end_pos,                                   # x_end, y_end           (2)
        ])
        return obs.astype(np.float32)

    # ──────────────────── Visualización ─────────────────────────

    def get_render_data(self) -> dict:
        """
        Retorna datos para visualizar el estado actual del brazo.

        Returns:
            dict con claves:
                - 'positions': lista de (x, y) de cada articulación
                - 'target': [x_target, y_target]
                - 'end_effector': (x_end, y_end)
                - 'joint_angles': lista de ángulos actuales
                - 'distance': distancia actual al target
        """
        positions = self._forward_kinematics()
        end = np.array(positions[-1], dtype=np.float32)
        dist = float(np.linalg.norm(end - self.target_pos)) if self.target_pos is not None else 0.0
        return {
            "positions": positions,
            "target": self.target_pos.tolist() if self.target_pos is not None else [0, 0],
            "end_effector": positions[-1],
            "joint_angles": self.joint_angles.tolist() if self.joint_angles is not None else [],
            "distance": dist,
        }
