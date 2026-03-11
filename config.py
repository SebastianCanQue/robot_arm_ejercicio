"""
Configuración centralizada de hiperparámetros para el proyecto.
"""

CONFIG = {
    # ── Entorno ──────────────────────────────────────────────
    "arm_lengths": [1.0, 1.0],        # Longitudes de los 2 segmentos
    "max_steps": 200,                  # Pasos máximos por episodio
    "target_threshold": 0.05,          # Distancia para considerar "alcanzado"
    "action_scale": 0.1,              # Escala de delta ángulo (radianes)

    # ── DDPG Agent ───────────────────────────────────────────
    "actor_lr": 1e-4,                  # Learning rate del Actor
    "critic_lr": 1e-3,                 # Learning rate del Critic
    "gamma": 0.99,                     # Factor de descuento
    "tau": 0.005,                      # Soft update de target networks
    "hidden_dim": 256,                 # Neuronas por capa oculta
    "buffer_size": 1_000_000,          # Tamaño del replay buffer
    "batch_size": 128,                 # Tamaño del mini-batch

    # ── Ruido de exploración (Ornstein-Uhlenbeck) ───────────
    "ou_mu": 0.0,
    "ou_theta": 0.15,
    "ou_sigma": 0.2,
    "noise_decay": 0.9995,            # Decaimiento del ruido por paso

    # ── Entrenamiento ────────────────────────────────────────
    "num_episodes": 500,               # Episodios de entrenamiento
    "log_interval": 10,                # Imprimir cada N episodios
    "warmup_steps": 1000,              # Pasos antes de empezar a aprender
    "checkpoint_dir": "checkpoints",   # Directorio para guardar modelos

    # ── Evaluación ───────────────────────────────────────────
    "eval_episodes": 10,               # Episodios de evaluación
}

