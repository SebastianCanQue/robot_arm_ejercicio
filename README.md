# 🤖 RobotArmRL — Brazo Robótico con Aprendizaje por Refuerzo

Proyecto de **aprendizaje por refuerzo (Reinforcement Learning)** que entrena un brazo robótico simulado de 2 articulaciones para alcanzar posiciones objetivo en un espacio 2D, utilizando el algoritmo **DDPG (Deep Deterministic Policy Gradient)** implementado con **PyTorch**.

---

## 📋 Descripción

El programa simula un brazo robótico de 2 segmentos (2-DOF) anclado en el origen de un plano 2D. Cada segmento tiene una longitud de 1.0 unidad y puede rotar libremente. El objetivo del agente es aprender, mediante prueba y error, a mover las articulaciones del brazo para que su extremo (end-effector) alcance una posición objetivo generada aleatoriamente.

### ¿Cómo funciona?

1. **Entorno**: El brazo opera mediante **cinemática directa** (trigonometría). En cada paso, el agente ajusta los ángulos de las articulaciones y recibe una recompensa basada en múltiples señales (distancia, progreso, tiempo, bonus).
2. **Agente DDPG**: Utiliza dos redes neuronales — un **Actor** (decide qué acción tomar) y un **Critic** (evalúa qué tan buena es la acción). Ambas redes se entrenan simultáneamente con target networks para estabilidad.
3. **Exploración**: Se usa ruido **Ornstein-Uhlenbeck** para generar movimientos de exploración temporalmente correlacionados, con decaimiento gradual durante el entrenamiento.
4. **Evaluación**: El sistema genera reportes detallados con estadísticas, gráficas de aprendizaje, animaciones y análisis de comportamiento del agente.

---

## 🏗️ Estructura del Proyecto

```
RobotArmRL/
├── app.py               # Punto de entrada principal (CLI)
├── config.py            # Hiperparámetros centralizados
├── env.py               # Entorno simulado del brazo robótico 2D
├── models.py            # Redes neuronales Actor y Critic (PyTorch)
├── ddpg_agent.py        # Agente DDPG (lógica de entrenamiento)
├── replay_buffer.py     # Buffer de experiencia para muestreo
├── noise.py             # Ruido Ornstein-Uhlenbeck para exploración
├── train.py             # Loop de entrenamiento con logging
├── evaluate.py          # Evaluación, gráficas, animación y reporte
├── requirements.txt     # Dependencias del proyecto
├── README.md            # Este archivo
└── checkpoints/         # Modelos guardados y resultados (generado)
    ├── best_model.pth          # Mejor modelo durante entrenamiento
    ├── final_model.pth         # Modelo al final del entrenamiento
    ├── training_metrics.npz    # Métricas por episodio
    ├── training_curves.png     # Gráfica de curvas de aprendizaje
    ├── evaluation_details.png  # Gráfica detallada de evaluación
    ├── arm_animation.gif       # Animación del brazo robótico
    ├── evaluation_report.txt   # Reporte escrito con análisis e insights
    └── evaluation_data.json    # Datos crudos de evaluación
```

---

## 🧠 Conceptos Clave

### Aprendizaje por Refuerzo (RL)

El aprendizaje por refuerzo es un paradigma de Machine Learning donde un **agente** aprende a tomar **acciones** en un **entorno** para maximizar una **recompensa** acumulada. A diferencia del aprendizaje supervisado, no se le dice al agente qué hacer — aprende por **prueba y error** interactuando con el entorno.

El ciclo fundamental es:
1. El agente observa el **estado** actual del entorno.
2. Selecciona una **acción** según su política.
3. El entorno retorna un nuevo estado y una **recompensa**.
4. El agente actualiza su política para maximizar recompensas futuras.

| Concepto       | En este proyecto                                                |
|----------------|----------------------------------------------------------------|
| **Agente**     | El controlador del brazo robótico (redes neuronales Actor-Critic) |
| **Entorno**    | Simulación 2D del brazo con cinemática directa                 |
| **Estado**     | Vector de 10 dimensiones (ángulos, sin/cos, diferencia al target, posición end-effector) |
| **Acción**     | `[Δθ1, Δθ2]` — cambios en los ángulos de las articulaciones   |
| **Recompensa** | Combinación de distancia, progreso, penalización temporal y bonus |
| **Política**   | Red Actor que mapea estados → acciones óptimas                 |

### Algoritmo DDPG

**DDPG (Deep Deterministic Policy Gradient)** es un algoritmo actor-critic diseñado para **espacios de acción continuos**, propuesto por Lillicrap et al. (2015). Combina ideas de DQN (Deep Q-Network) con actor-critic:

- **Actor (μ)**: Red neuronal que mapea estados → acciones. Aprende la política determinista óptima μ(s|θ^μ). La salida usa `tanh` para acotar acciones en [-1, 1].
- **Critic (Q)**: Red neuronal que estima el valor Q(s, a|θ^Q) — el retorno esperado descontado de tomar acción *a* en estado *s*. Se entrena minimizando el error temporal (TD error).
- **Target Networks**: Copias de las redes que se actualizan lentamente (soft update con τ=0.005) para estabilizar el entrenamiento y evitar divergencias.
- **Replay Buffer**: Almacena hasta 1M de transiciones pasadas y muestrea mini-batches aleatorios para romper la correlación temporal entre muestras.
- **Ruido OU**: Proceso estocástico que genera exploración temporalmente correlacionada, ideal para tareas de control físico con movimientos suaves.

### Cinemática Directa

La posición del extremo del brazo se calcula a partir de los ángulos de las articulaciones mediante cinemática directa:

```
Articulación 1:
  x₁ = L₁ · cos(θ₁)
  y₁ = L₁ · sin(θ₁)

End-effector:
  x₂ = x₁ + L₂ · cos(θ₁ + θ₂)
  y₂ = y₁ + L₂ · sin(θ₁ + θ₂)
```

Donde `L₁ = L₂ = 1.0` son las longitudes de los segmentos y `θ₁`, `θ₂` los ángulos acumulados. El espacio de trabajo alcanzable es un anillo con radio interior `|L₁ - L₂|` y radio exterior `L₁ + L₂`.

### Sistema de Recompensa (Reward Shaping)

El diseño de la función de recompensa es crítico para el aprendizaje. Este proyecto usa **reward shaping** con 4 componentes:

| Componente | Fórmula | Propósito |
|------------|---------|-----------|
| **Distancia** | `-‖end - target‖` | Señal global que penaliza estar lejos |
| **Progreso** | `(dist_prev - dist_actual) × 10` | Recompensa por acercarse al objetivo |
| **Tiempo** | `-0.01` por paso | Incentiva soluciones rápidas |
| **Bonus** | `+10` si `dist < 0.05` | Recompensa discreta por éxito |

### Representación del Estado

La observación de 10 dimensiones está diseñada para facilitar el aprendizaje:

```
[θ₁, θ₂, sin(θ₁), cos(θ₁), sin(θ₂), cos(θ₂), Δx, Δy, x_end, y_end]
```

- **Ángulos crudos + sin/cos**: La representación trigonométrica elimina la discontinuidad en ±π (donde -3.14 y 3.14 son casi iguales pero numéricamente distantes).
- **Vector diferencia (Δx, Δy)**: Proporciona directamente la dirección y magnitud hacia el objetivo, facilitando que la red aprenda la relación espacial.

---

## ⚙️ Hiperparámetros

| Parámetro         | Valor      | Descripción                                 |
|-------------------|------------|---------------------------------------------|
| `arm_lengths`     | [1.0, 1.0] | Longitud de cada segmento del brazo        |
| `max_steps`       | 200        | Pasos máximos por episodio                  |
| `target_threshold`| 0.05       | Distancia para considerar objetivo alcanzado|
| `action_scale`    | 0.1        | Escala de acción en radianes/paso           |
| `actor_lr`        | 1e-4       | Learning rate del Actor                     |
| `critic_lr`       | 1e-3       | Learning rate del Critic                    |
| `gamma`           | 0.99       | Factor de descuento                         |
| `tau`             | 0.005      | Coeficiente de soft update                  |
| `hidden_dim`      | 256        | Neuronas por capa oculta                    |
| `buffer_size`     | 1,000,000  | Capacidad del replay buffer                 |
| `batch_size`      | 128        | Tamaño del mini-batch                       |
| `num_episodes`    | 500        | Episodios de entrenamiento                  |
| `warmup_steps`    | 1,000      | Pasos de calentamiento antes de aprender    |
| `noise_decay`     | 0.9995     | Decaimiento del ruido de exploración        |

Todos los hiperparámetros se pueden modificar en `config.py`.

---

## 🚀 Instalación y Uso

### Requisitos Previos

- Python 3.10+
- pip
- (Opcional) GPU con CUDA para entrenamiento acelerado

### Instalación

```bash
# Entrar al directorio del proyecto
cd RobotArmRL

# Crear y activar entorno virtual
python3 -m venv .venv
source .venv/bin/activate    # Linux/WSL

# Instalar dependencias
pip install -r requirements.txt
```

### Entrenamiento

```bash
python app.py train
```

Salida esperada:
```
============================================================
  🤖 Entrenamiento DDPG — Brazo Robótico 2D
============================================================
  Dispositivo: cuda
  Estado dim:  10
  Acción dim:  2
  Episodios:   500
------------------------------------------------------------
  Ep   10/500 │ Reward:  -153.72 │ Dist: 0.8234 │ Éxito:   0.0% │ ...
  Ep   20/500 │ Reward:  -120.45 │ Dist: 0.6102 │ Éxito:   2.0% │ ...
  ...
  Ep  500/500 │ Reward:   -25.30 │ Dist: 0.0832 │ Éxito:  28.0% │ ...
```

### Evaluación

```bash
# Guardar gráficas, animación y reporte en disco (recomendado en WSL)
python app.py evaluate --save

# Mostrar visualizaciones interactivas (requiere display gráfico)
python app.py evaluate
```

---

## 📊 Resultados y Observaciones

### Curva de Aprendizaje

Tras 500 episodios de entrenamiento, el agente muestra una mejora progresiva clara:

- **Recompensa**: Aumenta gradualmente a medida que el agente aprende a acercarse al objetivo. Las primeras ~100 épocas muestran exploración pura (warmup), seguidas de una mejora sostenida.
- **Distancia**: Disminuye consistentemente, indicando mayor precisión del end-effector.
- **Tasa de éxito**: Crece de 0% (inicio) a ~28% (final del entrenamiento con 500 episodios).

> Las gráficas se guardan en `checkpoints/training_curves.png` y `checkpoints/evaluation_details.png`.

### Evaluación (10 episodios sin ruido)

| Métrica              | Valor   |
|----------------------|---------|
| Recompensa promedio  | -45.48  |
| Distancia promedio   | 0.1522  |
| Tasa de éxito        | 50%     |

> **Observación clave**: La tasa de éxito en evaluación (50%) es significativamente mayor que en entrenamiento (28%). Esto se debe a que durante la evaluación no se aplica ruido de exploración, permitiendo que la política aprendida actúe de forma determinista y más precisa.

### Observaciones del Comportamiento del Agente

1. **Convergencia rápida en targets cercanos**: Cuando el objetivo está cerca de la posición inicial del end-effector, el agente lo alcanza en pocos pasos (~6-30), demostrando que ha aprendido movimientos eficientes.

2. **Dificultad con targets lejanos**: Episodios con targets en los extremos del espacio de trabajo muestran mayor dificultad. El agente se acerca pero no logra la precisión final requerida (< 0.05 unidades).

3. **Patrón de oscilación**: En algunos episodios fallidos, el agente se acerca al target pero oscila alrededor de él sin converger, sugiriendo que el `action_scale` (0.1 rad) es grande en relación al `target_threshold` (0.05 unidades).

4. **Progreso no monótono**: La curva de aprendizaje muestra fluctuaciones, típicas del RL, donde el agente puede "olvidar" temporalmente buenos comportamientos (catastrophic forgetting).

### Animación

La animación del brazo alcanzando un objetivo se guarda en `checkpoints/arm_animation.gif`.

### Reporte Detallado

Se genera automáticamente un reporte completo en `checkpoints/evaluation_report.txt` con:
- Configuración del experimento
- Estadísticas detalladas (media, std, min, max, IC 95%)
- Análisis por episodio
- Observaciones sobre éxitos y fallos
- Recomendaciones para mejorar

---

## 🔧 Posibles Mejoras

1. **Más episodios**: Aumentar `num_episodes` en `config.py` (ej. 1000-2000) para mayor convergencia.
2. **Algoritmos avanzados**: Implementar TD3 (Twin Delayed DDPG) o SAC (Soft Actor-Critic) para mejor estabilidad.
3. **Curriculum learning**: Empezar con targets cercanos e incrementar gradualmente la dificultad.
4. **HER (Hindsight Experience Replay)**: Aprender de episodios fallidos redefiniendo el objetivo como la posición alcanzada.
5. **Action scale adaptativo**: Reducir la escala de acción cuando el end-effector está cerca del target para mayor precisión final.
6. **Más articulaciones**: Extender el brazo a 3+ segmentos para mayor complejidad.
7. **Obstáculos**: Añadir obstáculos al entorno para planificación de trayectorias.

---

## 📦 Dependencias

| Librería     | Versión  | Uso                                          |
|-------------|----------|----------------------------------------------|
| `numpy`     | ≥ 1.24   | Cálculos numéricos y cinemática directa      |
| `torch`     | ≥ 2.0    | Redes neuronales y optimización (PyTorch)    |
| `matplotlib`| ≥ 3.7    | Gráficas de entrenamiento y animación        |

---

## 📚 Referencias

- Lillicrap, T. P., et al. (2015). *Continuous control with deep reinforcement learning*. arXiv:1509.02971.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Uhlenbeck, G. E., & Ornstein, L. S. (1930). *On the theory of the Brownian motion*. Physical Review.

---

## 📄 Licencia

Proyecto educativo de aprendizaje por refuerzo aplicado al control robótico.

