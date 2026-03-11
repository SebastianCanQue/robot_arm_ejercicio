"""
Punto de entrada principal del proyecto RobotArmRL.

Uso:
    python app.py train              Entrenar el agente DDPG
    python app.py evaluate           Evaluar y visualizar (ventana)
    python app.py evaluate --save    Evaluar y guardar gráficas/animación en disco
"""

import sys


def print_usage():
    print("""
╔══════════════════════════════════════════════════════════╗
║        🤖 RobotArmRL — Brazo Robótico con DDPG         ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  Uso:                                                    ║
║    python app.py train            Entrenar el agente     ║
║    python app.py evaluate         Evaluar y visualizar   ║
║    python app.py evaluate --save  Guardar gráficas       ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
    """)


def main():
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(0)

    command = sys.argv[1].lower()

    if command == "train":
        from train import train
        train()

    elif command == "evaluate":
        from evaluate import evaluate
        save = "--save" in sys.argv
        evaluate(save_plots=save)

    else:
        print(f"  ❌ Comando desconocido: '{command}'")
        print_usage()
        sys.exit(1)


if __name__ == "__main__":
    main()

