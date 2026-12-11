"""Visualización de la evolución de SQP con y sin continuación.

Cada serie representa las iteraciones de una ventana de datos. No se conectan
ventanas distintas como si fueran evaluaciones de la misma función objetivo.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import restricciones as rs
from inicial import candidatas, ventana
from residuos import cargar, residuos
from sqp import VENTANAS, sqp


def generar():
    """Genera las gráficas de convergencia de SQP con y sin continuación.

    Retorna
    -------
    None
        Guarda dos PNG en graficas/ junto al módulo.

    Notas
    -----
    Usa la mejor candidata geométrica. Cada ventana modifica la función
    objetivo, por lo que las curvas se muestran separadas.
    """
    grupos = cargar()
    _, x0, centro = candidatas(grupos)[0]
    salida = Path(__file__).parent / "graficas"
    salida.mkdir(exist_ok=True)
    for nombre, inicio, usar_cont in [("sin_continuacion", x0.copy(), False),
                                     ("con_continuacion", x0.copy(), True)]:
        x = inicio
        historial = []
        # Sin continuación se usa únicamente la ventana final, que contiene todo el arco.
        ventanas = VENTANAS if usar_cont else (VENTANAS[-1],)
        for W in ventanas:
            datos = ventana(grupos, centro, W)
            h = []
            x, mu, it, ok = sqp(x, datos, historial=h)
            # Cada ventana cambia la función objetivo: graficar etapas separadas.
            historial.append((W, h, ok))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for W, h, ok in historial:
            ax.semilogy(range(len(h)), [v["rms"] for v in h], marker="o", label=f"W={W} TU")
        ax.set(xlabel="Iteración dentro de la etapa", ylabel="RMS ponderado",
               title=f"SQP: {nombre.replace('_',' ')}")
        ax.grid(True, alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(salida / f"{nombre}.png", dpi=160)
        plt.close(fig)
    print("Gráficas guardadas en", salida)

if __name__ == "__main__":
    generar()
