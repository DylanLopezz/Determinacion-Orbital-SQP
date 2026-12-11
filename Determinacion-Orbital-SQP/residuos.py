"""Mínimos cuadrados ponderados para el problema P2.

Cada observación aporta dos residuos adimensionales. R tiene dimensión 2N
y J_R tiene dimensión (2N,6). El objetivo es f=R.T@R/2; el gradiente es J_R.T@R.
Los estados de estación y las desviaciones estándar no dependen de x.
"""
import csv
from pathlib import Path

import numpy as np

from datos import X_REAL, posicion_estacion
from modelo import observar, jac_observar


def cargar(archivo="observaciones.csv"):
    """Carga el CSV y agrupa mediciones por estación.

    Parámetros
    ----------
    archivo : str
        Nombre del CSV situado junto al módulo.

    Retorna
    -------
    list of dict
        Cada grupo contiene tipo, t (N,), pos y vel (N,3), y (N,2) y sigma (2,).

    Notas
    -----
    Los estados de las estaciones se calculan una sola vez; son independientes
    de x.
    """
    with open(Path(__file__).with_name(archivo), encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    grupos = []
    for nombre in sorted({f["estacion"] for f in filas}):
        sel = [f for f in filas if f["estacion"] == nombre]
        t = np.array([float(f["t"]) for f in sel])
        pos, vel = posicion_estacion(nombre, t)   # no depende de x
        grupos.append({
            "tipo": sel[0]["tipo"], "t": t, "pos": pos, "vel": vel,
            "y": np.array([[float(f["y1"]), float(f["y2"])] for f in sel]),
            "sigma": np.array([float(sel[0]["sigma1"]), float(sel[0]["sigma2"])]),
        })
    return grupos


def envolver(ang):
    """Reduce diferencias angulares a un representante principal.

    Parámetros
    ----------
    ang : array_like
        Ángulos en radianes.

    Retorna
    -------
    numpy.ndarray or float
        Ángulos en [-pi, pi].

    Notas
    -----
    atan2(sin(ang), cos(ang)) evita saltos artificiales de 2*pi, salvo el corte
    de rama.
    """
    return np.arctan2(np.sin(ang), np.cos(ang))


def predecir(x, g):
    """Evalúa los observables predichos de un grupo de mediciones.

    Parámetros
    ----------
    x : array_like
        Vector orbital (6,).
    g : dict
        Grupo de estación devuelto por cargar.

    Retorna
    -------
    numpy.ndarray, shape (N, 2)
        Mediciones predichas.
    """
    return observar(x, g["t"], g["pos"], g["vel"], g["tipo"])


def ponderar(dif, g):
    """Normaliza diferencias de observaciones según su incertidumbre.

    Parámetros
    ----------
    dif : numpy.ndarray, shape (N, 2)
        Diferencias observadas menos predichas.
    g : dict
        Grupo con tipo, mediciones y desviaciones estándar.

    Retorna
    -------
    numpy.ndarray, shape (2*N,)
        Residuos adimensionales intercalados por observación.

    Notas
    -----
    Para óptica se envuelve la diferencia de ascensión recta y se multiplica por
    cos(delta observada).
    """
    dif = dif.copy()
    if g["tipo"] == "optico":
        dif[:, 0] = envolver(dif[:, 0]) * np.cos(g["y"][:, 1])
    return (dif / g["sigma"]).ravel()


def residuos(x, grupos):
    """Construye el vector global de residuos ponderados R(x).

    Parámetros
    ----------
    x : array_like
        Vector orbital (6,).
    grupos : list of dict
        Mediciones agrupadas por estación.

    Retorna
    -------
    numpy.ndarray, shape (2*N,)
        Residuos de todos los grupos.

    Notas
    -----
    El signo es observado menos predicho.
    """
    return np.concatenate([ponderar(g["y"] - predecir(x, g), g) for g in grupos])


def objetivo(x, grupos):
    """Evalúa la función objetivo de mínimos cuadrados ponderados.

    Parámetros
    ----------
    x : array_like
        Vector orbital (6,).
    grupos : list of dict
        Mediciones agrupadas por estación.

    Retorna
    -------
    float
        f(x) = 0.5 * R(x).T @ R(x).

    Notas
    -----
    La función objetivo es adimensional y no incluye penalizaciones por
    restricciones.
    """
    R = residuos(x, grupos)
    return 0.5 * R @ R


def jacobiano(x, grupos):
    """Calcula las derivadas analíticas del vector de residuos.

    Parámetros
    ----------
    x : array_like
        Vector orbital (6,).
    grupos : list of dict
        Mediciones agrupadas por estación.

    Retorna
    -------
    numpy.ndarray, shape (2*N, 6)
        Jacobiano J_R(x).

    Notas
    -----
    Se cambia el signo del Jacobiano de las predicciones y se aplican los mismos
    pesos que a R. Válido fuera del corte angular y los polos ópticos.
    """
    bloques = []
    for g in grupos:
        # El residuo es observado menos predicho: el Jacobiano cambia de signo.
        J = -jac_observar(x, g["t"], g["pos"], g["vel"], g["tipo"])
        if g["tipo"] == "optico":
            J[:, 0, :] *= np.cos(g["y"][:, 1])[:, None]
        # La normalización debe ser idéntica a la aplicada a los residuos.
        J /= g["sigma"][None, :, None]
        bloques.append(J.reshape(-1, 6))
    return np.concatenate(bloques, axis=0)


def jacobiano_numerico(x, grupos, paso=1e-7):
    """Construye un Jacobiano de referencia mediante diferencias centradas.

    Parámetros
    ----------
    x : numpy.ndarray
        Vector orbital (6,).
    grupos : list of dict
        Mediciones agrupadas por estación.
    paso : float
        Perturbación por coordenada.

    Retorna
    -------
    numpy.ndarray, shape (2*N, 6)
        Aproximación numérica de J_R.

    Notas
    -----
    Se utiliza exclusivamente para verificación, no para calcular pasos de los
    optimizadores.
    """
    columnas = []
    for i in range(6):
        d = np.zeros(6)
        d[i] = paso
        col = [ponderar(predecir(x - d, g) - predecir(x + d, g), g)
               for g in grupos]
        columnas.append(np.concatenate(col) / (2 * paso))
    return np.column_stack(columnas)


# ---------------------------------------------------------------- pruebas
if __name__ == "__main__":
    grupos = cargar()
    R = residuos(X_REAL, grupos)
    J = jacobiano(X_REAL, grupos)

    print(f"Residuos: {R.size}   Jacobiano: {J.shape}")
    print("En la órbita real:")
    print(f"  f = {objetivo(X_REAL, grupos):.1f}   (esperado cerca de {R.size / 2:.0f})")
    print(f"  desviación de los residuos = {R.std():.2f}   (esperado cerca de 1)")

    cerca = X_REAL + np.array([1e-3, 0, 0, 0, 0, 0])      # a + 6.4 km
    print(f"Moviendo a en 6.4 km: f = {objetivo(cerca, grupos):.2e}")

    v = np.random.default_rng(0).standard_normal(6)
    v /= np.linalg.norm(v)
    d = 3e-7
    num = (residuos(X_REAL + d*v, grupos) - residuos(X_REAL - d*v, grupos)) / (2*d)
    print(f"Error relativo del Jacobiano: {np.linalg.norm(J @ v - num) / np.linalg.norm(num):.1e}")

    s = np.linalg.svd(J, compute_uv=False)
    print("Valores singulares:", " ".join(f"{u:.1e}" for u in s))
    print(f"Rango: {np.linalg.matrix_rank(J)}   condición: {s[0] / s[-1]:.1e}")