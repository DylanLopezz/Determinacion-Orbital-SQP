"""Generación reproducible de observaciones sintéticas de radar y telescopio.

La órbita X_REAL es conocida solo para generar datos y evaluar precisión.
Se aplica una máscara de visibilidad y ruido instrumental con semilla fija.
La ejecución directa escribe observaciones.csv junto al módulo.
"""
import csv
from pathlib import Path

import numpy as np

from modelo import (RE_KM, TU_S, VU_KMS, clasicos_a_equinocciales,
                    estado_estacion, observar, propagar)

GRADOS = np.pi / 180
SEG_ARCO = GRADOS / 3600

# Órbita "real" (el optimizador no debe usarla para resolver)
X_REAL = clasicos_a_equinocciales(7200 / RE_KM, 0.01, 55 * GRADOS,
                                  40 * GRADOS, 60 * GRADOS, 10 * GRADOS)

# nombre: (tipo, latitud, longitud, altura_km)
ESTACIONES = {
    "radar_medellin":     ("radar",    6.25, -75.57, 1.5),
    "radar_madrid":       ("radar",   40.40,  -3.70, 0.7),
    "telescopio_chile":   ("optico", -30.17, -70.80, 2.2),
    "telescopio_tenerife":("optico",  28.30, -16.51, 2.4),
}

# Desviaciones estándar supuestas, en unidades canónicas
SIGMA = {
    "radar":  (0.030 / RE_KM, 0.0003 / VU_KMS),     # 30 m y 0.3 m/s
    "optico": (10 * SEG_ARCO, 10 * SEG_ARCO),       # 10 segundos de arco
}
ELEV_MIN = {"radar": 10.0, "optico": 20.0}          # grados
PASO_S = {"radar": 30.0, "optico": 60.0}            # segundos entre medidas
HORAS = 24.0                                        # t0 = 0 en el centro del arco


def posicion_estacion(nombre, t):
    """Recupera el estado inercial de una estación registrada.

    Parámetros
    ----------
    nombre : str
        Clave del diccionario ESTACIONES.
    t : array_like
        Instantes en TU.

    Retorna
    -------
    pos, vel : numpy.ndarray
        Estados (N, 3) en DU y VU.

    Notas
    -----
    Convierte las coordenadas geográficas de grados a radianes.
    """
    _, lat, lon, alt = ESTACIONES[nombre]
    return estado_estacion(lat * GRADOS, lon * GRADOS, alt, t)


def elevacion(x, t, pos_est):
    """Calcula el ángulo de elevación del objeto visto desde una estación.

    Parámetros
    ----------
    x : array_like
        Elementos equinocciales.
    t : array_like
        Instantes en TU.
    pos_est : numpy.ndarray
        Posición de la estación (N, 3) en DU.

    Retorna
    -------
    numpy.ndarray
        Elevaciones en grados.

    Notas
    -----
    El cenit local se aproxima por la dirección radial de una Tierra esférica.
    """
    rho = propagar(x, t)[0] - pos_est
    arriba = pos_est / np.linalg.norm(pos_est, axis=1, keepdims=True)
    seno = np.sum(rho * arriba, axis=1) / np.linalg.norm(rho, axis=1)
    return np.arcsin(np.clip(seno, -1, 1)) / GRADOS


def simular(semilla=1):
    """Genera observaciones sintéticas de radar y telescopio durante 24 horas.

    Parámetros
    ----------
    semilla : int
        Semilla del generador de ruido; por defecto 1.

    Retorna
    -------
    list of tuple
        Filas (estacion, tipo, t, y1, y2, sigma1, sigma2), ordenadas por t.

    Notas
    -----
    Solo conserva observaciones por encima del umbral de elevación. El ruido
    gaussiano representa incertidumbre instrumental; no se ejecuta un estudio de
    múltiples realizaciones.
    """
    rng = np.random.default_rng(semilla)
    filas = []
    for nombre, (tipo, *_) in ESTACIONES.items():
        medio = HORAS * 3600 / 2
        t = np.arange(-medio, medio, PASO_S[tipo]) / TU_S
        pos, _ = posicion_estacion(nombre, t)
        t = t[elevacion(X_REAL, t, pos) > ELEV_MIN[tipo]]   # solo visibles
        if t.size == 0:
            continue
        pos, vel = posicion_estacion(nombre, t)
        y = observar(X_REAL, t, pos, vel, tipo)

        s1, s2 = SIGMA[tipo]
        # Una realización de ruido normal con la desviación estándar de cada observable.
        ruido = rng.standard_normal(y.shape) * [s1, s2]
        # El peso cos(delta) compensa la geometría de la ascensión recta.
        if tipo == "optico":
            ruido[:, 0] /= np.cos(y[:, 1])     # para que cos(delta)*d_alfa tenga s1
        y = y + ruido
        if tipo == "optico":
            y[:, 0] = np.arctan2(np.sin(y[:, 0]), np.cos(y[:, 0]))

        filas += [(nombre, tipo, ti, y1, y2, s1, s2)
                  for ti, (y1, y2) in zip(t, y)]
    filas.sort(key=lambda f: f[2])
    return filas


if __name__ == "__main__":
    filas = simular()
    ruta = Path(__file__).with_name("observaciones.csv")
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["estacion", "tipo", "t", "y1", "y2", "sigma1", "sigma2"])
        w.writerows(filas)

    for nombre, (tipo, *_) in ESTACIONES.items():
        t = np.array([f[2] for f in filas if f[0] == nombre])
        pasos = 0 if t.size == 0 else 1 + np.sum(np.diff(t) > 600 / TU_S)
        print(f"{nombre:22s} {t.size:4d} mediciones en {pasos} pasadas")
    print(f"Total: {len(filas)} registros ({2 * len(filas)} residuos)")
    print("Guardado en", ruta.name)