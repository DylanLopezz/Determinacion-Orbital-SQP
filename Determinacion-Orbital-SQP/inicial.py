"""Inicialización geométrica a partir de pasadas ópticas.

Se aproximan órbitas circulares mediante dos líneas de visión; las candidatas
se filtran por factibilidad y se ordenan con el RMS local de radar y óptica.
La órbita sintética real no interviene en la selección del punto inicial.
"""
import numpy as np

from modelo import RE_KM, TU_S
from residuos import cargar, residuos
import restricciones as rs
from restricciones import A_MAX, A_MIN


def pasadas(g):
    """Divide las mediciones de una estación en pasadas consecutivas.

    Parámetros
    ----------
    g : dict
        Grupo con instantes ordenados en TU.

    Retorna
    -------
    list of numpy.ndarray
        Índices de las mediciones de cada pasada.

    Notas
    -----
    Un hueco superior a 600 segundos inicia una nueva pasada.
    """
    cortes = np.flatnonzero(np.diff(g["t"]) > 600 / TU_S) + 1
    return np.split(np.arange(g["t"].size), cortes)


def orbitas_circulares(g, ia, ib):
    """Construye órbitas circulares compatibles con dos direcciones ópticas.

    Parámetros
    ----------
    g : dict
        Grupo de observaciones ópticas.
    ia, ib : int
        Índices de las dos mediciones.

    Retorna
    -------
    list of numpy.ndarray
        Candidatas equinocciales (6,), con h=k=0.

    Notas
    -----
    Busca cambios de signo en el intervalo del semieje y aplica bisección. No
    garantiza detectar raíces tangenciales o todas las raíces.
    """
    t = g["t"][[ia, ib]]
    R = g["pos"][[ia, ib]]
    al, de = g["y"][[ia, ib]].T
    L = np.column_stack([np.cos(de)*np.cos(al), np.cos(de)*np.sin(al), np.sin(de)])
    b = np.sum(R * L, axis=1)

    def posiciones(a):
        # punto de cada línea de visión situado a distancia a del centro
        """Intersecta las líneas de visión con una esfera de radio a.

        Parámetros
        ----------
        a : float
            Radio orbital en DU.

        Retorna
        -------
        numpy.ndarray, shape (2, 3)
            Posiciones candidatas.

        Notas
        -----
        Se toma la solución de alcance positivo correspondiente a la intersección
        exterior.
        """
        rango = -b + np.sqrt(b*b - np.sum(R*R, axis=1) + a*a)
        return R + rango[:, None] * L

    def F(a):
        # ángulo geométrico recorrido menos el que predice Kepler
        """Compara el ángulo geométrico con el avance de una órbita circular.

        Parámetros
        ----------
        a : float
            Semieje mayor en DU.

        Retorna
        -------
        float
            Diferencia angular en radianes.

        Notas
        -----
        Una raíz proporciona una candidata para la construcción geométrica.
        """
        r1, r2 = posiciones(a)
        return (np.arccos(np.clip(r1 @ r2 / a**2, -1, 1))
                - a**-1.5 * (t[1] - t[0]))

    # Localizar intervalos con cambio de signo antes de aplicar bisección.
    malla = np.linspace(A_MIN, A_MAX, 200)
    valores = [F(a) for a in malla]
    orbitas = []
    for j in range(len(malla) - 1):
        if valores[j] * valores[j+1] >= 0:
            continue
        lo, hi = malla[j], malla[j+1]
        for _ in range(50):                      # bisección
            med = (lo + hi) / 2
            if F(lo) * F(med) <= 0:
                hi = med
            else:
                lo = med
        a = lo
        r1, r2 = posiciones(a)
        # La normal al plano permite recuperar inclinación, nodo y fase orbital.
        w = np.cross(r1, r2)
        w /= np.linalg.norm(w)                   # normal al plano orbital
        inc = np.arccos(np.clip(w[2], -1, 1))
        Om = np.arctan2(w[0], -w[1])
        nodo = np.array([np.cos(Om), np.sin(Om), 0])
        u = np.arctan2(r1 @ np.cross(w, nodo), r1 @ nodo)
        lam0 = (u + Om - a**-1.5 * t[0]) % (2 * np.pi)
        tn = np.tan(inc / 2)
        orbitas.append(np.array([a, 0, 0, tn*np.sin(Om), tn*np.cos(Om), lam0]))
    return orbitas


def ventana(grupos, centro, W):
    """Selecciona observaciones de una ventana temporal centrada.

    Parámetros
    ----------
    grupos : list of dict
        Grupos de mediciones.
    centro, W : float
        Centro y semiancho en TU.

    Retorna
    -------
    list of dict
        Grupos no vacíos con |t-centro| <= W.

    Notas
    -----
    Los pesos e identificadores del instrumento se conservan.
    """
    sub = []
    for g in grupos:
        m = np.abs(g["t"] - centro) <= W
        if m.any():
            sub.append({k: (v[m] if k in ("t", "pos", "vel", "y") else v)
                        for k, v in g.items()})
    return sub


def candidatas(grupos):
    """Genera, filtra y ordena las órbitas iniciales.

    Parámetros
    ----------
    grupos : list of dict
        Mediciones agrupadas por estación.

    Retorna
    -------
    list of tuple
        (RMS local, x0, centro) en orden creciente de RMS.

    Notas
    -----
    Solo admite candidatas factibles. La puntuación usa radar y óptica de una
    ventana de 15 TU; no utiliza la órbita real.
    """
    lista = []
    for g in grupos:
        if g["tipo"] != "optico":
            continue
        for tramo in pasadas(g):
            if tramo.size < 3:
                continue
            centro = g["t"][tramo].mean()
            for x in orbitas_circulares(g, tramo[0], tramo[-1]):
                # Solo se admiten candidatas factibles para P2.
                if np.any(rs.restricciones(x) > 1e-10):
                    continue
                # Construcción geométrica óptica; radar y óptica puntúan la candidata.
                R = residuos(x, ventana(grupos, centro, 15))
                lista.append((np.sqrt(np.mean(R**2)), x, centro))
    return sorted(lista, key=lambda c: c[0])


# ---------------------------------------------------------------- pruebas
if __name__ == "__main__":
    from datos import X_REAL

    lista = candidatas(cargar())
    print("  rms local   error en a (km)   error en lambda0 (grados)")
    for rms, x, _ in lista:
        da = (x[0] - X_REAL[0]) * RE_KM
        dl = np.degrees(np.angle(np.exp(1j * (x[5] - X_REAL[5]))))
        print(f"  {rms:9.0f}   {da:15.1f}   {dl:15.1f}")
    print("Órbita inicial elegida x0 =", np.round(lista[0][1], 4))
    print("Órbita real           x  =", np.round(X_REAL, 4))