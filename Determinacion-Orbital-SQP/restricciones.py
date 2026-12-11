"""Desigualdades físicas del problema P2 y sus gradientes analíticos.

Convención c(x)<=0, multiplicadores no negativos. Orden fijo: semieje mínimo,
semieje máximo, excentricidad, perigeo e inclinación. Las distancias están
en DU y los ángulos en radianes. El módulo sensibilidad modifica temporalmente
las constantes de las cotas y las restaura después de cada ensayo.
"""
import numpy as np

from modelo import RE_KM, clasicos_a_equinocciales

# Límites físicos (valores elegidos; se pueden cambiar)
A_MIN = (RE_KM + 300) / RE_KM          # semieje mayor mínimo
A_MAX = (RE_KM + 2000) / RE_KM         # semieje mayor máximo
RP_MIN = (RE_KM + 200) / RE_KM         # radio mínimo de perigeo
E_MAX = 0.1
I_MAX = np.radians(150)
TAU = np.tan(I_MAX / 2)

# Hipótesis usadas para LICQ (sección 3.2)
assert RP_MIN < A_MIN < A_MAX
assert not np.isclose(E_MAX, 1 - RP_MIN / A_MIN)
assert not np.isclose(E_MAX, 1 - RP_MIN / A_MAX)


def restricciones(x):
    """Evalúa las cinco desigualdades físicas del problema P2.

    Parámetros
    ----------
    x : array_like, shape (6,)
        Elementos equinocciales.

    Retorna
    -------
    numpy.ndarray, shape (5,)
        c1 a c5: semieje mínimo, máximo, excentricidad, perigeo e inclinación.

    Notas
    -----
    La factibilidad equivale a c_j <= 0. La restricción de perigeo cuadrática es
    equivalente a a(1-e)>=RP_MIN dentro del dominio factible.
    """
    a, h, k, p, q, _ = x
    # Radio máximo de excentricidad impuesto por el perigeo para este semieje.
    eps = 1 - RP_MIN / a
    return np.array([A_MIN - a,
                     a - A_MAX,
                     h*h + k*k - E_MAX**2,
                     h*h + k*k - eps**2,
                     p*p + q*q - TAU**2])


def jac_restricciones(x):
    """Calcula los gradientes analíticos de las desigualdades.

    Parámetros
    ----------
    x : array_like, shape (6,)
        Elementos equinocciales.

    Retorna
    -------
    numpy.ndarray, shape (5, 6)
        Fila j: gradiente de c_j.

    Notas
    -----
    La longitud media no aparece en ninguna restricción.
    """
    a, h, k, p, q, _ = x
    eps = 1 - RP_MIN / a
    G = np.zeros((5, 6))
    G[0, 0] = -1
    G[1, 0] = 1
    G[2, 1:3] = 2*h, 2*k
    # La cota de perigeo acopla a, h y k; por eso aparece una derivada en a.
    G[3, :3] = -2 * eps * RP_MIN / a**2, 2*h, 2*k
    G[4, 3:5] = 2*p, 2*q
    return G


def violacion(x):
    """Mide la violación total de las desigualdades mediante norma l1 de la parte positiva.

    Parámetros
    ----------
    x : array_like
        Vector orbital (6,).

    Retorna
    -------
    float
        Suma de max(0, c_j(x)).

    Notas
    -----
    Es cero si y solo si el punto es factible, salvo efectos de redondeo.
    """
    return np.sum(np.maximum(0, restricciones(x)))


# ---------------------------------------------------------------- pruebas
if __name__ == "__main__":
    from datos import X_REAL

    np.set_printoptions(precision=4, suppress=False)
    print("Órbita real:      ", restricciones(X_REAL), " violación =", violacion(X_REAL))

    mala = clasicos_a_equinocciales(1.05, 0.05, 1.0, 0.5, 0.5, 0.0)
    print("Perigeo muy bajo: ", restricciones(mala), f" violación = {violacion(mala):.1e}")

    d = 1e-6
    G_num = np.column_stack([
        (restricciones(mala + d*u) - restricciones(mala - d*u)) / (2*d)
        for u in np.eye(6)])
    print(f"Error de los gradientes: {np.max(np.abs(jac_restricciones(mala) - G_num)):.1e}")