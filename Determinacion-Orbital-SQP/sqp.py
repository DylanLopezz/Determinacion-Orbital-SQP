"""Programación cuadrática secuencial (SQP) para determinación orbital.

Implementación propia: aproximación regularizada de Gauss-Newton, QP por
enumeración de conjuntos activos, escalado, mérito l1 y búsqueda lineal.
Las cuatro métricas KKT determinan el éxito numérico; la continuación
incorpora progresivamente mediciones alrededor de la pasada inicial.
"""
from itertools import combinations

import numpy as np

import restricciones as rs
from inicial import candidatas, ventana
from modelo import RE_KM
from residuos import cargar, jacobiano, residuos

# semianchos de las ventanas de datos (1 TU = 13.4 min); la última incluye todo
VENTANAS = (1, 8, 15, 25, 40, 80, 120)


def resolver_qp(B, g, G, c):
    """Resuelve el subproblema cuadrático convexo por enumeración de conjuntos activos.

    Parámetros
    ----------
    B : numpy.ndarray, shape (6, 6)
        Matriz cuadrática definida positiva.
    g : numpy.ndarray, shape (6,)
        Gradiente del modelo cuadrático.
    G : numpy.ndarray, shape (5, 6)
        Jacobiano de restricciones.
    c : numpy.ndarray, shape (5,)
        Restricciones evaluadas en el iterado.

    Retorna
    -------
    d, mu : numpy.ndarray
        Dirección (6,) en las coordenadas recibidas y multiplicadores (5,) sin normalización de filas.

    Notas
    -----
    Minimiza g.T@d + d.T@B@d/2 sujeto a c+G@d<=0. Se prueban hasta 32 conjuntos
    activos independientes. Si no se encuentra candidato se lanza RuntimeError;
    esto no es una certificación exacta de infactibilidad.
    """
    # Normalizar las filas mejora la escala del sistema KKT; luego se deshacen los pesos.
    s = np.linalg.norm(G, axis=1)
    s[s == 0] = 1
    Gn, cn = G / s[:, None], c / s              # filas normalizadas
    # Enumerar subconjuntos de las cinco restricciones, incluido el conjunto vacío.
    for m in range(6):
        for A in map(list, combinations(range(5), m)):
            if m and np.linalg.matrix_rank(Gn[A]) < m:
                continue
            # Imponer igualdad en el conjunto activo y estacionariedad del QP.
            K = np.block([[B, Gn[A].T], [Gn[A], np.zeros((m, m))]])
            sol = np.linalg.solve(K, np.r_[-g, -cn[A]])
            d, mu_A = sol[:6], sol[6:]
            # Comprobar todas las desigualdades linealizadas, no solo las activas.
            factible = np.all(cn + Gn @ d <= 1e-9 * (1 + np.abs(cn)))
            if factible and np.all(mu_A >= -1e-9 * (1 + np.abs(mu_A))):
                mu = np.zeros(5)
                mu[A] = np.maximum(mu_A, 0) / s[A]
                return d, mu
    raise RuntimeError("El subproblema QP no es factible")


def merito(x, grupos, rho):
    """Evalúa la función de mérito con penalización l1.

    Parámetros
    ----------
    x : array_like
        Vector orbital.
    grupos : list of dict
        Mediciones de la etapa.
    rho : float
        Parámetro de penalización positivo.

    Retorna
    -------
    float
        f(x) + rho * violacion(x), o infinito fuera del dominio protegido.

    Notas
    -----
    Se rechaza a <= RP_MIN o e >= 1 antes de propagar.
    """
    a, h, k = x[:3]
    if a <= rs.RP_MIN or h*h + k*k >= 1:        # fuera del dominio de Kepler
        return np.inf
    R = residuos(x, grupos)
    return 0.5 * R @ R + rho * rs.violacion(x)


def metricas_kkt(x, mu, grupos):
    """Calcula cuatro indicadores numéricos de las condiciones KKT.

    Parámetros
    ----------
    x : array_like
        Vector orbital.
    mu : numpy.ndarray, shape (5,)
        Multiplicadores de desigualdades.
    grupos : list of dict
        Mediciones de la etapa.

    Retorna
    -------
    dict
        Estacionariedad, primal, dual y complementariedad (no negativos).

    Notas
    -----
    Se normalizan estacionariedad por las columnas de J y la norma de R, y
    complementariedad por 1+f.
    """
    R = residuos(x, grupos)
    J = jacobiano(x, grupos)
    c = rs.restricciones(x)
    G = rs.jac_restricciones(x)
    D = np.maximum(np.linalg.norm(J, axis=0), 1.0)
    f = 0.5 * R @ R
    return {
        "estacionariedad": float(np.max(np.abs(J.T @ R + G.T @ mu) / D) / (1 + np.linalg.norm(R))),
        "primal": float(max(0.0, np.max(c))),
        "dual": float(max(0.0, -np.min(mu))),
        "complementariedad": float(np.max(np.abs(mu * c)) / (1 + f)),
    }


def cumple_kkt(x, mu, grupos, tol=1e-6):
    """Comprueba la convergencia numérica con los cuatro criterios KKT.

    Parámetros
    ----------
    x : array_like
        Vector orbital.
    mu : numpy.ndarray
        Multiplicadores (5,).
    grupos : list of dict
        Mediciones.
    tol : float
        Tolerancia de estacionariedad y complementariedad.

    Retorna
    -------
    bool
        True si los cuatro indicadores cumplen las tolerancias.

    Notas
    -----
    Factibilidad primal y dual usan 1e-9; no implica mínimo global.
    """
    m = metricas_kkt(x, mu, grupos)
    return (m["estacionariedad"] <= tol and m["primal"] <= 1e-9
            and m["dual"] <= 1e-9 and m["complementariedad"] <= tol)


def sqp(x, grupos, max_iter=100, tol=1e-6, historial=None):
    """Resuelve P2 mediante programación cuadrática secuencial.

    Parámetros
    ----------
    x : numpy.ndarray, shape (6,)
        Punto inicial.
    grupos : list of dict
        Mediciones de la etapa.
    max_iter : int
        Máximo de entradas al bucle.
    tol : float
        Tolerancia de estacionariedad y complementariedad.
    historial : list or None
        Si se proporciona, recibe f, RMS y violación por iteración.

    Retorna
    -------
    x, mu, it, ok : tuple
        Solución aproximada, multiplicadores, índice de iteración desde cero y éxito KKT.

    Notas
    -----
    Usa Gauss-Newton regularizado, curvatura positiva de las restricciones,
    escalado de columnas y búsqueda lineal con mérito l1. No exige factibilidad
    de todos los iterados. El éxito se comprueba por KKT, no por falta de
    progreso.
    """
    mu, rho, gamma = np.zeros(5), 1.0, 1e-3
    for it in range(max_iter):
        R = residuos(x, grupos)
        J = jacobiano(x, grupos)
        grad = J.T @ R
        c, G = rs.restricciones(x), rs.jac_restricciones(x)
        # Escalar variables según su sensibilidad local: z=D*d.
        D = np.linalg.norm(J, axis=0)
        D[D == 0] = 1
        if historial is not None:
            historial.append({"iteracion": it, "f": float(0.5 * R @ R),
                              "rms": float(np.sqrt(np.mean(R**2))),
                              "violacion": float(rs.violacion(x))})
        # Gauss-Newton regularizado: se omiten las segundas derivadas de R.
        B = J.T @ J + gamma * np.diag(D**2)
        # Añadir las contribuciones de curvatura positiva de las restricciones.
        B[[1, 2], [1, 2]] += 2 * (mu[2] + mu[3])
        B[[3, 4], [3, 4]] += 2 * mu[4]
        # Resolver el QP escalado y regresar a las coordenadas originales.
        z, mu_qp = resolver_qp(B / np.outer(D, D), grad / D, G / D, c)
        d = z / D
        # Los multiplicadores del QP son una estimación para KKT en x.
        if cumple_kkt(x, mu_qp, grupos, tol):
            return x, mu_qp, it, True
        # Actualizar la penalización usando una cota de los multiplicadores del QP.
        rho = max(rho, 1.1 * mu_qp.max() + 1)
        phi0 = merito(x, grupos, rho)
        pendiente = min(grad @ d - rho * rs.violacion(x), 0)
        # No se declara convergencia solo por falta de progreso.
        # Búsqueda lineal por reducción a la mitad con descenso suficiente del mérito.
        alfa = 1.0
        while alfa > 1e-6 and not merito(x + alfa*d, grupos, rho) < phi0 + 1e-4*alfa*pendiente:
            alfa /= 2
        if alfa > 1e-6:
            x = x + alfa * d
            mu = mu_qp
            # Reducir amortiguación tras un paso completo; aumentarla si se recorta.
            gamma = max(gamma / 10, 1e-9) if alfa == 1 else min(gamma * 10, 1e6)
        elif gamma < 1e6:
            gamma *= 100
        else:
            break
    # Recalcular los multiplicadores en el punto final cuando sea posible.
    try:
        R, J = residuos(x, grupos), jacobiano(x, grupos)
        G, c = rs.jac_restricciones(x), rs.restricciones(x)
        D = np.maximum(np.linalg.norm(J, axis=0), 1)
        B = J.T @ J + gamma * np.diag(D**2)
        _, mu = resolver_qp(B / np.outer(D, D), (J.T @ R) / D, G / D, c)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        pass
    return x, mu, it, cumple_kkt(x, mu, grupos, tol)


def resolver(x, centro, grupos, imprimir=False):
    """Resuelve sucesivamente las ventanas de continuación.

    Parámetros
    ----------
    x : numpy.ndarray
        Punto inicial (6,).
    centro : float
        Centro de la pasada inicial (TU).
    grupos : list of dict
        Observaciones completas.
    imprimir : bool
        Si True, imprime el resumen de cada etapa.

    Retorna
    -------
    x, mu : numpy.ndarray
        Punto y multiplicadores de la última etapa.

    Notas
    -----
    Cada etapa inicializa la siguiente, aun si ok es False; conviene comprobar
    KKT al final.
    """
    for W in VENTANAS:
        datos = ventana(grupos, centro, W)
        x, mu, it, ok = sqp(x, datos)
        if imprimir:
            R = residuos(x, datos)
            print(f"  W={W:4d}  residuos={R.size:4d}  iteraciones={it:3d}  "
                  f"rms={np.sqrt(np.mean(R**2)):10.3f}  convergió={ok}")
    return x, mu


def informe_kkt(x, mu, grupos):
    """Imprime un diagnóstico de la solución orbital y su Jacobiano.

    Parámetros
    ----------
    x : numpy.ndarray
        Punto evaluado.
    mu : numpy.ndarray
        Multiplicadores.
    grupos : list of dict
        Mediciones.

    Retorna
    -------
    None
        Escribe objetivo, RMS, restricciones, multiplicadores, KKT, rango y condición.
    """
    R, J = residuos(x, grupos), jacobiano(x, grupos)
    c, G = rs.restricciones(x), rs.jac_restricciones(x)
    D = np.maximum(np.linalg.norm(J, axis=0), 1.0)
    print(f"  f = {0.5 * R @ R:.2f}   rms = {np.sqrt(np.mean(R**2)):.3f}")
    print("  c  =", " ".join(f"{v:10.2e}" for v in c))
    print("  mu =", " ".join(f"{v:10.2e}" for v in mu))
    estac = np.max(np.abs(J.T @ R + G.T @ mu) / D) / (1 + np.linalg.norm(R))
    print(f"  estacionariedad (relativa) = {estac:.1e}")
    print(f"  factibilidad primal: max c = {c.max():.1e}")
    print(f"  factibilidad dual:  min mu = {mu.min():.1e}")
    holgura = np.max(np.abs(mu * c)) / (1 + 0.5 * R @ R)
    print(f"  holgura (relativa a f)     = {holgura:.1e}")
    print("  KKT completo:", cumple_kkt(x, mu, grupos))
    s = np.linalg.svd(J, compute_uv=False)
    print(f"  rango de J = {np.linalg.matrix_rank(J)}   condición = {s[0] / s[-1]:.1e}")


if __name__ == "__main__":
    from datos import X_REAL

    grupos = cargar()
    _, x0, centro = candidatas(grupos)[0]

    for e_max in (0.1, 0.008):                  # inactiva y activa
        rs.E_MAX = e_max
        print(f"\n===== e_max = {e_max} =====")
        x, mu = resolver(x0, centro, grupos, imprimir=True)
        print("Condiciones KKT:")
        informe_kkt(x, mu, grupos)
        err = x - X_REAL
        err[5] = np.angle(np.exp(1j * err[5]))
        print("Solución x* =", np.round(x, 6))
        print(f"  e = {np.hypot(x[1], x[2]):.6f}   "
              f"i = {np.degrees(2 * np.arctan(np.hypot(x[3], x[4]))):.4f} grados")
        print(f"  error en a = {err[0] * RE_KM * 1000:.1f} m")
        print("  error x* - x_real =", " ".join(f"{v:.1e}" for v in err))