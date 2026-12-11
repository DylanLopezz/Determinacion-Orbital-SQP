"""Comparación nominal de SQP, Levenberg-Marquardt y BFGS.

Se prueban cinco candidatas iniciales, con y sin continuación, y perturbaciones
del semieje inicial. LM y BFGS no imponen las desigualdades del P2. También
se estima la curvatura de la Hessiana reducida para dos soluciones SQP.
"""
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, minimize

import restricciones as rs
from inicial import candidatas, ventana
from modelo import RE_KM
from residuos import cargar, jacobiano, residuos
from sqp import VENTANAS, resolver, sqp, cumple_kkt


def en_dominio(x):
    """Verifica el dominio básico protegido de la propagación.

    Parámetros
    ----------
    x : array_like
        Vector orbital.

    Retorna
    -------
    bool
        True si a > RP_MIN y e < 1.

    Notas
    -----
    No equivale a satisfacer las cinco restricciones físicas.
    """
    return x[0] > rs.RP_MIN and x[1]**2 + x[2]**2 < 1


# Cada método devuelve (x, número de iteraciones)
def con_sqp(x, datos):
    """Ejecuta el método SQP para una etapa.

    Parámetros
    ----------
    x : numpy.ndarray
        Punto inicial.
    datos : list of dict
        Mediciones.

    Retorna
    -------
    x, it : tuple
        Punto final y número de entradas al bucle (it+1).

    Notas
    -----
    El indicador de convergencia no se devuelve en esta interfaz comparativa.
    """
    x, _, it, _ = sqp(x, datos)
    return x, it + 1


def con_lm(x, datos):
    """Ejecuta Levenberg-Marquardt mediante SciPy.

    Parámetros
    ----------
    x : numpy.ndarray
        Punto inicial.
    datos : list of dict
        Mediciones.

    Retorna
    -------
    x, njev : tuple
        Punto final y número de evaluaciones del Jacobiano.

    Notas
    -----
    Usa Jacobiano analítico y escalado jac. No impone las cinco desigualdades;
    fuera del dominio se asignan residuos artificialmente grandes.
    """
    m = 2 * sum(g["t"].size for g in datos)
    sol = least_squares(
        lambda y: residuos(y, datos) if en_dominio(y) else np.full(m, 1e10),
        x, jac=lambda y: jacobiano(y, datos), method="lm", x_scale="jac")
    return sol.x, sol.njev


def con_bfgs(x0, datos):
    """Ejecuta BFGS en coordenadas escaladas.

    Parámetros
    ----------
    x0 : numpy.ndarray
        Punto inicial.
    datos : list of dict
        Mediciones.

    Retorna
    -------
    x, nit : tuple
        Punto final en coordenadas originales y número de iteraciones.

    Notas
    -----
    El escalado se obtiene del Jacobiano inicial. Método sin restricciones; se
    protege el dominio mediante un costo grande.
    """
    D = np.linalg.norm(jacobiano(x0, datos), axis=0)     # escalado inicial
    D[D == 0] = 1

    def f_y_grad(z):
        """Evalúa objetivo y gradiente en coordenadas escaladas z.

        Parámetros
        ----------
        z : numpy.ndarray
            Desplazamiento escalado respecto de x0.

        Retorna
        -------
        f, grad : tuple
            Costo y gradiente con respecto a z.

        Notas
        -----
        Aplica la regla de la cadena; fuera del dominio devuelve costo artificial y
        gradiente cero.
        """
        x = x0 + z / D
        if not en_dominio(x):
            return 1e30, np.zeros(6)
        R = residuos(x, datos)
        return 0.5 * R @ R, jacobiano(x, datos).T @ R / D

    sol = minimize(f_y_grad, np.zeros(6), jac=True, method="BFGS",
                   options={"gtol": 1e-4, "maxiter": 500})
    return x0 + sol.x / D, sol.nit


def probar(metodo, x, centro, grupos, continuacion):
    """Ejecuta un método con o sin continuación temporal.

    Parámetros
    ----------
    metodo : callable
        Adaptador que devuelve punto y conteo.
    x : numpy.ndarray
        Punto inicial.
    centro : float
        Centro de ventana en TU.
    grupos : list of dict
        Mediciones.
    continuacion : bool
        Si True usa todas las ventanas.

    Retorna
    -------
    x, total : tuple
        Punto final y suma de conteos propios del método.

    Notas
    -----
    Los conteos de SQP, LM y BFGS no son directamente comparables.
    """
    total = 0
    for W in (VENTANAS if continuacion else VENTANAS[-1:]):
        x, it = metodo(x, ventana(grupos, centro, W))
        total += it
    return x, total


def comparar(grupos, inicios):
    """Imprime la comparación de los tres métodos desde todas las candidatas.

    Parámetros
    ----------
    grupos : list of dict
        Observaciones completas.
    inicios : list of tuple
        Candidatas (RMS, x0, centro).

    Retorna
    -------
    None
        Imprime tabla de ajuste, factibilidad, objetivo, conteo y tiempo.

    Notas
    -----
    RMS < 1.1 es un criterio experimental de ajuste; no demuestra convergencia
    KKT.
    """
    print(f"{'metodo':6s} {'cont':5s} {'RMS<1.1':>8s} {'factibles':>9s} "
          f"{'f mejor':>12s} {'viol. max':>11s} {'iter. prom':>11s} {'s/prom':>9s}")
    for nombre, metodo in [("SQP", con_sqp), ("LM", con_lm), ("BFGS", con_bfgs)]:
        for cont in (True, False):
            resultados, t0 = [], perf_counter()
            for _, x0, centro in inicios:
                x, it = probar(metodo, x0.copy(), centro, grupos, cont)
                R = residuos(x, grupos)
                f = 0.5 * R @ R
                rms = np.sqrt(np.mean(R**2))
                viol = max(0., rs.restricciones(x).max())
                resultados.append((f, rms, viol, it))
            elapsed = (perf_counter() - t0) / len(inicios)
            print(f"{nombre:6s} {('si' if cont else 'no'):5s} "
                  f"{sum(v[1]<1.1 for v in resultados):3d}/{len(inicios):<4d} "
                  f"{sum(v[2]<1e-9 for v in resultados):4d}/{len(inicios):<4d} "
                  f"{min(v[0] for v in resultados):12.3f} "
                  f"{max(v[2] for v in resultados):11.2e} "
                  f"{np.mean([v[3] for v in resultados]):11.1f} {elapsed:9.2f}")
    print("Nota: LM y BFGS no imponen restricciones; RMS<1.1 no implica KKT.")
    print("Las iteraciones no son directamente comparables entre bibliotecas.")


def robustez(grupos, inicio):
    """Evalúa la sensibilidad de los métodos al error inicial de semieje.

    Parámetros
    ----------
    grupos : list of dict
        Observaciones completas.
    inicio : tuple
        Candidata (RMS, x0, centro).

    Retorna
    -------
    None
        Imprime éxito o falla de ajuste para cada perturbación y método.

    Notas
    -----
    Perturba a en +/-100 y +/-300 km compensando la fase en el centro de la
    pasada.
    """
    _, x0, centro = inicio
    print(f"\n{'error añadido en a':>19s}   {'método':6s} {'con cont.':>10s} {'sin cont.':>10s}")
    for km in (-300, -100, 100, 300):
        x = x0.copy()
        x[0] += km / RE_KM
        x[5] += (x0[0]**-1.5 - x[0]**-1.5) * centro
        for nombre, metodo in [("SQP", con_sqp), ("LM", con_lm), ("BFGS", con_bfgs)]:
            marcas = []
            for cont in (True, False):
                R = residuos(probar(metodo, x, centro, grupos, cont)[0], grupos)
                marcas.append("éxito" if np.sqrt(np.mean(R**2)) < 1.1 else "falla")
            print(f"{km:16d} km   {nombre:6s} {marcas[0]:>10s} {marcas[1]:>10s}")


def segundo_orden(x, mu, grupos, h=1e-6):
    """Estima autovalores de la Hessiana reducida del lagrangiano.

    Parámetros
    ----------
    x : numpy.ndarray
        Punto evaluado.
    mu : numpy.ndarray
        Multiplicadores.
    grupos : list of dict
        Observaciones.
    h : float
        Paso de diferencias centradas del gradiente.

    Retorna
    -------
    numpy.ndarray
        Autovalores sobre el subespacio tangente escalado.

    Notas
    -----
    Se añade la curvatura exacta de las restricciones. Positividad da evidencia
    numérica suficiente bajo KKT y LICQ; no prueba exacta ni global.
    """
    def grad(y):
        """Evalúa el gradiente de mínimos cuadrados para diferencias centrales.

        Parámetros
        ----------
        y : numpy.ndarray
            Vector orbital.

        Retorna
        -------
        numpy.ndarray
            J_R(y).T @ R(y).
        """
        return jacobiano(y, grupos).T @ residuos(y, grupos)

    # Aproximar la Hessiana del objetivo diferenciando el gradiente analítico.
    H = np.column_stack([(grad(x + h*u) - grad(x - h*u)) / (2*h) for u in np.eye(6)])
    H = (H + H.T) / 2
    # Incorporar la Hessiana exacta de las restricciones ponderada por mu.
    H[[1, 2], [1, 2]] += 2 * (mu[2] + mu[3])
    H[[3, 4], [3, 4]] += 2 * mu[4]
    eps = 1 - rs.RP_MIN / x[0]
    H[0, 0] += mu[3] * 2 * rs.RP_MIN / x[0]**4 * (2*x[0] - 3*rs.RP_MIN)

    D = np.linalg.norm(jacobiano(x, grupos), axis=0)    # no altera los signos
    activas = (mu > 1e-8) & (np.abs(rs.restricciones(x)) < 1e-7)
    Z = np.eye(6)
    if activas.any():                                   # núcleo de grad c activos
        A = rs.jac_restricciones(x)[activas] / D
        Z = np.linalg.svd(A)[2][activas.sum():].T
    # Proyectar la Hessiana escalada sobre el subespacio tangente.
    return np.linalg.eigvalsh(Z.T @ (H / np.outer(D, D)) @ Z)


if __name__ == "__main__":
    grupos = cargar()
    inicios = candidatas(grupos)

    print("Comparación desde las", len(inicios), "órbitas iniciales\n")
    comparar(grupos, inicios)
    robustez(grupos, inicios[0])

    for e_max in (0.1, 0.008):
        rs.E_MAX = e_max
        x, mu = resolver(inicios[0][1], inicios[0][2], grupos)
        vp = segundo_orden(x, mu, grupos)
        print(f"\nSegundo orden con e_max = {e_max}: dimensión del subespacio = {vp.size}")
        print("  valores propios:", " ".join(f"{v:.2e}" for v in vp))
        print("  segundo orden suficiente:", "sí" if vp.min() > 0 and cumple_kkt(x, mu, grupos) else "no garantizado")