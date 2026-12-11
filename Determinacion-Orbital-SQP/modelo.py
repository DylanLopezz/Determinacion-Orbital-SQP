"""Modelo orbital de dos cuerpos en elementos equinocciales.

Convención: x=(a,h,k,p,q,lambda0); DU=radio terrestre, TU=sqrt(DU**3/mu),
VU=DU/TU. Los ángulos internos están en radianes. Marco geocéntrico inercial,
Tierra esférica y rotación uniforme, sin perturbaciones ni tiempo de luz.
El Jacobiano se calcula analíticamente respecto de las seis componentes de x.
"""
import numpy as np

# Constantes
RE_KM = 6378.1363
MU_KM = 398600.4415                       # km^3/s^2
TU_S = np.sqrt(RE_KM**3 / MU_KM)          # segundos por TU
VU_KMS = RE_KM / TU_S                     # km/s por unidad de velocidad
W_E = 7.2921158553e-5 * TU_S              # rotación terrestre, rad/TU


def clasicos_a_equinocciales(a, e, i, Om, w, M0):
    """Convierte elementos clásicos a la parametrización equinoccial.

    Parámetros
    ----------
    a : float
        Semieje mayor en DU.
    e : float
        Excentricidad.
    i, Om, w, M0 : float
        Inclinación, nodo ascendente, argumento del perigeo y anomalía media, en radianes.

    Retorna
    -------
    numpy.ndarray, shape (6,)
        Vector (a, h, k, p, q, lambda0).

    Notas
    -----
    Evita las singularidades clásicas de órbitas circulares y ecuatoriales
    prógradas.
    """
    t = np.tan(i / 2)
    return np.array([a,
                     e * np.sin(w + Om), e * np.cos(w + Om),
                     t * np.sin(Om), t * np.cos(Om),
                     M0 + w + Om])


def resolver_kepler(lam, h, k, tol=1e-13, max_iter=60):
    """Resuelve la ecuación de Kepler equinoccial mediante Newton salvaguardado.

    Parámetros
    ----------
    lam : array_like
        Longitud media en radianes, escalar o vector.
    h, k : float
        Componentes de excentricidad.
    tol : float
        Tolerancia absoluta del residuo.
    max_iter : int
        Máximo de iteraciones.

    Retorna
    -------
    numpy.ndarray
        Longitud excéntrica F en cada instante.

    Notas
    -----
    F - k sin(F) + h cos(F) = lam. Para e < 1 la derivada es positiva y la raíz
    pertenece a [lam-e, lam+e]. Si e >= 1 se lanza ValueError. Al agotar
    iteraciones se devuelve la última aproximación.
    """
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    e = np.hypot(h, k)
    if e >= 1:
        raise ValueError("Órbita no elíptica (e >= 1)")
    # Acotar F usando |k sin(F)-h cos(F)| <= e permite salvaguardar Newton.
    lo, hi = lam - e - 1e-12, lam + e + 1e-12    # la raíz está aquí
    # La longitud media es una aproximación inicial natural de la longitud excéntrica.
    F = lam.copy()
    for _ in range(max_iter):
        g = F - k * np.sin(F) + h * np.cos(F) - lam
        if np.max(np.abs(g)) < tol:
            break
        lo = np.where(g < 0, F, lo)
        hi = np.where(g > 0, F, hi)
        # Paso de Newton; la bisección evita abandonar el intervalo que contiene la raíz.
        F_new = F - g / (1 - k * np.cos(F) - h * np.sin(F))
        fuera = (F_new < lo) | (F_new > hi)
        F = np.where(fuera, 0.5 * (lo + hi), F_new)
    return F


def propagar(x, t, t0=0.0):
    """Propaga una órbita elíptica con dinámica de dos cuerpos.

    Parámetros
    ----------
    x : array_like, shape (6,)
        Elementos equinocciales; a en DU y lambda0 en radianes.
    t : array_like
        Instantes en TU.
    t0 : float
        Época de referencia en TU.

    Retorna
    -------
    pos, vel : numpy.ndarray
        Arreglos (N, 3) de posición en DU y velocidad en VU.

    Notas
    -----
    El movimiento medio es n = a**(-3/2). Se calcula el estado en el plano
    orbital y se proyecta en la base inercial.
    """
    a, h, k, p, q, lam0 = x
    t = np.atleast_1d(np.asarray(t, dtype=float))
    n = a**-1.5
    F = resolver_kepler(lam0 + n * (t - t0), h, k)
    sF, cF = np.sin(F), np.cos(F)
    beta = 1 / (1 + np.sqrt(1 - h*h - k*k))

    # Coordenadas y velocidades en el plano orbital antes de rotar al marco inercial.
    X = a * ((1 - h*h*beta) * cF + h*k*beta * sF - k)
    Y = a * ((1 - k*k*beta) * sF + h*k*beta * cF - h)
    r = a * (1 - k * cF - h * sF)
    Xd = n * a*a / r * (h*k*beta * cF - (1 - h*h*beta) * sF)
    Yd = n * a*a / r * ((1 - k*k*beta) * cF - h*k*beta * sF)

    # Base ortonormal del plano en función de los elementos de inclinación.
    s = 1 + p*p + q*q
    f = np.array([1 - p*p + q*q, 2*p*q, -2*p]) / s
    g = np.array([2*p*q, 1 + p*p - q*q, 2*q]) / s

    pos = np.outer(X, f) + np.outer(Y, g)
    vel = np.outer(Xd, f) + np.outer(Yd, g)
    return pos, vel


def estado_estacion(lat, lon, alt_km, t, theta0=0.0, t0=0.0):
    """Calcula el estado inercial de una estación sobre la Tierra esférica.

    Parámetros
    ----------
    lat, lon : float
        Latitud y longitud en radianes.
    alt_km : float
        Altura sobre el radio terrestre, en km.
    t : array_like
        Instantes en TU.
    theta0, t0 : float
        Ángulo de rotación inicial (rad) y época (TU).

    Retorna
    -------
    pos, vel : numpy.ndarray
        Arreglos (N, 3), en DU y VU.

    Notas
    -----
    La rotación terrestre es uniforme; la velocidad es el producto cruz del
    vector de rotación y la posición.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    R = 1 + alt_km / RE_KM
    th = theta0 + W_E * (t - t0) + lon
    pos = R * np.column_stack([np.cos(lat) * np.cos(th),
                               np.cos(lat) * np.sin(th),
                               np.full_like(th, np.sin(lat))])
    vel = W_E * np.column_stack([-pos[:, 1], pos[:, 0], np.zeros_like(th)])
    return pos, vel


def observar(x, t, pos_est, vel_est, tipo, t0=0.0):
    """Predice las dos mediciones de cada observación.

    Parámetros
    ----------
    x : array_like
        Vector orbital de seis elementos.
    t : array_like
        Instantes en TU.
    pos_est, vel_est : numpy.ndarray
        Estados de estación (N, 3), en DU y VU.
    tipo : str
        "optico" o "radar".
    t0 : float
        Época de referencia (TU).

    Retorna
    -------
    numpy.ndarray, shape (N, 2)
        (ascensión recta, declinación) en radianes o (rango, velocidad radial) en DU y VU.

    Notas
    -----
    Un tipo de instrumento no reconocido produce ValueError.
    """
    r, v = propagar(x, t, t0)
    rho, rho_d = r - pos_est, v - vel_est
    d = np.linalg.norm(rho, axis=1)
    if tipo == "optico":
        alfa = np.arctan2(rho[:, 1], rho[:, 0])
        delta = np.arcsin(np.clip(rho[:, 2] / d, -1, 1))
        return np.column_stack([alfa, delta])
    if tipo == "radar":
        return np.column_stack([d, np.sum(rho * rho_d, axis=1) / d])
    raise ValueError("tipo debe ser 'optico' o 'radar'")


def propagar_con_jacobiano(x, t, t0=0.0):
    """Propaga la órbita y diferencia analíticamente el estado respecto a x.

    Parámetros
    ----------
    x : array_like, shape (6,)
        Elementos equinocciales.
    t : array_like
        Instantes en TU.
    t0 : float
        Época en TU.

    Retorna
    -------
    r, v, Jr, Jv : numpy.ndarray
        Estados (N, 3) y Jacobianos (N, 3, 6), en unidades canónicas.

    Notas
    -----
    Se diferencia implícitamente Kepler y luego se aplica la regla del producto.
    No se diferencian las iteraciones de Newton.
    """
    a, h, k, p, q, lam0 = x
    t = np.atleast_1d(np.asarray(t, dtype=float))
    # Cada vector canónico representa la derivada de una coordenada de x.
    da, dh, dk, dp, dq, dl = np.eye(6)
    n = a**-1.5
    dn = -1.5*n/a * da
    F = resolver_kepler(lam0 + n*(t-t0), h, k)
    S, C = np.sin(F), np.cos(F)
    D = 1-k*C-h*S
    # Diferenciación implícita de Kepler: D=1-k*cos(F)-h*sin(F)>0.
    dF = (dl + (t-t0)[:,None]*dn - C[:,None]*dh + S[:,None]*dk)/D[:,None]
    dS, dC = C[:,None]*dF, -S[:,None]*dF
    w = np.sqrt(1-h*h-k*k)
    beta = 1/(1+w)
    db = beta**2*(h*dh+k*dk)/w
    A, B, E = 1-h*h*beta, h*k*beta, 1-k*k*beta
    # Regla de la cadena para los coeficientes de la posición en el plano.
    dA = -2*h*beta*dh-h*h*db
    dB = beta*(k*dh+h*dk)+h*k*db
    dE = -2*k*beta*dk-k*k*db
    U, V = A*C+B*S-k, E*S+B*C-h
    dU = C[:,None]*dA+A*dC+S[:,None]*dB+B*dS-dk
    dV = S[:,None]*dE+E*dS+C[:,None]*dB+B*dC-dh
    X, Y = a*U, a*V
    dX, dY = U[:,None]*da+a*dU, V[:,None]*da+a*dV
    # Diferenciar el factor de velocidad L=n*a/D y las componentes planas.
    dD = -C[:,None]*dk-k*dC-S[:,None]*dh-h*dS
    L = n*a/D
    dL = (a*dn+n*da)/D[:,None]-L[:,None]*dD/D[:,None]
    P, Q = B*C-A*S, E*C-B*S
    dP = C[:,None]*dB+B*dC-S[:,None]*dA-A*dS
    dQ = C[:,None]*dE+E*dC-S[:,None]*dB-B*dS
    Xd, Yd = L*P, L*Q
    dXd, dYd = P[:,None]*dL+L[:,None]*dP, Q[:,None]*dL+L[:,None]*dQ
    s = 1+p*p+q*q
    # Derivar la base inercial mediante la regla del cociente.
    ds = 2*p*dp+2*q*dq
    f = np.array([1-p*p+q*q, 2*p*q, -2*p])/s
    g = np.array([2*p*q, 1+p*p-q*q, 2*q])/s
    df = (np.array([-2*p*dp+2*q*dq, 2*q*dp+2*p*dq, -2*dp])-f[:,None]*ds)/s
    dg = (np.array([2*q*dp+2*p*dq, 2*p*dp-2*q*dq, 2*dq])-g[:,None]*ds)/s

    def combinar(U, V, dU, dV):
        """Proyecta las componentes planas y sus derivadas en la base inercial.

        Parámetros
        ----------
        U, V : numpy.ndarray
            Componentes planas (N,).
        dU, dV : numpy.ndarray
            Derivadas (N, 6).

        Retorna
        -------
        estado, J : numpy.ndarray
            Estado (N, 3) y Jacobiano (N, 3, 6).

        Notas
        -----
        Usa las bases f, g y sus derivadas df, dg del ámbito exterior.
        """
        estado = np.outer(U,f)+np.outer(V,g)
        J = (f[None,:,None]*dU[:,None,:]+U[:,None,None]*df
             +g[None,:,None]*dV[:,None,:]+V[:,None,None]*dg)
        return estado, J

    r, Jr = combinar(X,Y,dX,dY)
    v, Jv = combinar(Xd,Yd,dXd,dYd)
    return r,v,Jr,Jv


def jac_observar(x, t, pos_est, vel_est, tipo, t0=0.0):
    """Calcula el Jacobiano analítico de las mediciones predichas.

    Parámetros
    ----------
    x : array_like
        Elementos orbitales.
    t : array_like
        Instantes (TU).
    pos_est, vel_est : numpy.ndarray
        Estados de estación (N, 3).
    tipo : str
        Instrumento óptico o radar.
    t0 : float
        Época en TU.

    Retorna
    -------
    numpy.ndarray, shape (N, 2, 6)
        Derivadas de los observables respecto a los seis parámetros.

    Notas
    -----
    La ascensión recta no está definida en los polos ópticos (b=0); se lanza
    ValueError.
    """
    r,v,Jr,Jv = propagar_con_jacobiano(x,t,t0)
    u, w = r-pos_est, v-vel_est
    rho = np.linalg.norm(u,axis=1)
    # Contracción vector-Jacobiano para la derivada del rango.
    drho = np.einsum('ni,nij->nj',u,Jr)/rho[:,None]
    if tipo == 'radar':
        radial = np.sum(u*w,axis=1)/rho
        d_radial = (np.einsum('ni,nij->nj',w,Jr)
                    +np.einsum('ni,nij->nj',u,Jv)
                    -radial[:,None]*drho)/rho[:,None]
        return np.stack((drho,d_radial),axis=1)
    if tipo == 'optico':
        ux,uy,uz = u.T
        b = np.hypot(ux,uy)
        if np.any(b == 0):
            raise ValueError('Ascensión recta indefinida en el polo')
        dal = (ux[:,None]*Jr[:,1,:]-uy[:,None]*Jr[:,0,:])/b[:,None]**2
        db = (ux[:,None]*Jr[:,0,:]+uy[:,None]*Jr[:,1,:])/b[:,None]
        dde = (b[:,None]*Jr[:,2,:]-uz[:,None]*db)/rho[:,None]**2
        return np.stack((dal,dde),axis=1)
    raise ValueError('tipo debe ser optico o radar')


# ---------------------------------------------------------------- pruebas
def _propagar_clasico(a, e, i, Om, w, M0, t):
    """Calcula posiciones mediante elementos clásicos como referencia independiente.

    Parámetros
    ----------
    a, e : float
        Semieje (DU) y excentricidad.
    i, Om, w, M0 : float
        Ángulos en radianes.
    t : numpy.ndarray
        Instantes en TU.

    Retorna
    -------
    numpy.ndarray, shape (N, 3)
        Posiciones inerciales en DU.

    Notas
    -----
    Solo se usa para contrastar la propagación equinoccial.
    """
    M = M0 + a**-1.5 * t
    E = M.copy()
    for _ in range(60):
        E -= (E - e*np.sin(E) - M) / (1 - e*np.cos(E))
    pf = np.column_stack([a*(np.cos(E) - e),
                          a*np.sqrt(1 - e*e)*np.sin(E),
                          np.zeros_like(E)])

    def R3(u):
        """Construye una matriz de rotación alrededor del tercer eje.

        Parámetros
        ----------
        u : float
            Ángulo en radianes.

        Retorna
        -------
        numpy.ndarray, shape (3, 3)
            Matriz de rotación.
        """
        return np.array([[np.cos(u), -np.sin(u), 0],
                         [np.sin(u), np.cos(u), 0], [0, 0, 1]])

    R1 = np.array([[1, 0, 0],
                   [0, np.cos(i), -np.sin(i)], [0, np.sin(i), np.cos(i)]])
    return pf @ (R3(Om) @ R1 @ R3(w)).T


if __name__ == "__main__":
    t = np.linspace(-5, 5, 41)
    casos = {
        "general":              (1.2, 0.05, 0.9, 1.0, 2.0, 0.5),
        "circular":             (1.2, 0.0, 0.9, 1.0, 0.0, 0.5),
        "ecuatorial":           (1.2, 0.05, 0.0, 0.0, 2.0, 0.5),
        "circular ecuatorial":  (1.2, 0.0, 0.0, 0.0, 0.0, 0.5),
        "muy excéntrica":       (4.0, 0.7, 1.1, 4.0, 3.0, 6.0),
    }
    for nombre, el in casos.items():
        x = clasicos_a_equinocciales(*el)
        r, v = propagar(x, t)
        err_r = np.max(np.abs(r - _propagar_clasico(*el, t)))
        d = 1e-6
        v_num = (propagar(x, t + d)[0] - propagar(x, t - d)[0]) / (2 * d)
        err_v = np.max(np.abs(v - v_num))
        print(f"{nombre:22s} error posición {err_r:.1e}   error velocidad {err_v:.1e}")
