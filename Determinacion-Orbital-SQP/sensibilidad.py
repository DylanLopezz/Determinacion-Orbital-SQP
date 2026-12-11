"""Experimentos deterministas de sensibilidad del problema P2.

Ejecuta 48 escenarios de cotas, tres contrastes de multiplicadores mediante
diferencias centrales y siete etapas de continuación. Conserva los datos
nominales; X_REAL solo se utiliza para evaluar errores físicos.
Uso: python sensibilidad.py o python sensibilidad.py --solo-graficas.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
import csv
import numpy as np
import restricciones as rs
from datos import X_REAL
from inicial import candidatas, ventana
from modelo import RE_KM, TU_S, VU_KMS, propagar
from residuos import cargar, residuos, jacobiano
from sqp import VENTANAS, sqp, metricas_kkt, cumple_kkt

# Los CSV y las figuras se escriben junto a los módulos, no en una ruta absoluta externa.
SALIDA = Path(__file__).resolve().parent / 'resultados_sensibilidad'
# Malla común de evaluación física: 721 instantes en 24 horas.
TIEMPO = np.linspace(-12, 12, 721) * 3600 / TU_S
REF_R, REF_V = propagar(X_REAL, TIEMPO)
# Cada entrada contiene la constante a modificar, el índice de c_j (base cero) y 16 cotas.
CONFIG = {
    'excentricidad': ('E_MAX', 2, [.004,.006,.007,.0079,.008,.0081,.009,.0095,.0099,.010,.0101,.0105,.012,.015,.020,.1]),
    'inclinacion': ('I_MAX', 4, [50,52,53,54,54.49,54.5,54.51,54.9,54.95,55,55.05,55.1,56,60,75,150]),
    'semieje': ('A_MAX', 1, [780,800,810,814.9,815,815.1,820,821,821.5,821.8,821.86,821.9,822,830,900,2000]),
}
@contextmanager
def cota(tipo, valor):
    """Cambia temporalmente una cota física y restaura el estado al salir.

    Parámetros
    ----------
    tipo : str
        excentricidad, inclinacion o semieje.
    valor : float
        Excentricidad, grados o altura equivalente H en km.

    Retorna
    -------
    context manager
        Permite ejecutar un bloque con la cota modificada.

    Notas
    -----
    Para inclinación se actualiza TAU; para semieje a_max=(RE_KM+H)/RE_KM.
    finally restaura valores incluso si ocurre un error.
    """
    attr, _, _ = CONFIG[tipo]
    viejo, tau = getattr(rs, attr), rs.TAU
    if tipo == 'inclinacion':
        rs.I_MAX = np.radians(valor); rs.TAU = np.tan(rs.I_MAX/2)
    elif tipo == 'semieje': rs.A_MAX = (RE_KM + valor)/RE_KM
    else: rs.E_MAX = valor
    try: yield
    finally:
        setattr(rs, attr, viejo); rs.TAU = tau


def guardar(nombre, filas):
    """Exporta registros de un experimento a CSV.

    Parámetros
    ----------
    nombre : str
        Nombre del archivo en SALIDA.
    filas : list of dict
        Registros; pueden tener campos distintos.

    Retorna
    -------
    None
        Escribe CSV UTF-8 con BOM, si hay registros.

    Notas
    -----
    Usa la unión de claves para conservar información de posibles fallas.
    """
    if not filas: return
    campos = list(dict.fromkeys(k for fila in filas for k in fila))
    with (SALIDA / nombre).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=campos); w.writeheader(); w.writerows(filas)


def resolver_continuacion(grupos):
    """Obtiene la solución nominal con inicialización geométrica.

    Parámetros
    ----------
    grupos : list of dict
        Observaciones completas.

    Retorna
    -------
    x, mu, total, ok : tuple
        Punto final, multiplicadores, entradas de bucle acumuladas y éxito KKT final.

    Notas
    -----
    No utiliza X_REAL para inicializar. Lanza RuntimeError si no hay candidatas.
    """
    candidatos = candidatas(grupos)
    if not candidatos: raise RuntimeError('No se encontró candidata óptica factible')
    _, x, centro = candidatos[0]; total = 0
    for W in VENTANAS:
        x, mu, it, ok = sqp(x, ventana(grupos, centro, W)); total += it + 1
    return x, mu, total, cumple_kkt(x, mu, grupos)


def medir(x, mu, grupos, it, segundos, ok):
    """Evalúa calidad de ajuste, optimalidad numérica y precisión física.

    Parámetros
    ----------
    x, mu : numpy.ndarray
        Solución orbital (6,) y multiplicadores (5,).
    grupos : list of dict
        Mediciones empleadas en el ajuste.
    it : int
        Entradas al bucle SQP, incluida la comprobación terminal.
    segundos : float
        Tiempo medido.
    ok : bool
        Indicador de éxito del algoritmo.

    Retorna
    -------
    dict
        Parámetros, objetivo, RMS, métricas KKT, restricciones, multiplicadores, rango y condición de J, errores físicos.

    Notas
    -----
    Compara con la referencia sintética en 721 instantes de 24 h. Posición en m,
    velocidad en m/s; RMS ponderado adimensional. Actividad: |c_j|<=1e-8,
    distinta de factibilidad.
    """
    R = residuos(x, grupos); J = jacobiano(x, grupos)
    r,v = propagar(x, TIEMPO)
    dr = np.linalg.norm(r - REF_R, axis=1)*RE_KM*1000
    dv = np.linalg.norm(v - REF_V, axis=1)*VU_KMS*1000
    c = rs.restricciones(x); e = np.hypot(x[1],x[2]); inc = np.degrees(2*np.arctan(np.hypot(x[3],x[4])))
    delta = x-X_REAL; delta[5] = np.arctan2(np.sin(delta[5]), np.cos(delta[5]))
    d = dict(kkt=bool(ok and cumple_kkt(x,mu,grupos)), entradas_bucle=it, segundos=segundos,
             n_observaciones=R.size//2, f=float(.5*R@R), rms=float(np.sqrt(np.mean(R**2))),
             a_km=x[0]*RE_KM, e=e, i_deg=inc, perigeo_alt_km=x[0]*RE_KM*(1-e)-RE_KM,
             error_a_m=delta[0]*RE_KM*1000, error_e=e-.01, error_i_deg=inc-55,
             error_lambda_deg=np.degrees(delta[5]), error_pos_rms_m=np.sqrt(np.mean(dr**2)),
             error_pos_max_m=dr.max(), error_vel_rms_ms=np.sqrt(np.mean(dv**2)),
             rango_J=np.linalg.matrix_rank(J), condicion_J=np.linalg.cond(J),
             activas=';'.join(str(j+1) for j in np.flatnonzero(np.abs(c)<=1e-8)) or 'ninguna')
    d.update(metricas_kkt(x,mu,grupos))
    d.update({k:float(v) for k,v in zip(('a','h','k','p','q','lambda0'),x)})
    d.update({f'c{j+1}':float(v) for j,v in enumerate(c)})
    d.update({f'mu{j+1}':float(v) for j,v in enumerate(mu)})
    return d


def derivada(tipo, valor, mu):
    """Calcula la sensibilidad local del óptimo mediante los multiplicadores.

    Parámetros
    ----------
    tipo : str
        Cota modificada.
    valor : float
        Valor de la cota, en sus unidades de barrido.
    mu : numpy.ndarray
        Multiplicadores de las cinco desigualdades.

    Retorna
    -------
    float
        Derivada del valor óptimo local respecto de la cota.

    Notas
    -----
    Fórmula de envolvente: -2*e_max*mu3, -mu2/RE_KM o
    -mu5*tau*(1+tau**2)*pi/180. Supone una rama regular diferenciable.
    """
    if tipo == 'excentricidad': return -2*valor*mu[2]
    if tipo == 'semieje': return -mu[1]/RE_KM
    tau = np.tan(np.radians(valor)/2)
    return -mu[4]*tau*(1+tau*tau)*np.pi/180


def restricciones(grupos, xnom):
    """Ejecuta los 48 escenarios de cotas y verifica tres sensibilidades locales.

    Parámetros
    ----------
    grupos : list of dict
        Observaciones completas, fijas en todos los ensayos.
    xnom : numpy.ndarray
        Solución nominal.

    Retorna
    -------
    None
        Exporta restricciones.csv y multiplicadores.csv.

    Notas
    -----
    Se recorre cada cota desde la más permisiva; solo un punto con KKT
    inicializa el siguiente. Las diferencias centrales usan dos optimizaciones
    por cota seleccionada.
    """
    filas, difs = [], []
    for tipo, (_, j, valores) in CONFIG.items():
        x = xnom.copy()
        # Seguir una rama local desde la cota más permisiva hacia la más restrictiva.
        for valor in sorted(valores, reverse=True):
            info = dict(tipo=tipo, cota=valor, indice_restriccion=j+1)
            with cota(tipo, valor):
                t = perf_counter()
                try:
                    y,mu,it,ok = sqp(x.copy(), grupos, max_iter=150)
                    d = medir(y,mu,grupos,it+1,perf_counter()-t,ok)
                    filas.append(dict(info, **d, multiplicador=mu[j], derivada_multiplicador=derivada(tipo,valor,mu)))
                    if d['kkt']: x = y
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                    filas.append(dict(info,kkt=False,error=str(exc)))
        # Contrastar la derivada local con dos nuevas soluciones alrededor de una cota activa.
        centro, paso = {'excentricidad':(.008,1e-6),'inclinacion':(54.5,1e-3),'semieje':(815,.01)}[tipo]
        central = next(f for f in filas if f['tipo']==tipo and f['cota']==centro)
        if central['kkt']:
            y = np.array([central[k] for k in ('a','h','k','p','q','lambda0')]); ff=[]; checks=[]
            for v in (centro-paso,centro+paso):
                with cota(tipo,v):
                    z,mu,it,ok = sqp(y.copy(),grupos,max_iter=150,tol=1e-7)
                    R=residuos(z,grupos); ff.append(.5*R@R); checks.append(bool(ok))
            num=(ff[1]-ff[0])/(2*paso); teo=central['derivada_multiplicador']
            difs.append(dict(tipo=tipo,cota=centro,paso=paso,derivada_multiplicador=teo,
                             derivada_diferencias=num,error_relativo=abs(num-teo)/max(abs(teo),1),
                             kkt_perturbaciones=all(checks)))
        print(f'Restricción {tipo}: {sum(f["kkt"] for f in filas if f["tipo"]==tipo)}/{len(valores)} KKT',flush=True)
    guardar('restricciones.csv',filas); guardar('multiplicadores.csv',difs)


def arco(grupos):
    """Estudia las siete etapas de incorporación progresiva de observaciones.

    Parámetros
    ----------
    grupos : list of dict
        Observaciones completas.

    Retorna
    -------
    None
        Exporta arco.csv con métricas por etapa.

    Notas
    -----
    La evaluación física usa la misma malla de 24 h. El RMS total incluye datos
    de ajuste: no es validación independiente.
    """
    _, x, centro=candidatas(grupos)[0]; filas=[]
    for W in VENTANAS:
        g=ventana(grupos,centro,W); t=perf_counter()
        y,mu,it,ok=sqp(x.copy(),g); d=medir(y,mu,g,it+1,perf_counter()-t,ok)
        # Medir el arco observado real; W es semiancho y no duración de las mediciones.
        tiempos=np.concatenate([a['t'] for a in g]); d.update(W_TU=W,W_h=W*TU_S/3600,
            arco_real_h=(tiempos.max()-tiempos.min())*TU_S/3600,centro_TU=centro,
            n_radar=sum(a['t'].size for a in g if a['tipo']=='radar'),n_optico=sum(a['t'].size for a in g if a['tipo']=='optico'),
            rms_todos=float(np.sqrt(np.mean(residuos(y,grupos)**2))))
        filas.append(d)
        if d['kkt']: x=y
    guardar('arco.csv',filas)
    print('Arco:',sum(f['kkt'] for f in filas),'/',len(filas),'KKT',flush=True)


def main():
    """Controla la ejecución por línea de comandos.

    Retorna
    -------
    None
        Genera CSV y figuras, o solo figuras con --solo-graficas.

    Notas
    -----
    Si la solución nominal no cumple KKT, se detiene antes del barrido.
    """
    p=ArgumentParser(description=__doc__); p.add_argument('--solo-graficas',action='store_true'); a=p.parse_args()
    SALIDA.mkdir(exist_ok=True)
    if not a.solo_graficas:
        grupos=cargar(); t=perf_counter(); xnom,mu,it,ok=resolver_continuacion(grupos)
        if not ok: raise RuntimeError('El problema nominal no cumple KKT')
        guardar('nominal.csv',[medir(xnom,mu,grupos,it,perf_counter()-t,ok)])
        restricciones(grupos,xnom); arco(grupos)
    from graficas_sensibilidad import generar
    generar(SALIDA)

if __name__=='__main__': main()
