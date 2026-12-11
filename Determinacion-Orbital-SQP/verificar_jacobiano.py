"""Pruebas del Jacobiano analítico mediante diferencias centrales.

Compara estados obtenidos por dos rutas de propagación y contrasta cada
columna de J_R en la referencia, órbitas circular y ecuatorial y candidatas.
Las diferencias numéricas se usan solo como verificación independiente
de las derivadas, no para calcular los pasos de optimización.
"""
import numpy as np
from datos import X_REAL
from inicial import candidatas
from residuos import cargar, jacobiano, jacobiano_numerico
from modelo import propagar, propagar_con_jacobiano

if __name__ == '__main__':
    grupos = cargar()
    circular = X_REAL.copy(); circular[1:3] = 0
    ecuatorial = X_REAL.copy(); ecuatorial[3:5] = 0
    # Incluir casos degenerados de la parametrización clásica y los puntos iniciales.
    casos = [('real', X_REAL), ('circular', circular), ('ecuatorial', ecuatorial)]
    casos += [(f'candidata {i+1}', x) for i, (_, x, _) in enumerate(candidatas(grupos))]
    for nombre, x in casos:
        t = np.linspace(-50,50,21)
        r,v,Jr,Jv = propagar_con_jacobiano(x,t)
        rr,vv = propagar(x,t)
        assert np.allclose(r,rr,atol=1e-12,rtol=1e-12)
        assert np.allclose(v,vv,atol=1e-12,rtol=1e-12)
        J = jacobiano(x,grupos)
        N = jacobiano_numerico(x,grupos)
        # Error relativo por columna, con denominador protegido frente a columnas pequeñas.
        errores = np.linalg.norm(J-N,axis=0)/np.maximum(np.linalg.norm(J,axis=0),1)
        print(f'{nombre:15s} error relativo máximo por columna: {max(errores):.3e}')
        assert max(errores)<1e-5
