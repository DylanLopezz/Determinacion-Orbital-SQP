# Determinación orbital mediante programación no lineal

**Proyecto final de Programación No Lineal — Universidad Nacional de Colombia, Sede Medellín**

Autor: Dylan Stiv López Escobar · Facultad de Ciencias

Este proyecto reconstruye una órbita terrestre a partir de observaciones sintéticas de radar y telescopio. La estimación se formula como un problema de mínimos cuadrados no lineales ponderados con restricciones físicas y se resuelve mediante una implementación propia de programación cuadrática secuencial (SQP). Se estudian la calidad del ajuste, las condiciones de optimalidad, la robustez de la inicialización y la sensibilidad de las soluciones.

## Contenido

- [Modelo matemático](#modelo-matemático)
- [Método de solución](#método-de-solución)
- [Instalación y ejecución](#instalación-y-ejecución)
- [Resultados principales](#resultados-principales)
- [Organización del repositorio](#organización-del-repositorio)
- [Documentación y verificación](#documentación-y-verificación)
- [Limitaciones](#limitaciones)
- [Referencias](#referencias)

## Modelo matemático

Se utiliza un modelo de dos cuerpos en elementos equinocciales, un marco geocéntrico inercial y una Tierra esférica en rotación uniforme. El vector de decisión es

$$x=(a,h,k,p,q,\lambda_0)^T\in\mathbb{R}^6,$$

con $a$ el semieje mayor en unidades canónicas y

$$h=e\sin(\omega+\Omega),\qquad k=e\cos(\omega+\Omega),$$

$$p=\tan(i/2)\sin\Omega,\qquad q=\tan(i/2)\cos\Omega,$$

$$\lambda_0=M_0+\omega+\Omega.$$

La longitud excéntrica $F$ se obtiene resolviendo

$$F-k\sin F+h\cos F=\lambda_0+a^{-3/2}(t-t_0).$$

Cada medición aporta dos residuos: rango y velocidad radial para radar, ascensión recta y declinación para telescopio. Las discrepancias entre las mediciones y las predicciones se dividen por sus desviaciones estándar; la componente de ascensión recta se ajusta angularmente y se pondera por el coseno de la declinación observada. Se construye el vector adimensional $R(x)\in\mathbb{R}^{2N}$ y se minimiza

$$\min_x f(x)=\frac12 R(x)^T R(x)$$

sujeto a las siguientes cinco desigualdades:

| Restricción | Expresión (≤ 0) | Interpretación |
|---|---|---|
| $c_1$ | $a_{\min}-a$ | Semieje mínimo |
| $c_2$ | $a-a_{\max}$ | Semieje máximo |
| $c_3$ | $h^2+k^2-e_{\max}^2$ | Excentricidad máxima |
| $c_4$ | $h^2+k^2-(1-r_{p,\min}/a)^2$ | Radio de perigeo mínimo |
| $c_5$ | $p^2+q^2-\tan^2(i_{\max}/2)$ | Inclinación máxima |

No hay restricciones de igualdad explícitas: la ecuación de Kepler se resuelve internamente en cada propagación. Las longitudes se expresan en DU, los tiempos en TU y las velocidades en VU, con $DU=R_E=6378.1363$ km, $TU=\sqrt{R_E^3/\mu_E}\approx806.811$ s y $VU=DU/TU$.

### Datos nominales

Las 187 observaciones (374 residuos) corresponden a una simulación de 24 horas. La órbita sintética tiene semieje de 7200 km, excentricidad 0.01 e inclinación 55°. La referencia se utiliza para generar observaciones y calcular errores físicos, **no para inicializar ni resolver el problema**.

| Estación simulada | Instrumento | Observaciones |
|---|---|---:|
| Medellín | Radar | 45 |
| Madrid | Radar | 106 |
| Chile | Telescopio | 21 |
| Tenerife | Telescopio | 15 |
| **Total** | | **187** |

Se emplea ruido normal instrumental con semilla fija (`1`): 30 m de rango, 0.3 m/s de velocidad radial y 10 segundos de arco en las componentes ópticas ponderadas. El archivo [`observaciones.csv`](observaciones.csv) contiene los datos nominales. Las cotas físicas iniciales corresponden a semiejes de $R_E+300$ y $R_E+2000$ km, perigeo mínimo de $R_E+200$ km, excentricidad máxima 0.1 e inclinación máxima 150°.

## Método de solución

La implementación de SQP utiliza el Jacobiano analítico $J=J_R(x)$ y el gradiente $\nabla f(x)=J^TR(x)$. En cada iteración se aproxima el problema por un QP:

$$\min_d\; \nabla f(x)^T d+\frac12d^TBd,\qquad c(x)+G(x)d\leq 0.$$

La matriz $B$ es una aproximación regularizada de Gauss–Newton, con las contribuciones positivas de curvatura de las restricciones. $G$ es el Jacobiano de las cinco desigualdades.

El procedimiento incluye:

1. Construcción de candidatas iniciales circulares a partir de direcciones ópticas y selección por RMS local.
2. Evaluación del estado orbital, residuos, Jacobiano y restricciones.
3. Escalado de variables y resolución del QP mediante enumeración de hasta $2^5=32$ conjuntos activos.
4. Estimación de multiplicadores de Lagrange y comprobación de KKT.
5. Búsqueda lineal con función de mérito $\Phi_\rho(x)=f(x)+\rho\sum_j\max(0,c_j(x))$ y actualización de regularización.
6. Continuación con semianchos de ventana de 1, 8, 15, 25, 40, 80 y 120 TU.

Las cuatro métricas KKT (estacionariedad, factibilidad primal y dual, complementariedad) determinan el éxito numérico. Las tolerancias nominales son $10^{-6}$ para estacionariedad y complementariedad normalizadas, y $10^{-9}$ para factibilidad primal y dual. La implementación está en [`sqp.py`](sqp.py). Se comparan también Levenberg–Marquardt (LM) y BFGS de SciPy, que en este proyecto no imponen las cinco restricciones.

## Instalación y ejecución

### Requisitos

Se verificó la ejecución con Python 3.13.5 y las versiones fijadas en [`requirements.txt`](requirements.txt): NumPy 2.3.5, SciPy 1.17.0 y Matplotlib 3.10.8. No se requieren datos externos ni un solucionador QP comercial.

Descarga o clona este repositorio y abre una terminal en su carpeta raíz. Se recomienda crear un entorno virtual:

```bash
python -m venv .venv
```

En Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

En Linux/macOS:

```bash
source .venv/bin/activate
```

Instala las dependencias:

```bash
python -m pip install -r requirements.txt
```

### Reproducir el proyecto

El CSV nominal ya está incluido. Para regenerarlo desde la semilla fija, ejecuta `python datos.py` (sobrescribe `observaciones.csv`). A continuación:

```bash
python verificar_jacobiano.py
python inicial.py
python sqp.py
python comparar.py
python graficas.py
python sensibilidad.py
```

| Comando | Resultado |
|---|---|
| `python verificar_jacobiano.py` | Contrasta las derivadas analíticas con diferencias centrales y ejecuta aserciones. |
| `python inicial.py` | Muestra las candidatas geométricas y el punto elegido. |
| `python sqp.py` | Resuelve los casos de excentricidad máxima 0.1 y 0.008; imprime diagnósticos KKT. |
| `python comparar.py` | Compara métodos, robustez y autovalores de la Hessiana reducida. |
| `python graficas.py` | Guarda las curvas de convergencia en `graficas/`. |
| `python sensibilidad.py` | Genera los cuatro CSV y ocho figuras de sensibilidad. |

Las salidas de consola de los tres experimentos principales se conservan también como archivos TXT. Si deseas actualizarlas, puedes redirigir la salida (por ejemplo, `python sqp.py > resultados_sqp.txt`). Los tiempos dependen del equipo y de la ejecución.

Para regenerar únicamente las ocho figuras a partir de los CSV existentes, sin repetir las optimizaciones:

```bash
python sensibilidad.py --solo-graficas
```

## Resultados principales

### Solución nominal

| Indicador | Resultado |
|---|---:|
| Valor objetivo | 155.269 |
| RMS ponderado | 0.911 |
| Semieje mayor estimado | 7199.999885 km |
| Excentricidad estimada | 0.010000349 |
| Inclinación estimada | 54.999921° |
| Error RMS de posición (24 h) | 11.35 m |
| Error RMS de velocidad (24 h) | 0.01125 m/s |
| Rango del Jacobiano | 6 |
| Número de condición del Jacobiano | 94.83 |
| Restricciones activas | Ninguna |
| Cumplimiento de KKT | Sí |

El RMS ponderado es $\sqrt{2f/m}$, donde $m=2N$; no representa directamente un error de posición. Los errores físicos se calculan sobre una malla común de 721 instantes en 24 horas comparando con la órbita sintética de referencia.

### Comparación de métodos y robustez

En el caso nominal, los tres métodos obtuvieron un buen ajuste ($RMS<1.1$) y soluciones factibles desde las cinco candidatas, tanto con continuación como sin ella. Con perturbaciones iniciales de ±300 km en el semieje, los tres métodos alcanzaron el umbral de ajuste cuando se utilizó continuación y ninguno lo alcanzó sin ella. El criterio de ajuste no sustituye a KKT. Los conteos de SQP, LM y BFGS tampoco representan la misma magnitud computacional.

![Convergencia de SQP con continuación](graficas/con_continuacion.png)

### Sensibilidad frente a restricciones

Se prueban 16 valores para cada una de tres cotas superiores (excentricidad, inclinación y semieje), manteniendo los datos y las demás restricciones. Los 48 escenarios cumplen KKT a las tolerancias del algoritmo. Se sigue una rama local, desde la cota más permisiva hacia la más restrictiva.

| Escenario | RMS ponderado | Error RMS de posición (m) | Activas |
|---|---:|---:|---|
| Nominal | 0.911 | 11.35 | Ninguna |
| $e_{\max}=0.008$ | 231.345 | 28 527.18 | $c_3$ |
| $i_{\max}=54.5^\circ$ | 568.706 | 48 410.25 | $c_5$ |
| $a_{\max}=R_E+815$ km | 3191.525 | 349 881.26 | $c_2$ |
| $a_{\max}=R_E+780$ km | 22442.805 | 1 895 279.01 | $c_2,c_4$ |

![Sensibilidad frente a la excentricidad máxima](resultados_sensibilidad/figuras/01_excentricidad.png)

La factibilidad y la optimalidad numérica no implican necesariamente precisión física. Una cota puede excluir la órbita de referencia, incluso si el optimizador satisface KKT. Además, el acoplamiento entre semieje y perigeo puede activar más de una desigualdad.

### Sensibilidad de los multiplicadores

Las derivadas locales del óptimo obtenidas con los multiplicadores se contrastan con diferencias centrales mediante seis optimizaciones adicionales. Los errores relativos para excentricidad, inclinación y semieje son, respectivamente, $9.66\times10^{-11}$, $1.68\times10^{-8}$ y $6.48\times10^{-8}$. Esta comparación respalda la interpretación local de los multiplicadores; no demuestra optimalidad global.

### Cantidad de observaciones

En las siete etapas de continuación, el error RMS de posición pasa de 1371.27 m (23 observaciones) a 11.35 m (187 observaciones). El condicionamiento del Jacobiano mejora en general, de aproximadamente 34 008 a 94.83. El error no disminuye estrictamente en todas las etapas, porque también varían la extensión temporal y la geometría de las observaciones.

![Influencia de la cantidad de observaciones](resultados_sensibilidad/figuras/08_cantidad_observaciones.png)

## Organización del repositorio

```text
Determinacion-Orbital-SQP/
├── README.md
├── requirements.txt
├── .gitignore
├── modelo.py                  # Propagación y Jacobianos del estado y observables
├── datos.py                   # Generación de observaciones sintéticas
├── residuos.py                # Residuos, objetivo y Jacobiano ponderado
├── restricciones.py           # Desigualdades y gradientes
├── inicial.py                 # Construcción de candidatas y ventanas temporales
├── sqp.py                     # QP, SQP, continuación y condiciones KKT
├── comparar.py                # LM, BFGS, robustez y segundo orden
├── verificar_jacobiano.py      # Pruebas independientes de derivadas
├── graficas.py                # Curvas de convergencia
├── sensibilidad.py            # Experimentos complementarios
├── graficas_sensibilidad.py   # Figuras a partir de CSV
├── observaciones.csv
├── resultados_sqp.txt
├── resultados_comparacion.txt
├── resultados_jacobiano.txt
├── correccion_jacobiano.tex    # Desarrollo matemático complementario
├── GUIA_INFORME.md             # Resumen de resultados para el informe
├── graficas/                  # Dos figuras de convergencia en PNG
└── resultados_sensibilidad/
    ├── nominal.csv
    ├── restricciones.csv
    ├── multiplicadores.csv
    ├── arco.csv
    └── figuras/              # Ocho figuras en PNG y SVG
```

Los CSV de sensibilidad contienen la solución nominal, los barridos, los contrastes de multiplicadores y las etapas del arco de observación. En particular, `activas` identifica restricciones con $|c_j|\leq 10^{-8}$ y `kkt` indica cumplimiento de las tolerancias numéricas. El campo `entradas_bucle` cuenta entradas al bucle de SQP, incluida la comprobación terminal, no evaluaciones de función. El tiempo `segundos` es una medida de ejecución y no una métrica de precisión. Las figuras de cotas amplían la zona de activación; los CSV conservan el barrido completo.

## Documentación y verificación

Los 11 módulos están documentados en español. Las funciones incluyen docstrings con propósito, parámetros, retornos y notas matemáticas cuando corresponde. Los comentarios de implementación explican las decisiones de interés numérico: escalado, derivación de Kepler, solución de sistemas KKT y tratamiento de restricciones. Por ejemplo, se puede consultar el contrato de SQP desde Python:

```bash
python -c "from sqp import sqp; help(sqp)"
```

La revisión de documentación mantuvo la estructura sintáctica ejecutable de todos los módulos (comparación AST ignorando docstrings). Se ejecutaron los proyectos original y documentado con las mismas dependencias y configuración numérica: las 187 observaciones y los cuatro CSV experimentales coincidieron, salvo los tiempos de ejecución. También coincidieron los diagnósticos de los programas principales, excluyendo tiempos de comparación. Se verificaron 48/48 escenarios de restricciones, 7/7 etapas de continuación y las seis optimizaciones perturbadas para el contraste de multiplicadores. Las pruebas del Jacobiano cumplen la tolerancia de $10^{-5}$ y se regeneraron las figuras.

Los archivos de resultados originales se conservan para mantener la correspondencia con el informe. Al repetir el experimento en otro entorno pueden aparecer pequeñas diferencias de redondeo o de tiempos.

## Limitaciones

- Los datos son sintéticos y se utiliza el mismo modelo dinámico para simular y estimar; la precisión no se extrapola a satélites reales.
- No se incluyen perturbaciones orbitales, errores sistemáticos de estaciones ni corrección por tiempo de luz.
- La función objetivo no es convexa y la verificación KKT no certifica optimalidad global. El análisis de segundo orden aporta evidencia numérica local para los dos escenarios originales.
- La continuación de cotas sigue ramas locales; el procedimiento de enumeración del QP crece combinatoriamente con el número de restricciones.
- La comparación de cantidad de datos no constituye una validación independiente: el RMS total incluye datos de ajuste y la inicialización emplea una ventana de 15 TU.
- Se conserva una sola realización nominal de ruido. No se realizan experimentos Monte Carlo.

## Referencias

- Tapley, B. D., Schutz, B. E. y Born, G. H. (2004). *Statistical Orbit Determination*. Elsevier Academic Press.
- Vallado, D. A. (2013). *Fundamentals of Astrodynamics and Applications*, 4.ª ed. Microcosm Press.
- Broucke, R. A. y Cefola, P. J. (1972). On the equinoctial orbit elements. *Celestial Mechanics*, 5(3), 303–310.
- Nocedal, J. y Wright, S. J. (2006). *Numerical Optimization*, 2.ª ed. Springer.

---

**Autor:** Dylan Stiv López Escobar  
**Asignatura:** Programación No Lineal  
**Profesor:** Doc. Diego Alejandro Muñoz Durango  
**Institución:** Universidad Nacional de Colombia, Sede Medellín
