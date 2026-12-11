# Resultados para documentar en la entrega

## 6.3. Sensibilidad frente a las restricciones

Se evaluaron 48 configuraciones (16 de cada cota). Las 48 cumplieron KKT con las tolerancias originales. Al restringir una variable por debajo de su valor de referencia, aumenta el costo y la trayectoria se aleja de la órbita sintética. Los resultados corresponden a una rama local de soluciones y no certifican el óptimo global.

| Escenario | RMS ponderado | Error RMS de posición (m) | Restricciones activas |
|---|---:|---:|---|
| Nominal | 0.911 | 11.35 | Ninguna |
| e máxima = 0.008 | 231.345 | 28 527.18 | c3 |
| i máxima = 54.5° | 568.706 | 48 410.25 | c5 |
| a máxima = R_E + 815 km | 3191.525 | 349 881.26 | c2 |
| a máxima = R_E + 780 km | 22442.805 | 1 895 279.01 | c2 y c4 |

En particular, el escenario de semieje más restrictivo activa también la condición de perigeo: modificar una cota puede cambiar la actividad de otras restricciones. Esto aporta un ejemplo adicional al estudio de conjuntos activos.

Figuras 01–06: ajuste, solución estimada, multiplicador, errores de posición, comparación entre cotas y actividad. Para un informe compacto, priorizar 01, 04 y 05, y usar 06 si hay espacio.

## 6.4. Verificación de la sensibilidad de los multiplicadores

Las derivadas locales calculadas a partir de los multiplicadores y las diferencias centrales concuerdan:

| Cota | Derivada por multiplicador | Error relativo (fracción) |
|---|---:|---:|
| e máxima = 0.008 | -1.000725e10 | 9.66e-11 |
| i máxima = 54.5° | -2.411523e8 por grado | 1.68e-8 |
| H máxima = 815 km | -5.748607e8 por km | 6.48e-8 |

Las seis optimizaciones perturbadas cumplen KKT a la tolerancia de estacionariedad y complementariedad de 1e-7. Las diferencias finitas constituyen una validación numérica local, no una prueba exacta de diferenciabilidad ni de optimalidad global. Figura 07.

## 6.5. Sensibilidad a la cantidad de observaciones

Con 23 observaciones el error RMS de posición en la malla común de 24 h fue 1371.27 m y la condición del Jacobiano fue aproximadamente 34 008. Con 187 observaciones, 11.35 m y 94.83, respectivamente. El error no disminuye de manera estrictamente monótona entre etapas: también influye la geometría y el ruido. Figura 08. Las ventanas son las de continuación original y la selección del inicio utiliza una ventana de 15 TU, por lo que este estudio no es una validación independiente.

## Cómo incorporar sin extender demasiado el documento

Conservar las secciones de teoría, formulación e implementación. Ampliar la sección 6 con los estudios anteriores y elegir 4–6 figuras principales; las demás pueden quedar como material complementario. La simulación utiliza un modelo de dos cuerpos común para generar y estimar; la precisión física no se extrapola a satélites reales. No es necesario añadir algoritmos nuevos ni datos externos.
