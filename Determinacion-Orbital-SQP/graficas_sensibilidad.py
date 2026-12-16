"""Visualización de los resultados de sensibilidad a partir de CSV.

Se generna ocho figuras en PNG y SVG sin volver a optimizar. Se distinguen
RMS ponderado, errores físicos, multiplicadores y actividad de restricciones.
Las escalas y filtros solo afectan la visualización, no los datos guardados.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
# Backend no interactivo para permitir la ejecución sin interfaz gráfica.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from modelo import propagar, RE_KM, TU_S, VU_KMS
from datos import X_REAL

COLORES=['#176b87','#b65332','#43876a','#7861a8','#d59a3c','#5a708c','#a54469','#839842']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.labelcolor':'#23384a','axes.edgecolor':'#9aabb7',
                     'text.color':'#203448','xtick.color':'#465b6b','ytick.color':'#465b6b',
                     'axes.grid':True,'grid.alpha':.20,'figure.facecolor':'white','savefig.facecolor':'white',
                     'svg.fonttype':'none'})


def leer(p):
    """Lee un archivo CSV exportado por el análisis de sensibilidad.

    Parámetros
    ----------
    p : pathlib.Path
        Ruta del archivo.

    Retorna
    -------
    list of dict
        Filas con valores de texto.
    """
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def valores(filas,k):
    """Extrae una columna numérica de los registros.

    Parámetros
    ----------
    filas : list of dict
        Registros de CSV.
    k : str
        Nombre de la columna.

    Retorna
    -------
    numpy.ndarray
        Valores convertidos a float.
    """
    return np.array([float(f[k]) for f in filas])


def buenos(filas):
    """Filtra filas que registran cumplimiento de KKT.

    Parámetros
    ----------
    filas : list of dict
        Registros de CSV.

    Retorna
    -------
    list of dict
        Filas con kkt igual a la cadena True.

    Notas
    -----
    No certifica optimalidad global.
    """
    return [f for f in filas if f['kkt']=='True']


def figura(titulo, subtitulo, filas=2, cols=2, figsize=(10,7)):
    """Crea una figura multipanel con estilo uniforme.

    Parámetros
    ----------
    titulo, subtitulo : str
        Textos de encabezado.
    filas, cols : int
        Dimensiones de la cuadrícula.
    figsize : tuple
        Tamaño en pulgadas.

    Retorna
    -------
    fig, ax : tuple
        Figura Matplotlib y arreglo bidimensional de ejes.
    """
    fig,ax=plt.subplots(filas,cols,figsize=figsize,squeeze=False)
    fig.suptitle(titulo,fontsize=17,fontweight='bold',x=.07,ha='left',y=.99)
    fig.text(.07,.92 if figsize[1]<6 else .945,subtitulo,fontsize=9.5,color='#536a7b')
    fig.subplots_adjust(left=.1,right=.97,bottom=.17 if figsize[1]<6 else .11,top=.80 if figsize[1]<6 else .87,hspace=.48,wspace=.31)
    return fig,ax


def guardar(fig, carpeta, nombre):
    """Exporta una figura en formatos raster y vectorial.

    Parámetros
    ----------
    fig : matplotlib.figure.Figure
        Figura a guardar.
    carpeta : pathlib.Path
        Directorio de salida existente.
    nombre : str
        Nombre base sin extensión.

    Retorna
    -------
    None
        Guarda PNG de 220 dpi y SVG; cierra la figura.
    """
    fig.savefig(carpeta/f'{nombre}.png',dpi=220,bbox_inches='tight',pad_inches=.18)
    fig.savefig(carpeta/f'{nombre}.svg',bbox_inches='tight',pad_inches=.18)
    plt.close(fig)


def linea(ax,x,y,titulo,ylabel,color=COLORES[0],log=False):
    """Dibuja una serie con marcadores y títulos consistentes.

    Parámetros
    ----------
    ax : matplotlib.axes.Axes
        Eje de destino.
    x, y : array_like
        Coordenadas de la serie.
    titulo, ylabel : str
        Título y etiqueta vertical.
    color : str
        Color de la línea.
    log : bool
        Si True, eje vertical logarítmico.

    Retorna
    -------
    None
        Modifica el eje recibido.
    """
    ax.plot(x,y,'o-',color=color,markersize=4,lw=1.6)
    ax.set(title=titulo,ylabel=ylabel)
    if log: ax.set_yscale('log')


def cotas(filas,nom,carpeta):
    """Grafica los barridos, su comparación y los conjuntos activos.

    Parámetros
    ----------
    filas : list of dict
        Registros de restricciones.csv.
    nom : dict
        Registro nominal.
    carpeta : pathlib.Path
        Directorio de figuras.

    Retorna
    -------
    None
        Genera las figuras 01 a 05.

    Notas
    -----
    Las primeras tres figuras amplían la zona de activación; el CSV contiene
    todas las cotas. Las reducciones porcentuales comparan magnitudes físicas
    diferentes.
    """
    datos=[('excentricidad','Excentricidad máxima','e máxima',.01,.020,'e',1.,'Excentricidad estimada',''),
           ('inclinacion','Inclinación máxima','Inclinación máxima (°)',55,60,'i_deg',1.,'Inclinación estimada','°'),
           ('semieje','Semieje mayor máximo','Altura equivalente del semieje máximo (km)',7200-RE_KM,900,'a_km',1.,'Altura equivalente estimada','km')]
    for i,(tipo,tit,xlab,ref,lim,k,fac,est,unidad) in enumerate(datos):
        # Mostrar la región cercana a la activación; el CSV conserva todas las cotas.
        fs=sorted([f for f in filas if f['tipo']==tipo and float(f['cota'])<=lim],key=lambda f:float(f['cota']))
        ok=buenos(fs); x=valores(ok,'cota'); y=valores(ok,k)-(RE_KM if tipo=='semieje' else 0)
        fig,ax=figura('Sensibilidad a la restricción de '+tit.lower().replace(' máxima','').replace(' máximo',''),
            'Una cota a la vez · mismas 187 observaciones · rama local de soluciones SQP')
        a=ax.ravel(); linea(a[0],x,valores(ok,'rms'),'A. Calidad del ajuste','RMS ponderado',log=True)
        a[0].axhline(float(nom['rms']),color='#687b86',ls='--',label='Nominal'); a[0].legend(fontsize=8)
        linea(a[1],x,y,'B. Variable estimada',f'{est} ({unidad})' if unidad else est,COLORES[2]); a[1].plot(x,x,ls=':',color='#687b86',label='Cota'); a[1].legend(fontsize=8)
        linea(a[2],x,valores(ok,'multiplicador'),'C. Multiplicador de Lagrange','Multiplicador μ',COLORES[1]); a[2].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
        linea(a[3],x,valores(ok,'error_pos_rms_m'),'D. Error físico en 24 h','RMS de posición (m)',COLORES[3],log=True)
        for b in a:
            b.axvline(ref,color='#82939e',ls='--',lw=1); b.set_xlabel(xlab)
            if len(ok)!=len(fs):
                for f in fs:
                    if f['kkt']!='True': b.axvline(float(f['cota']),color='red',alpha=.3,ls=':')
        fig.text(.1,.025,'Línea vertical: valor de referencia. Se omiten cotas lejanas al cambio de régimen (disponibles en CSV).',fontsize=8,color='#536a7b')
        guardar(fig,carpeta,f'{i+1:02d}_{tipo}')
    # comparación de las tres restricciones mediante cambios relativos
    fig,ax=figura('Degradación del ajuste frente a cotas más restrictivas',
        'Mismo problema nominal · porcentaje de reducción respecto al valor físico de referencia',1,2,(11,4.7))
    for i,(tipo,tit,_,ref,lim,*_) in enumerate(datos):
        fs=sorted(buenos([f for f in filas if f['tipo']==tipo and float(f['cota'])<=ref]),key=lambda f:float(f['cota']),reverse=True)
        x=100*(ref-valores(fs,'cota'))/ref
        for b,k in zip(ax.ravel(),('rms','error_pos_rms_m')):
            b.plot(x,valores(fs,k),'o-',label=tit,color=COLORES[i],markersize=4)
    for b,t,y in zip(ax.ravel(),('A. Ajuste de observaciones','B. Error de trayectoria'),('RMS ponderado','RMS de posición (m)')):
        b.set(title=t,xlabel='Reducción relativa de la cota (%)',ylabel=y,yscale='log'); b.legend(fontsize=8)
    fig.text(.1,.015,'Las reducciones porcentuales son descriptivas; las cotas representan magnitudes físicas diferentes.',fontsize=8,color='#536a7b')
    guardar(fig,carpeta,'04_comparacion_restricciones')
    # mapa de actividad por cada barrido, con índice de ensayo para cotas no equiespaciadas
    fig,ax=figura('Activación de las restricciones físicas', 'Azul: |cⱼ| ≤ 10⁻⁸ · gris: inactiva · rojo: sin KKT',3,1,(12,8))
    from matplotlib.colors import ListedColormap
    for b,(tipo,tit,*_) in zip(ax.ravel(),datos):
        fs=sorted([f for f in filas if f['tipo']==tipo],key=lambda f:float(f['cota']))
        # Codificar inactividad=0, actividad=1 y ausencia de KKT=2.
        m=np.array([[int(str(j) in f['activas'].split(';')) if f['kkt']=='True' else 2 for f in fs] for j in range(1,6)])
        b.imshow(m,aspect='auto',cmap=ListedColormap(['#e9edf0','#176b87','#b65332']),vmin=0,vmax=2)
        b.set_yticks(range(5),['c1: a mín.','c2: a máx.','c3: e máx.','c4: perigeo','c5: i máx.']); b.set_xticks(range(len(fs)),[f'{float(f["cota"]):g}' for f in fs],rotation=45,ha='right',fontsize=8); b.set_title(tit+(' (km sobre Rₑ)' if tipo=='semieje' else ' (°)' if tipo=='inclinacion' else ''),loc='left'); b.grid(False)
    fig.subplots_adjust(hspace=.8,bottom=.15)
    guardar(fig,carpeta,'05_restricciones_activas')


def arco(filas,carpeta):
    """Grafica el ajuste y la precisión conforme se incorporan observaciones.

    Parámetros
    ----------
    filas : list of dict
        Registros de arco.csv.
    carpeta : pathlib.Path
        Directorio de figuras.

    Retorna
    -------
    None
        Genera la figura 08.

    Notas
    -----
    El RMS total incluye observaciones ajustadas; no es una prueba
    independiente.
    """
    fs=buenos(filas); x=valores(fs,'n_observaciones')
    fig,ax=figura('Influencia de la cantidad de observaciones','Etapas de continuación originales · errores sobre la misma malla de 24 h')
    a=ax.ravel(); a[0].bar(x,valores(fs,'n_radar'),width=4,color=COLORES[0],label='Radar'); a[0].bar(x,valores(fs,'n_optico'),bottom=valores(fs,'n_radar'),width=4,color=COLORES[2],label='Óptico'); a[0].legend(fontsize=8); a[0].set(title='A. Composición de los datos',ylabel='Registros')
    linea(a[1],x,valores(fs,'error_pos_rms_m'),'B. Error físico de posición','RMS (m)',COLORES[1],log=True)
    linea(a[2],x,valores(fs,'condicion_J'),'C. Condicionamiento del Jacobiano','κ₂(J)',COLORES[3],log=True)
    linea(a[3],x,valores(fs,'rms_todos'),'D. Ajuste sobre las 187 observaciones','RMS ponderado',COLORES[0],log=True); a[3].plot(x,valores(fs,'rms'),'s--',color=COLORES[2],label='Solo datos de la etapa'); a[3].legend(fontsize=8)
    for b in a: b.set_xlabel('Número de observaciones empleadas')
    fig.text(.1,.025,'Las ventanas son acumulativas y dependen de la geometría; la evaluación global incluye datos de ajuste.',fontsize=8,color='#536a7b')
    guardar(fig,carpeta,'08_cantidad_observaciones')


def trayectoria(filas,nom,carpeta):
    """Compara los errores temporales de cuatro órbitas seleccionadas.

    Parámetros
    ----------
    filas : list of dict
        Registros de restricciones.csv.
    nom : dict
        Registro nominal.
    carpeta : pathlib.Path
        Directorio de figuras.

    Retorna
    -------
    None
        Genera la figura 06 con posición en m y velocidad en m/s.

    Notas
    -----
    Propaga las soluciones guardadas en los CSV sobre la misma malla; no
    reoptimiza.
    """
    casos=[('Nominal',nom),('e máx. = 0.008',next(f for f in filas if f['tipo']=='excentricidad' and float(f['cota'])==.008)),('i máx. = 54.5°',next(f for f in filas if f['tipo']=='inclinacion' and float(f['cota'])==54.5)),('a máx. = Rₑ + 815 km',next(f for f in filas if f['tipo']=='semieje' and float(f['cota'])==815))]
    horas=np.linspace(-12,12,721); t=horas*3600/TU_S; rr,vv=propagar(X_REAL,t)
    fig,ax=figura('Consecuencias físicas de restringir la órbita','Comparación de las trayectorias reconstruidas con la órbita sintética de referencia',2,1,(11,7))
    for i,(nombre,f) in enumerate(casos):
        if f['kkt']!='True': continue
        x=valores([{'x':f[k]} for k in ('a','h','k','p','q','lambda0')],'x'); r,v=propagar(x,t)
        for b,y in zip(ax.ravel(),(np.linalg.norm(r-rr,axis=1)*RE_KM*1000,np.linalg.norm(v-vv,axis=1)*VU_KMS*1000)):
            b.plot(horas,y,label=nombre,color=COLORES[i],lw=1.5)
    for b,ti,yl in zip(ax.ravel(),('A. Error de posición inercial','B. Error de velocidad inercial'),('Norma del error (m)','Norma del error (m/s)')):
        b.set(title=ti,ylabel=yl,xlabel='Tiempo desde la época de referencia (h)',yscale='log'); b.legend(fontsize=8,ncol=2)
    guardar(fig,carpeta,'06_error_trayectoria_restricciones')


def multiplicadores(filas,carpeta):
    """Grafica la discrepancia relativa entre dos estimaciones de sensibilidad.

    Parámetros
    ----------
    filas : list of dict
        Registros de multiplicadores.csv.
    carpeta : pathlib.Path
        Directorio de figuras.

    Retorna
    -------
    None
        Genera la figura 07 si existen perturbaciones con éxito KKT.

    Notas
    -----
    Convierte la fracción de error relativo a porcentaje.
    """
    fs=[f for f in filas if f['kkt_perturbaciones']=='True'];
    if not fs: return
    fig,ax=figura('Verificación de la sensibilidad de los multiplicadores','Derivada del óptimo local: fórmula de envolvente frente a diferencias centrales',1,1,(9,4.7))
    b=ax[0,0]; x=np.arange(len(fs)); vals=100*valores(fs,'error_relativo'); b.bar(x,vals,color=COLORES[:len(fs)],width=.5); b.set_xticks(x,[f['tipo'].capitalize() for f in fs]); b.set(title='Discrepancia relativa de ambas derivadas',ylabel='Error relativo (%)');
    for i,v in enumerate(vals): b.text(i,v,f'{v:.3g} %',ha='center',va='bottom',fontsize=9)
    b.set_ylim(0,max(vals.max()*1.25,1e-8)); fig.text(.1,.025,'Las diferencias finitas se calculan con dos soluciones SQP adicionales por restricción.',fontsize=8,color='#536a7b')
    guardar(fig,carpeta,'07_verificacion_multiplicadores')


def generar(salida):
    """Regenera las ocho figuras a partir de los CSV existentes.

    Parámetros
    ----------
    salida : str or pathlib.Path
        Directorio de resultados con los cuatro CSV.

    Retorna
    -------
    None
        Guarda imágenes en salida/figuras.

    Notas
    -----
    No ejecuta optimización; requiere los resultados previos.
    """
    salida=Path(salida); carpeta=salida/'figuras'; carpeta.mkdir(exist_ok=True)
    fs=leer(salida/'restricciones.csv'); nom=leer(salida/'nominal.csv')[0]
    cotas(fs,nom,carpeta); arco(leer(salida/'arco.csv'),carpeta); trayectoria(fs,nom,carpeta); multiplicadores(leer(salida/'multiplicadores.csv'),carpeta)
    print('Figuras guardadas en',carpeta)

if __name__=='__main__': generar(Path(__file__).parent/'resultados_sensibilidad')
