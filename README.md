# Predicción de eventos de insuficiencia cardíaca

Análisis exploratorio y comparación de modelos de clasificación para estudiar la relación entre variables clínicas y la ocurrencia de un evento de fallecimiento (`DEATH_EVENT`). El desarrollo completo se encuentra en el notebook [`HEART_FAILURE.ipynb`](HEART_FAILURE.ipynb).

## Objetivo

Preparar los datos, explorar sus distribuciones y correlaciones, y comparar distintos clasificadores para predecir la variable `DEATH_EVENT`.

## Datos

El conjunto de datos se carga desde el paquete `apafib` mediante `load_heart_failure()`.

- **Registros:** 299.
- **Variables predictoras:** 12.
- **Variable objetivo:** `DEATH_EVENT` (`0`: vivo, `1`: fallecimiento durante el periodo de seguimiento).
- **Distribución de la variable objetivo:** 203 casos de la clase `0` y 96 de la clase `1`.
- **Valores ausentes:** no se detectaron valores nulos en la comprobación realizada en el notebook.

Las variables continuas identificadas en el análisis son `age`, `creatinine_phosphokinase`, `ejection_fraction`, `platelets`, `serum_creatinine`, `serum_sodium` y `time`. Las variables discretas son `anaemia`, `diabetes`, `high_blood_pressure`, `sex` y `smoking`.

## Metodología

1. **Exploración:** estadísticos descriptivos, comprobación de valores ausentes, histogramas con curvas de densidad y matriz de correlaciones.
2. **Separación de datos:** división estratificada en entrenamiento (70 %) y test (30 %), con `random_state=42`.
3. **Transformación:** se crea una segunda versión de los datos aplicando el logaritmo natural a `creatinine_phosphokinase`, `serum_creatinine` y `time`.
4. **Escalado:** se aplica `StandardScaler`, ajustándolo únicamente con los datos de entrenamiento y transformando después el conjunto de test.
5. **Modelado y evaluación:** validación cruzada de 10 particiones en entrenamiento y evaluación final en test.

Se comparan las siguientes familias y configuraciones:

- Gaussian Naive Bayes (GNB), con datos originales y transformados.
- Linear Discriminant Analysis (LDA), con datos originales y transformados.
- Regresión logística, con datos originales y transformados, tanto sin ponderación como con `class_weight='balanced'`.

Para la regresión logística se utiliza `GridSearchCV` con validación cruzada de 10 particiones y una búsqueda de valores de `C` entre `10^-3` y `10^3`, manteniendo la regularización L2.

## Resultados

La siguiente tabla recoge los resultados registrados en el notebook. Las métricas de precisión, recall y F1 son promedios macro.

| Modelo | Accuracy CV | Accuracy test | Precisión macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| GNB - original | 0,761 | 0,733 | 0,696 | 0,650 | 0,659 |
| GNB - log | 0,809 | 0,800 | 0,780 | 0,744 | 0,757 |
| LDA - original | 0,833 | 0,833 | 0,820 | 0,787 | 0,799 |
| LDA - log | 0,848 | 0,800 | 0,809 | 0,717 | 0,737 |
| Logística - original | 0,833 | 0,833 | **0,828** | 0,778 | 0,795 |
| Logística - log | **0,852** | 0,800 | 0,809 | 0,717 | 0,737 |
| Logística - original balanceada | 0,800 | 0,800 | 0,771 | 0,780 | 0,775 |
| **Logística - log balanceada** | 0,842 | **0,844** | 0,822 | **0,822** | **0,822** |

La regresión logística balanceada con transformación logarítmica obtiene la mayor accuracy en test (0,844), así como los mayores valores de recall macro y F1 macro (0,822). La regresión logística original sin balancear alcanza una precisión macro ligeramente superior (0,828 frente a 0,822). Por tanto, la configuración balanceada ofrece el mejor equilibrio general de las métricas mostradas, aunque la elección final depende del coste relativo de los falsos positivos y falsos negativos.

El notebook también genera matrices de confusión, curvas ROC y curvas precision-recall para apoyar la evaluación de los clasificadores.

## Observaciones

- La transformación logarítmica mejora los resultados de Gaussian Naive Bayes en comparación con los datos originales.
- LDA obtiene mejores resultados con los datos originales que con los transformados al evaluar el conjunto de test.
- `time` (periodo de seguimiento), `serum_creatinine` y `ejection_fraction` destacan entre las variables con mayor peso en los modelos lineales analizados.
- Se observa una relación entre `time` y `DEATH_EVENT`. Tal como se comenta en el notebook, esta relación debe interpretarse teniendo en cuenta que el periodo de seguimiento puede terminar cuando ocurre el evento.

## Requisitos

El notebook utiliza Python y las siguientes bibliotecas:

- `apafib`
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scipy`
- `scikit-learn`
- `yellowbrick`
- Jupyter Notebook o JupyterLab

Instalación de dependencias:

```bash
python -m pip install apafib numpy pandas matplotlib seaborn scipy scikit-learn yellowbrick jupyter
```

## Ejecución

1. Clona o descarga este repositorio.
2. Instala las dependencias indicadas.
3. Abre `HEART_FAILURE.ipynb` con Jupyter Notebook o JupyterLab.
4. Ejecuta las celdas en orden. El propio notebook carga los datos mediante `apafib.load_heart_failure()`.

## Limitaciones

Este trabajo recoge un ejercicio de análisis y modelado sobre el conjunto de datos utilizado. Los resultados dependen de la partición de entrenamiento/test y de las decisiones de preprocesamiento y modelado. La correlación entre variables no implica causalidad y las predicciones no deben utilizarse como diagnóstico ni como herramienta de decisión clínica.
