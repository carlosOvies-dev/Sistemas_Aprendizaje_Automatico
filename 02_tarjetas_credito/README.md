# Modelo de Aprobación de Tarjetas de Crédito

Proyecto de clasificación supervisada en **Scikit-learn** cuyo objetivo es predecir el riesgo de rechazo (`1 = Denegada`, `0 = Concedida`) en solicitudes de tarjetas de crédito a partir de datos personales y socioeconómicos del cliente.

## El reto
El dataset **Credit Card Details** de Kaggle (`1.548` solicitudes) presenta varios desafíos habituales en problemas reales de banca:
* **Fuerte desbalanceo de clases:** 88,7 % de solicitudes aprobadas frente a solo un 11,3 % rechazadas.
* **Anomalías en los datos:** valores negativos en fechas, código artificial (`365243`) para identificar a clientes jubilados, valores extremos (*outliers*) en ingresos y perfiles idénticos con decisiones contradictorias.
* **Criterio ético y de negocio:** descarte razonado de variables sensibles (`GENDER`, `Marital_status`) y redundantes (`Family_Members`, con correlación de `0.89` frente a `CHILDREN`).

## Arquitectura del Pipeline
Todo el flujo de preprocesamiento y modelado se ha encapsulado dentro de un único `Pipeline` tras una división estratificada **80 % entrenamiento / 20 % test** (`stratify=y`, `random_state=42`) para garantizar reproducibilidad y cero fuga de datos (*data leakage*):

1. **Limpieza personalizada (`LimpiadorDatosClientes`):** transformador propio (`BaseEstimator`, `TransformerMixin`) que convierte días a años, corrige el código de jubilados y etiqueta ocupaciones faltantes de pensionistas.
2. **Preprocesamiento por ramas (`ColumnTransformer`):**
   * **Numéricas asimétricas (`Annual_income`, `anios_trabajados`):** imputación por mediana + `np.log1p` + `RobustScaler`.
   * **Edad (`edad_anios`):** imputación por mediana + discretización en 4 cuartiles (`KBinsDiscretizer`).
   * **Numéricas discretas (`CHILDREN`):** imputación por mediana + `StandardScaler`.
   * **Binarias y nominales:** `OneHotEncoder` (`drop='if_binary'` y `handle_unknown='ignore'`).
   * **Alta cardinalidad (`Type_Occupation`):** `TargetEncoder(cv=5)` + `StandardScaler`.
3. **Selección y modelado:** `SelectKBest(f_classif)` + `LogisticRegression(class_weight='balanced')`, optimizados con `GridSearchCV` (validación cruzada estratificada de 5 pliegues) y ajuste de umbral con `TunedThresholdClassifierCV`.

## Resultados principales (Conjunto de Test · 310 clientes)

| Métrica | Valor en Test | Interpretación |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.6588** | Superior al `0.6030` de validación cruzada (sin sobreajuste). |
| **Recall (Denegada · 1)** | **66 %** | Detecta 23 de los 35 clientes de riesgo reales (`TP = 23`, `FN = 12`). |
| **Precisión (Concedida · 0)** | **94 %** | Cuando el modelo aprueba una tarjeta, acierta en 183 de 195 casos. |
| **Precisión (Denegada · 1)** | **20 %** | Genera 92 falsas alarmas sobre 275 clientes buenos (`FP = 92`). |

### Conclusión de negocio
Aunque la metodología es rigurosa y el modelo ordena mejor que el azar (`AUC = 0.66`), **no es apto para automatizar rechazos en producción** debido al alto volumen de falsas alarmas. La limitación reside en la ausencia de variables financieras críticas (historial de impagos, deudas activas, tipo de contrato). Como siguientes pasos se propone incorporar dichos datos y evaluar algoritmos no lineales como **Random Forest** o **XGBoost**.

## Cómo ejecutar el proyecto en local

1. Clona el repositorio y accede a la carpeta del proyecto:
   ```bash
   git clone https://github.com/carlosOvies-dev/Sistemas_Aprendizaje_Automatico.git
   cd Sistemas_Aprendizaje_Automatico/02_tarjetas_credito
   ```
2. Crea el entorno virtual e instala las dependencias con `uv`:
   ```bash
   uv sync
   ```
3. Abre el cuaderno en VS Code o Jupyter, selecciona el kernel de `.venv` y ejecuta todas las celdas en orden (el dataset se descarga automáticamente con `kagglehub`).