# Sistemas de Aprendizaje Automático

Repositorio con las prácticas y proyectos desarrollados en la asignatura de **Sistemas de Aprendizaje Automático**.

## Índice de prácticas

| Carpeta | Práctica | Descripción breve | Estado |
| :--- | :--- | :--- | :--- |
| [`01_taxis_ny`](./01_taxis_ny) | Análisis de taxis de Nueva York | Limpieza de datos, redes neuronales con embeddings (`ModeloEntrenamiento`), PCA en 2D y análisis de anomalías (JFK). | Completada |
| [`02_tarjetas_credito`](./02_tarjetas_credito) | Modelo de aprobación de tarjetas de crédito | Pipeline completo en Scikit-learn sin fuga de datos, transformador propio, `TargetEncoder`, `GridSearchCV`, ajuste de umbral y evaluación con Curva ROC. | Completada |
| [`03_umbrales_roc`](./03_umbrales_roc) | Umbrales de decisión y Curva ROC | Regresión logística, ajuste de umbral por función de coste con `TunedThresholdClassifierCV` y comparación de curvas ROC y AUC. | Completada |
| [`04_umbral_f1`](./04_umbral_f1) | Umbral óptimo para F1-Score | Optimización del umbral de decisión mediante función de coste (`1 - F1`) con `TunedThresholdClassifierCV` y comparación de matrices de confusión. | Completada |

## Tecnologías y herramientas

* **Lenguaje:** Python 3.12
* **Gestor de entornos y dependencias:** `uv` (`pyproject.toml` y `uv.lock`)
* **Librerías principales:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, TensorFlow / Keras

## Cómo ejecutar el proyecto en local

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/carlosOvies-dev/Sistemas_Aprendizaje_Automatico.git
   cd Sistemas_Aprendizaje_Automatico
   ```
2. Entrar en la carpeta de la práctica que quieras ejecutar y sincronizar el entorno con `uv`:
   ```bash
   cd 02_tarjetas_credito
   uv sync
   ```