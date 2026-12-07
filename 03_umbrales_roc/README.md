# Comparación de curvas ROC y AUC según el umbral de decisión

## Descripción de lo que hace el programa

En este cuaderno entreno una regresión logística sobre un dataset sintético de clasificación binaria (`concedida` / `no concedida`) para comparar cómo cambian las métricas al modificar el umbral de decisión:

- Primero evalúo el modelo con su umbral por defecto (`0.500`).
- Después calculo un umbral óptimo (`0.636`) usando `TunedThresholdClassifierCV` con validación cruzada y una función de coste que penaliza el doble los falsos positivos (`2 * fp + fn`).
- Por último, represento las curvas ROC y el valor AUC (`0.9006`) de ambos modelos, marcando en la gráfica el punto exacto de cada umbral para ver el equilibrio entre falsas alarmas (`FPR`) y sensibilidad (`TPR`).

## Guía de instalación paso a paso

1. Clona el repositorio y entra en la carpeta del proyecto:

```bash
git clone [https://github.com/carlosOvies-dev/Sistemas_Aprendizaje_Automatico.git](https://github.com/carlosOvies-dev/Sistemas_Aprendizaje_Automatico.git)
cd Sistemas_Aprendizaje_Automatico/03_umbrales_roc
```

2. Crea y activa un entorno virtual con Python 3.12:

```bash
# Con uv:
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# O con Python normal:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Abre `umbrales_roc.ipynb` en VS Code (o Jupyter), selecciona el kernel del entorno `.venv` y ejecuta todas las celdas.