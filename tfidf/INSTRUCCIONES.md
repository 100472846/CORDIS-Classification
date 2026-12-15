# Reproducibilidad de TF-IDF (CORDIS)

Estos scripts reproducen la preparación de características y vuelven a entrenar los modelos con los hiperparámetros finales, sin necesidad de Colab o Google Drive. No sustituyen al README académico `tfidf/README.md` ni a los notebooks. **No se han ejecutado sobre los CSV originales, que no vienen incluidos.**

## Preparación

Instalar Python 3.11 y abrir una terminal desde la raíz del repositorio. Colocar estos cinco archivos en `tfidf/`, al lado del README: `common.py`, `train.py`, `evaluate.py`, `predict.py`, `requirements.txt`.

Crear un entorno virtual (Windows):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r tfidf/requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r tfidf/requirements.txt
```

## Datos

Crear una carpeta **local, no publicada**, `data/` en la raíz del repositorio con `train.csv`, `validation.csv`, `test.csv` originales del proyecto. Los tres archivos deben preservar las mismas filas y particiones usadas en los notebooks.

Columnas mínimas para todo el experimento: `projectID`, `summary`, `label_l2_code`, `totalCost`, `ecMaxContribution`, `startDate`, `endDate`, `countryContr`, `coordinatorCountry`.

**IMPORTANTE**: El código para generar las tres particiones a partir del fichero fuente debe estar documentado y disponible en el repositorio; estos scripts no generan las particiones. La taxonomía de nivel 1 es la reutilizada del notebook; conviene verificarla contra el fichero oficial SciVocCodes.xlsx.

Antes del entrenamiento, descargar las stopwords de NLTK (requiere acceso a Internet una vez):

```bash
python -c "import nltk; nltk.download('stopwords')"
```

## Entrenar, evaluar y predecir

Comandos desde la raíz del repositorio:

```bash
python tfidf/train.py --data-dir data --model all --output-dir tfidf/models
python tfidf/evaluate.py --data-dir data --models-dir tfidf/models --output-dir tfidf/results/reproduced
python tfidf/predict.py --model rl --models-dir tfidf/models --input data/test.csv --output tfidf/results/reproduced/predicciones_rl.csv
```

Para entrenamiento más rápido, hacer primero:

```bash
python tfidf/train.py --data-dir data --model rl --output-dir tfidf/models
python tfidf/evaluate.py --data-dir data --models-dir tfidf/models --model rl --output-dir tfidf/results/reproduced
```

Los modelos `.joblib` se generan localmente. No es imprescindible subirlos a GitHub si se entrega el código para reconstruirlos. Para evitar subir los modelos, añadir `/tfidf/models/` a `.gitignore`.

**Nota metodológica:** `train.py` usa los hiperparámetros finales seleccionados antes con el conjunto de validación; no reejecuta la búsqueda por rejilla ni el bootstrap. Los resultados reproducidos pueden variar ligeramente si cambia la versión de librerías. El modelo combinado usa el solver SAGA como en la última ejecución; comprobar sus avisos de convergencia.

## Comprobación mínima

1. Ejecutar el entrenamiento y evaluación de `rl` en un entorno limpio.
2. Verificar que se generaron `tfidf/models/rl.joblib` y `tfidf/results/reproduced/rl/predicciones_test.csv`.
3. Comparar accuracy y macro-F1 con el README (`0.5177` y `0.3502` para RL en test) y comprobar el vocabulario de 13.248 términos. Si no coinciden, revisar la procedencia y orden de las particiones.
4. Ejecutar SVM L2, SVM L1, metadatos y combinado y comparar sus métricas con el README.
