# Representación TF-IDF y extensión de metadatos

Regresión logística, SVM y análisis de la aportación del texto

Proyecto CORDIS · Horizonte 2020 · 11 de diciembre de 2026

# 1. Objetivo y datos

Se estudia la clasificación de resúmenes de proyectos CORDIS en 39 categorías EuroSciVoc de nivel 2, y se realiza un experimento de control sobre seis categorías de nivel 1. Además se desarrolla la extensión «¿Qué aporta el texto?» del apartado 5 del enunciado. Este documento recoge exclusivamente la representación TF-IDF y los experimentos propios; la comparación con Word2Vec y BERT se reserva para un documento conjunto.

| **Partición**        | **Número de proyectos** | **Uso**                              |
|----------------------|-------------------------|--------------------------------------|
| Entrenamiento (70 %) | 22.387                  | Ajuste de preprocesamiento y modelos |
| Validación (15 %)    | 4.797                   | Selección de hiperparámetros         |
| Test (15 %)          | 4.798                   | Evaluación final                     |

# 2. Preprocesamiento y representación TF-IDF

Los textos de la columna summary se convirtieron a minúsculas, se tokenizaron mediante la expresión regular [a-zA-Z]+, se eliminaron stopwords inglesas de NLTK y términos de dos caracteres o menos, y se aplicó SnowballStemmer en inglés. Los tokens resultantes se unieron de nuevo en un documento. No se utilizaron las etiquetas para calcular las características.

| **Parámetro TF-IDF** | **Valor**          |
|----------------------|--------------------|
| min_df               | 5                  |
| max_df               | 0,5                |
| ngram_range          | (1, 1)             |
| sublinear_tf         | True               |
| Ajuste               | Solo entrenamiento |

El vocabulario contiene 13.248 términos. Las matrices resultantes tienen dimensiones 22.387 × 13.248 (train), 4.797 × 13.248 (validación) y 4.798 × 13.248 (test). Para validación y test se usó transform sin recalcular el vocabulario ni los pesos IDF.

# 3. Regresión logística: nivel 2 (39 clases)

Se entrenó una regresión logística multinomial de Scikit-learn y se compararon varios valores de C. El criterio de selección fue el macro-F1 en validación. Se seleccionó C = 5, que obtuvo accuracy = 0,5097 y macro-F1 = 0,3567 en validación.

# 4. SVM lineal: nivel 2 (39 clases)

Se entrenó LinearSVC sobre exactamente las mismas matrices TF-IDF; se evaluaron C = 0,1; 1; 5; 10 mediante el conjunto de validación. C = 1 alcanzó el mejor macro-F1 de validación (0,3565), pese a que C = 0,1 consiguió mayor accuracy.

| **C** | **Accuracy (val.)** | **Macro-F1 (val.)** |
|-------|---------------------|---------------------|
| 0,1   | 0,5189              | 0,3390              |
| 1     | 0,4978              | 0,3565              |
| 5     | 0,4526              | 0,3229              |
| 10    | 0,4349              | 0,3124              |

# 5. Evaluación final en test: TF-IDF

| **Modelo**          | **Accuracy** | **Macro-Prec.** | **Macro-Recall** | **Macro-F1** | **Weighted-F1** |
|---------------------|--------------|-----------------|------------------|--------------|-----------------|
| Regresión logística | 0,5177       | 0,4103          | 0,3282           | 0,3502       | 0,5077          |
| SVM lineal          | 0,5083       | 0,4133          | 0,3360           | 0,3575       | 0,4994          |

La regresión logística obtuvo más aciertos globales, mientras que la SVM lineal presentó una ventaja pequeña de macro-F1. No se interpreta esta diferencia como concluyente sin un análisis pareado. Se conservaron informes por clase, matrices de confusión y predicciones individuales para analizar errores.

| **Modelo**          | **IC 95 % accuracy** | **IC 95 % macro-F1** |
|---------------------|----------------------|----------------------|
| Regresión logística | [0,5038; 0,5321]   | [0,3294; 0,3675]   |
| SVM lineal          | [0,4944; 0,5223]   | [0,3300; 0,3769]   |

![matriz confusion rl](figures/matriz_confusion_rl.png)

*Matriz de confusión normalizada, TF-IDF + regresión logística (39 clases).*

# 6. Experimento de control: nivel 1 (6 clases)

Se mantuvieron las mismas matrices de TF-IDF y particiones y se reagruparon las clases en seis áreas de primer nivel. Con LinearSVC, C = 1 fue elegido por el macro-F1 en validación (0,5985). Esta correspondencia jerárquica utilizada en el notebook debe contrastarse con el archivo oficial SciVocCodes.xlsx antes de la entrega.

| **Métrica**      | **Nivel 2, SVM**   | **Nivel 1, SVM**   |
|------------------|--------------------|--------------------|
| Accuracy         | 0,5083             | 0,6732             |
| Macro-F1         | 0,3575             | 0,6278             |
| Weighted-F1      | 0,4994             | 0,6711             |
| IC 95 % macro-F1 | [0,3300; 0,3769] | [0,6053; 0,6499] |

| **Categoría nivel 1**       | **Soporte** | **F1** |
|-----------------------------|-------------|--------|
| Agricultural sciences       | 97          | 0,450  |
| Engineering and technology  | 994         | 0,640  |
| Humanities                  | 171         | 0,638  |
| Medical and health sciences | 770         | 0,706  |
| Natural sciences            | 1.880       | 0,711  |
| Social sciences             | 886         | 0,622  |

Natural sciences y Medical and health sciences presentan los F1 más altos. Agricultural sciences tiene el rendimiento más bajo y solo 97 proyectos en test, y se confunde especialmente con Natural sciences e ingeniería. Las mejoras de nivel 1 no significan que los F1 macro sean directamente comparables: cambian el número de clases y la dificultad.

![matriz confusion svm l1](figures/matriz_confusion_svm_l1.png)

*Matriz de confusión normalizada, TF-IDF + SVM (6 clases).*

# 7. Extensión: ¿qué aporta el texto?

## 7.1. Diseño del experimento

Se compararon tres configuraciones con las mismas 39 etiquetas y particiones: (A) solo metadatos administrativos, (B) solo texto mediante TF-IDF y (C) combinación TF-IDF + metadatos. En los tres casos se utilizó regresión logística, manteniendo el modelo de TF-IDF previo como referencia.

Los metadatos fueron: totalCost, ecMaxContribution, duración calculada como endDate − startDate en días, número de países distintos extraídos de countryContr y coordinatorCountry. Se descartaron variables temáticas y derivadas de la etiqueta, como topic, topic_title y euroSciVocCode, para evitar fugas de información. Los valores numéricos faltantes se imputaron por mediana y se estandarizaron; el país coordinador se imputó con el valor más frecuente y se codificó mediante one-hot. Todas las transformaciones se ajustaron solo con entrenamiento.

La representación administrativa generó 56 características, que, al concatenarse con las 13.248 de TF-IDF, produjeron una matriz dispersa de 13.304 columnas. La combinación fue una concatenación directa, sin ajuste separado del peso relativo de cada bloque.

## 7.2. Selección de modelos en validación

| **Enfoque**         | **Mejor C** | **Accuracy validación** | **Macro-F1 validación** |
|---------------------|-------------|-------------------------|-------------------------|
| Solo metadatos      | 1           | 0,1324                  | 0,0234                  |
| Solo texto (TF-IDF) | 5           | 0,5097                  | 0,3567                  |
| Texto + metadatos   | 5           | 0,5045                  | 0,3564                  |

La regresión logística combinada se entrenó con solver saga, tol = 1e-3 y max_iter = 500; la referencia de solo texto utilizó el solver predeterminado de Scikit-learn y max_iter = 2000. Esta diferencia de optimización limita ligeramente la comparación estrictamente controlada entre ambos modelos.

## 7.3. Resultados definitivos sobre test

| **Enfoque**         | **Accuracy test** | **Macro-F1 test** | **Weighted-F1 test** |
|---------------------|-------------------|-------------------|----------------------|
| Solo metadatos      | 0,1342            | 0,0234            | 0,0751               |
| Solo texto (TF-IDF) | 0,5177            | 0,3502            | 0,5077               |
| Texto + metadatos   | 0,5108            | 0,3411            | 0,5013               |

![comparacion macro f1 extension](figures/comparacion_macro_f1_extension.png)

*Comparación de macro-F1 en test entre los tres enfoques de la extensión.*

## 7.4. Incertidumbre y discusión

Se emplearon 1.000 remuestreos bootstrap pareados de los mismos 4.798 proyectos de test. La diferencia se definió como macro-F1(combinado) − macro-F1(texto).

| **Resultado**      | **Macro-F1** | **IC 95 %**         |
|--------------------|--------------|---------------------|
| Solo texto         | 0,3502       | [0,3294; 0,3675]  |
| Texto + metadatos  | 0,3411       | [0,3214; 0,3588]  |
| Diferencia pareada | −0,0091      | [−0,0204; 0,0024] |

El texto ofrece un rendimiento notablemente superior al de los metadatos empleados. Añadir estos metadatos no produjo una mejora puntual: el macro-F1 disminuyó 0,0091. Sin embargo, el intervalo de confianza pareado incluye cero, por lo que la diferencia no permite concluir que la combinación sea sistemáticamente peor. Esto no descarta que otras variables, pesos relativos o métodos de fusión puedan ser útiles.

# 8. Conclusiones

TF-IDF permitió obtener clasificadores de referencia sólidos para la clasificación temática en 39 categorías. La SVM lineal mejoró ligeramente el macro-F1 respecto a regresión logística, y el experimento de seis categorías produjo métricas superiores al reducir la granularidad. En la extensión, los resúmenes aportaron mucha más información predictiva que los cinco metadatos seleccionados; la combinación no demostró una mejora estadísticamente concluyente. La interpretación está condicionada por el desbalance, la naturaleza parcialmente multietiqueta del problema y las decisiones de preprocesamiento y optimización.

# 9. Archivos y reproducibilidad

Resultados asociados: CORDIS_TFIDF_RL.zip, CORDIS_TFIDF_SVM.zip, CORDIS_TFIDF_SVM_L1.zip y CORDIS_Extension_Metadatos.zip. Incluyen métricas de test, predicciones, matrices de confusión, intervalos bootstrap y, en el caso de la extensión, validación y gráfica comparativa. Los notebooks y el procedimiento para obtener y generar las particiones deben documentarse para reproducir los experimentos. Los CSV de datos y el archivo original `projects.xlsx` se mantienen fuera del repositorio y se cargan desde rutas locales; los ZIP por sí solos no sustituyen al código.


## Reproducibilidad

Los experimentos de TF-IDF pueden reproducirse utilizando los scripts
de entrenamiento, evaluación y predicción incluidos en esta carpeta.

Las instrucciones para preparar el entorno, instalar las dependencias,
organizar los datos y ejecutar los modelos están disponibles en:

[Instrucciones de reproducción](INSTRUCCIONES.md)

Los experimentos originales también se encuentran en `notebooks/`.

