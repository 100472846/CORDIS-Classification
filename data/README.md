# Dataset CORDIS

El proyecto utiliza resúmenes de proyectos europeos del programa Horizon 2020, clasificados mediante la taxonomía EuroSciVoc.

Los archivos CSV no se incluyen en el repositorio. Para ejecutar los experimentos, deben generarse mediante el procedimiento común de preparación y particionado del dataset.

## Archivos necesarios

| Archivo | Proyectos | Finalidad |
|---|---:|---|
| `train.csv` | 22.387 | Entrenamiento |
| `validation.csv` | 4.797 | Validación y selección de modelos |
| `test.csv` | 4.798 | Evaluación final |
| **Total** | **31.982** | |

Los archivos deben colocarse en esta carpeta.

Para los experimentos Word2Vec se requieren las columnas `summary` y `label_l2`. La correspondencia entre las categorías L2 y L1 se encuentra en `word2vec/results/jerarquia_EuroSciVoc.csv`.

Las particiones originales deben conservarse para reproducir los resultados publicados. Los archivos CSV están excluidos del control de versiones mediante `.gitignore`.