# Trabajo Final de Grado Q2 2526 FIB-UPC

#### Autor: Sambhav Mayani Harlani
#### Director: Carlos Andújar Gran
#### Curso: Q2 2526 FIB-UPC

**Nota:** Es imprescindible leerse previamente la memoria del trabajo y de la documentación del repositorio de partida ([padel_analytics](https://github.com/Joao-M-Silva/padel_analytics?tab=readme-ov-file), disponible también en la carpeta de `Documentación_repo_incial`) para comprender este proyecto. 

Para instalar las librerias necesarias para el proyecto, ejecutar:

```bash
pip install -r TFG_requirements.txt
```

### Archivos importantes:

- **`Análisis_Datos_Fem.ipynb`** y **`Análisis_Datos.ipynb`** son los notebooks con todo el análisis de los datos de entrenamiento y parte de la transformación de estos
    - `dataMascFrame.ods/dataFemFrame.csv` y `diagnostico_ventanas/_fem.csv` son archivos generados por este mismo notebooks, útiles para que bloques de código no sean dependientes de la ejecución de los previos.
    - `Prueba_Data_Sin_Zurdo.ipynb` es una variante del notebook que genera los datos sin jugadores zurdos

- **`Entrenamiento_Modelos.ipynb`** es el notebook con todas las pruebas respecto al entrenamiento y la propia elaboración del modelo final

- **`*.pkl`** y **`*joblib`** son los modelos
    - `PruebaInferencia.*` y `PruebaInferencia_larga.*` son archivos relativos a la prueba y visualización de la inferencia del modelo

- **`./Interfaz`** contiene la interfaz final que integra el programa ejecutable en su conjunto

Para ejecutar el programa ejecutar: 

```bash
python Interfaz/app.py
```