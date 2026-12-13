# Práctica 3 · Seguir al Robobo guía con percepción del carril y del guía

Política **SAC** (Stable-Baselines3), configuración **C4**. La observación sale solo de la cámara del Robobo:

- **Carril** (CNN propia): validez, desplazamiento, ángulo y curvatura.
- **Guía**: visible, posición horizontal, tamaño aparente y su variación.
  - En simulación, con una CNN propia.
  - En el robot real, con un YOLO11n propio, cuya distancia se calcula por el borde inferior de la caja.
- **Acción anterior** (v, w).

La información privilegiada del simulador solo se usa para la recompensa, el fin de episodio, las métricas y las etiquetas de los datasets.

**Política final: `c4_ruido`.** Es `c4_cnn3` (entrenada desde cero con `perfil_sim.json`) afinada con aleatorización de dominio (bloque `ruido`; el perfil exacto del afinado queda guardado en `modelos/p3_sac_c4_ruido.json`). La misma política se usa en simulación y en el robot real; para cambiar de entorno solo cambia `--perfil`.

Todos los comandos se lanzan **desde `p3/`**: los de ROS, dentro del contenedor, y los de las CNN y el análisis, en el propio ordenador.

## Estructura

| Carpeta / fichero | Qué es |
|---|---|
| `train_p3.py` | Entrenar (`--entrenar`, `--continuar --desde`), evaluar (`--evaluar`, `--sufijo`) y comprobar el entorno |
| `env_p3.py` | Entorno Gymnasium: observación, acción, recompensa, fin de episodio y corrección de actuadores del real |
| `percepcion_carril.py`, `percepcion_guia.py` | Percepción del carril y del guía (CNN/YOLO con `cv2.dnn`, filtros, distancia al guía, validez) |
| `ruido.py` | Aleatorización de dominio en simulación (bloque `ruido` del perfil) |
| `perfiles/` | Perfiles externos, con unidades en `_unidades` (ver tabla siguiente) |
| `modelos/` | Política final y modelos perceptivos (ver tabla siguiente) |
| `logs/` | Registros de entrenamiento. Política (una fila por episodio): `monitor_c4_cnn3` (fase 1) y `monitor_c4_ruido` (afinado). CNN: evolución del entrenamiento (`cnn_*_entrenamiento.csv`, `cnn_carril_v2.log`) y predicciones de prueba (`cnn_carril_prueba.csv`). Los del YOLO están en `modelos/yolo_guia/` |
| `eval/` | Evaluaciones de `c4_ruido`: `episodios.csv` (una fila por vuelta) y un CSV por paso de cada vuelta. `c4_ruido`: simulación; `pruebas_robustez/`: simulación con una perturbación (`c4_ruido_tam080`, `_tam125`, `_actuadores` y `_ruido`); `c4_ruido_real`: robot real, 36 vueltas en el resumen y el detalle por paso de 5 (`vuelta_<fecha>_<hora>_<pasos>pasos.csv`; del resto no se conserva, porque cada evaluación sobrescribía la anterior); `c4_ruido_carril_v2`: simulación con la CNN del carril del robot real (`perfil_sim_carril_v2.json`). Para comparar, la política de la primera fase: `c4_cnn3` (simulación, 5 vueltas y detalle por paso de 3) y `pruebas_robustez/c4_cnn3_tam125` (guía un 25 % más grande). Las tablas resumen (`tabla_sim`, `tabla_robustez`, en .md y .csv) las genera `analisis/tabla_resultados.py` |
| `calibrar_real.py` | Calibración en el robot real: cámara, motores, distancia al guía y carril |
| `datos/recorrido_guia.csv` | Recorrido del guía en el simulador: línea central del carril para la recompensa y las salidas de carril. **Necesario** para entrenar y evaluar en simulación (`captura_sim/grabar_recorrido_guia.py`) |
| `datos/vueltas_real.csv` | Todas las vueltas en el robot real en orden (las de `eval/c4_ruido_real/episodios.csv` y las cortadas a mano, que no tienen fila de resumen). Las cortadas a mano se reconstruyeron cruzando `episodios.csv` con las carpetas de imágenes (mismo número de pasos y duración) |
| `datos/calibracion_real/` | Medidas de la calibración en el robot real (cámara, distancia al guía, carril), generadas con `calibrar_real.py`; `medidas_10dic.csv` son las tomadas a mano con el metro |
| `cnn/` | Datasets, etiquetado y entrenamiento de la CNN del carril, la CNN del guía y el YOLO del guía, con exportación a ONNX |
| `captura_sim/` | Captura de datos en RoboboSim (datasets de las CNN, curvas, recorrido del guía) |
| `analisis/` | `tabla_resultados.py` (tablas a partir de `eval/`), `dibujar_entrenamiento.py` y `dibujar_reality_gap.py` (figuras) |
| `figuras/` | Figuras de la memoria: `cnn_carril_prueba.png` (CNN del carril v2 frente a la visión clásica en imágenes de prueba de simulación, la genera `cnn/cnn_carril.py --figura` con `logs/cnn_carril_prueba.csv`), `entrenamiento.png` (`analisis/dibujar_entrenamiento.py`, a partir de `logs/`) y `reality_gap.png` (`analisis/dibujar_reality_gap.py`, a partir de `eval/c4_ruido/`, `datos/vueltas_real.csv` y `datos/calibracion_real/`). Las curvas del YOLO están en `modelos/yolo_guia/` |

### Perfiles

| Perfil | Uso |
|---|---|
| `perfil_sim.json` | Simulación: CNN del guía y CNN del carril; entrenamiento de `c4_cnn3` y evaluación |
| `perfil_sim_carril_v2.json` | Simulación con la CNN del carril v2 (la del robot real); solo para evaluar |
| `perfil_real.json` | Robot real: YOLO del guía, CNN del carril v2, calibración y correcciones |

### Modelos

| Fichero | Qué es | Dónde se usa |
|---|---|---|
| `p3_sac_c4_ruido.zip` / `.json` | Política final SAC y perfil con el que se afinó (`perfil_sim.json` + bloque `ruido`) | Simulación y real |
| `cnn_carril.onnx` (`.pt`, `.json`) | CNN del carril (regresión y segmentación) | Simulación |
| `cnn_carril_v2.onnx` (`.pt`, `.json`) | La misma CNN reentrenada añadiendo imágenes de la cámara del robot (esas imágenes solo enseñan la segmentación; la regresión se aprende en simulación) | Real |
| `cnn_guia.onnx` (`.pt`, `.json`) | CNN propia del guía | Simulación |
| `yolo_guia.onnx` y `yolo_guia/` | YOLO11n propio del guía, con métricas y curvas del entrenamiento | Real |

Los `.zip` están en `.gitignore`; el final se sube con `git add -f`.

## Comandos

Puente con el simulador:
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=host.docker.internal -p modules:="['camera','object_recognition','sim']"
```
Puente con el robot real:
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=IP_DEL_MOVIL -p modules:="['camera','object_recognition']"
```

Entrenar la política final (dos fases):
```bash
python3 train_p3.py --entrenar --pasos 40000 --semilla 1 --etiqueta c4_cnn3 --perfil perfiles/perfil_sim.json
```
```bash
python3 train_p3.py --entrenar --continuar --desde c4_cnn3 --etiqueta c4_ruido --perfil modelos/p3_sac_c4_ruido.json --pasos 15000
```

Evaluar en simulación:
```bash
python3 train_p3.py --evaluar --etiqueta c4_ruido --perfil perfiles/perfil_sim.json --episodios 5
```
Con la CNN del carril del robot real (resultado en `eval/c4_ruido_carril_v2/`):
```bash
python3 train_p3.py --evaluar --etiqueta c4_ruido --perfil perfiles/perfil_sim_carril_v2.json --episodios 5 --sufijo carril_v2
```

Las evaluaciones de robustez (`eval/pruebas_robustez/c4_ruido_tam080`, `_tam125`, `_actuadores`, `_ruido`) son `perfil_sim.json` más un bloque `ruido` (`ruido.py`) con valores fijos. Para repetir una, se añade el bloque a una copia del perfil y se evalúa con `--sufijo` (el resultado sale en `eval/c4_ruido_<sufijo>/`; para que entre en la tabla hay que moverlo a `eval/pruebas_robustez/`):

| Evaluación | Bloque `ruido` |
|---|---|
| `tam080` | `{"escala_tamano": 0.8, "semilla": 0}` |
| `tam125` | `{"escala_tamano": 1.25, "semilla": 0}` |
| `actuadores` | `{"ganancia_v": 0.8, "ganancia_w": 0.8, "p_retraso": 1.0, "semilla": 0}` |
| `ruido` | `{"sigma_x": 0.03, "sigma_tamano": 0.03, "p_perdida_guia": 0.05, "sigma_carril": 0.07, "p_perdida_carril": 0.05, "semilla": 0}` |

Evaluar en el robot real (antes, calibrar con `calibrar_real.py`):
```bash
python3 train_p3.py --evaluar --etiqueta c4_ruido --perfil perfiles/perfil_real.json --episodios 3 --pasos-max 400
```

Tablas y figuras de resultados (en el Mac):
```bash
python3 analisis/tabla_resultados.py
```
```bash
python3 analisis/dibujar_entrenamiento.py
```
```bash
python3 analisis/dibujar_reality_gap.py
```

Los datasets de imágenes (`capturas/`, `datos_cnn/`) no se incluyen por tamaño; se regeneran con `captura_sim/` y `cnn/`.
