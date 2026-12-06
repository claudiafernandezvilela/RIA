# Práctica 3 · Seguir al Robobo guía con percepción del carril y del guía

SAC (Stable-Baselines3). La observación sale solo de la cámara:
- **CNN de carril**: validez, desplazamiento, ángulo y curvatura.
- **CNN propia del guía**: visible, x, tamaño y variación del tamaño.
- **Acción anterior**.

La información privilegiada del simulador solo se usa para la recompensa,
el fin de episodio, las métricas y las etiquetas de las CNN.

Todos los comandos se lanzan **desde `p3/`**: los de ROS, dentro del
contenedor; los de las CNN y el análisis, en el Mac.

## Estructura

| Carpeta / fichero | Qué es |
|---|---|
| `train_p3.py` | Entrenar (`--entrenar`, `--continuar --desde`), evaluar (`--evaluar`, `--sufijo`), comprobar el entorno. Simulación y real: solo cambia `--perfil` |
| `env_p3.py` | Entorno Gymnasium (observación, acción, recompensa, fin de episodio) |
| `percepcion_carril.py`, `percepcion_guia.py` | Percepción usada por el entorno (CNN con `cv2.dnn`, filtro del carril) |
| `ruido.py` | Ruido de simulación (*domain randomization*), bloque `ruido` del perfil |
| `perfiles/` | `perfil_sim.json` (simulación, con el que se entrenó c4_cnn3), `perfil_sim_ruido.json` (entrenamiento de c4_ruido), `perfil_eval_*.json` (evaluación con ruido fijo) y `perfil_real.json` (robot real). El perfil exacto de cada modelo está en `modelos/p3_sac_<etiqueta>.json` |
| `real/` | Robot real: `calibrar_real.py` (cámara, motores, escala del guía, carril) y `teleop.py` |
| `cnn/` | CNN de carril y del guía: datasets (`dataset_carril.py`), etiquetado (`etiquetar_guia.py`), entrenamiento y exportación a ONNX (`cnn_carril.py`, `cnn_guia.py`) |
| `captura_sim/` | Captura de datos en RoboboSim: datasets de las CNN, curvas, recorrido del guía, `sim_info.py` |
| `analisis/` | Tablas (`tabla_resultados.py`) y figuras de la memoria |
| `modelos/` | Políticas `p3_sac_<etiqueta>.zip` (+ `.json` con el perfil de entrenamiento) y CNN `.onnx` |
| `eval/<etiqueta>[_sufijo]/` | Evaluaciones: `episodios.csv` y un CSV por paso de cada episodio (`_real` = robot real) |
| `evaluacion/` | Tablas para la memoria (`tabla_sim.md`, `tabla_robustez.md`) |
| `logs/` | Monitores de entrenamiento (una fila por episodio) |
| `figuras/`, `datos/`, `registros/` | Figuras de la memoria, CSV pequeños (recorrido, calibraciones) y registros de las CNN |
| `capturas/`, `datos_cnn/` | Imágenes y datasets (no se suben a git; se regeneran con `captura_sim/` y `cnn/`) |
| `GUIA_ROBOT_REAL.md` | Pasos para el robot real |

## Modelos

| Etiqueta | Qué es |
|---|---|
| `c4_s1` | Carril con visión clásica, guía con `detected_object` |
| `c4_cnn` | Carril con CNN |
| `c4_cnn2_cero` | Guía con la CNN propia v1 y recompensa `k_buscar` (desde cero) |
| `c4_cnn3` | Guía con la CNN v2 (ancho según la distancia). 5/5 en simulación |
| **`c4_ruido`** | `c4_cnn3` afinado con ruido. **Principal para el real**; `c4_cnn3` de reserva |

Los modelos `.zip` están en `.gitignore`. Los finales se suben con
`git add -f`.

## Comandos habituales

Puente (simulación):
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=host.docker.internal -p modules:="['camera','object_recognition','sim']"
```
Evaluar en simulación:
```bash
python3 train_p3.py --evaluar --etiqueta c4_ruido --perfil perfiles/perfil_sim.json --episodios 5
```
Tablas de la memoria:
```bash
python3 analisis/tabla_resultados.py
```
Robot real: ver `GUIA_ROBOT_REAL.md`.
