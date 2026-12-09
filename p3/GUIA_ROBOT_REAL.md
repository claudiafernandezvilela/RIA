# P3 · Paso al robot real (c4_ruido; c4_cnn3 de reserva)

Política principal: `modelos/p3_sac_c4_ruido.zip` (c4_cnn3 afinado con ruido;
ver `evaluacion/tabla_robustez.md`). Reserva: `modelos/p3_sac_c4_cnn3.zip`.
Se elige con `--etiqueta`; el perfil es el mismo. Perfil: `perfiles/perfil_real.json`,
que es `perfil_sim.json` sin el bloque `entrenamiento`. Lo único que
cambia entre simulación y real es el perfil.

## Antes de ir (en casa)

1. Commit y push de todo (ver el README para la estructura): `perfil_real.json`,
   `real/`, `train_p3.py`, `percepcion_carril.py`, `analisis/`,
   `evaluacion/`, `eval/c4_cnn3/`. Los modelos (`cnn_carril.onnx`,
   `cnn_guia.onnx`, `p3_sac_c4_cnn3.zip`) ya están en git; falta subir
   `p3_sac_c4_ruido.zip` y `.json`.
2. Comprobar que el contenedor arranca y que `python3 train_p3.py --comprobar`
   funciona con el simulador (por si algo se rompió).
3. Llevar: cinta métrica, cinta adhesiva para marcar 0,30 / 0,45 / 0,60 m,
   móvil para grabar la demo y el Mac cargado.

## En el aula (en este orden)

### 1. Conexión
- El móvil del Robobo y el Mac, en la misma wifi. Apuntar la IP que da la app.
- Puente en el contenedor, con la IP del móvil (sin el módulo `sim`):

```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=IP_DEL_MOVIL -p modules:="['camera','object_recognition']"
```

- `ros2 topic hz /robobo/robot_0/smartphone/camera/image_raw` debe dar
  ≥ 5 Hz. Si no llega imagen, activar la cámara o el streaming en la app.

### 2. Cámara (`real/calibrar_real.py --ver`)
```bash
python3 real/calibrar_real.py --ver
```
- Mirar el tamaño y la orientación de la imagen que llega. Si no es
  480x640, se recorta y se escala sola. Si llega **apaisada**, avisar:
  hay que girarla.
- **Espejo:** poner un objeto a la izquierda del robot. En
  `capturas/real_calib/ver_*.png` tiene que salir a la izquierda. Si sale a
  la derecha, cambiar `camara.espejo_horizontal` (ahora `true`, copiado del
  simulador). **Esto es lo más importante**: con el espejo mal, el guía y
  el carril salen al revés y la política gira hacia el lado contrario.
- **Tilt 105:** el carril debe verse en la mitad de abajo y el guía a media
  altura, como en el simulador.

### 3. Motores (`real/calibrar_real.py --motores`)
- Con w > 0 tiene que girar a la izquierda. Si no, poner `politica.signo_w = -1`.
- Con 0,10 m/s durante 3 s debería avanzar unos 0,30 m. Apuntar lo que avance.

### 4. Tamaño del guía (`real/calibrar_real.py --guia D`)
Con el guía parado y centrado delante, medir a 0,30, 0,45 y 0,60 m
**entre centros**:
```bash
python3 real/calibrar_real.py --guia 0.30
```
```bash
python3 real/calibrar_real.py --guia 0.45
```
```bash
python3 real/calibrar_real.py --guia 0.60
```
El script propone `guia.cnn_escala_tamano`; ponerla en `perfil_real.json`
y repetir 0,45 para comprobar que el tamaño se acerca a ~0,62. Es probable
que salga distinta de 1: en las fotos reales, el ancho que da la red es
0,59 veces el de la caja etiquetada, y la escala del simulador no tiene por
qué coincidir con la real.

Con la cámara descentrada, el guía centrado no da x = 0. El script propone
`guia.cnn_sesgo_x`: usa el de 0,45 m (la distancia a la que va la
política) y ponlo en `perfil_real.json`. Es un efecto pequeño comparado con
el del carril.

**Tamaño por el suelo (medido el 7/12):** en el real, el ancho que da la red
casi no cambia con la distancia (0,51 / 0,44 / 0,44 a 0,30 / 0,45 / 0,60 m),
así que ninguna escala lo arregla. Con `guia.tamano_por_suelo` el tamaño sale
de la fila donde termina el cuerpo blanco del guía (suelo plano y tilt fijo):
d = `suelo_a` / (fila − `suelo_f0`), y se pasa al tamaño que veía la política
en simulación a esa distancia. `--guia D` imprime la fila y el ajuste
(`capturas/real_calib/guia_suelo.csv`) y la distancia estimada con el
perfil actual; `--ver` muestra `d≈`. Si se cambia el tilt o el móvil de
soporte, hay que repetirlo.

Sin el guía delante, `--ver` debe dar `vis=0`. Si salen falsos positivos,
subir `guia.cnn_umbral` (0,5 → 0,6/0,7).

### 5. Carril (`real/calibrar_real.py --carril ETIQUETA`)
```bash
python3 real/calibrar_real.py --carril centrado
```
```bash
python3 real/calibrar_real.py --carril der5cm
```
```bash
python3 real/calibrar_real.py --carril izq5cm
```
- Centrado: desplazamiento y ángulo cerca de 0, validez > 0,5.
- **Cámara descentrada en el móvil**: en el simulador la cámara va en el
  centro del robot. Si en el móvil está a un lado, con el robot centrado el
  desplazamiento no da 0, y la política centraría la cámara en vez del robot.
  Con `--carril centrado` el script propone `carril.cnn_sesgo_desplazamiento`.
  Ponlo en `perfil_real.json` y repite `--carril centrado`: tiene que dar ~0.
  El ángulo no cambia por esto.
- A la derecha y a la izquierda, signos opuestos. Si la magnitud es muy
  distinta de la del simulador, ajustar `carril.cnn_escala`.

### 6. Apuntar todo
Rellenar `_calibracion` en `perfil_real.json` con lo medido.

### 7. Prueba con la política
Primero con el guía parado, y la mano preparada:
```bash
python3 train_p3.py --evaluar --etiqueta c4_ruido --perfil perfiles/perfil_real.json --episodios 1 --pasos-max 100
```
Después, episodios completos con el guía en marcha:
```bash
python3 train_p3.py --evaluar --etiqueta c4_ruido --perfil perfiles/perfil_real.json --episodios 5
```
Si c4_ruido oscila mucho girando (en simulación corrige más el volante que
c4_cnn3) o se queda lejos y pierde al guía, probar c4_cnn3 con el mismo
comando cambiando la etiqueta (resultados en `eval/c4_cnn3_real/`).
- Antes de cada episodio pide colocar los robots y pulsar Intro.
- **Ctrl+C durante un episodio** para el robot y lo guarda como
  `intervencion`. Usarlo si toca al guía o se sale del carril. **Ctrl+C**
  mientras espera Intro sale del programa.
- Resultados en `eval/c4_ruido_real/`. En el real no hay separación ni
  distancia al carril (no hay información privilegiada): las métricas son
  la duración, las intervenciones, el % de carril válido y de guía visible,
  y el vídeo.
- **Grabar en vídeo** todos los episodios. Para la memoria hace falta
  anotar a mano los contactos y las salidas de carril.

## Si algo va mal

| Síntoma | Qué tocar |
|---|---|
| Gira hacia el lado contrario del guía o del carril | `camara.espejo_horizontal` (paso 2) o `politica.signo_w` (paso 3) |
| Se acerca demasiado o se queda lejos | `guia.cnn_escala_tamano`: más alta → se queda más lejos |
| Pierde al guía o detecta cosas que no son el guía | `guia.cnn_umbral`; revisar las imágenes de `--ver` |
| Carril con validez baja | Luz del aula; tilt; `carril.validez_min` |
| Va a tirones o muy rápido | `politica.v_max` 0,20 → 0,15 (cambia algo la dinámica respecto al entrenamiento) |
| Va siempre pegado a una línea del carril | `carril.cnn_sesgo_desplazamiento` (cámara descentrada, paso 5) |
| Se para solo | Parada operativa: 2 s sin carril y sin guía (`seguridad.tiempo_max_sin_carril`) |
