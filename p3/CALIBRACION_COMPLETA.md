# Calibración completa del robot real (P3)

Tardas unos 30–40 minutos. Ve paso a paso y **copia la salida de cada comando** para pegármela al final. Con todo junto ajusto el perfil `perfil_real.json` de una vez.

## Antes de empezar

1. **Carga las baterías**: los dos robots y los dos móviles.
2. **Coloca el móvil del seguidor en el soporte** y apriétalo bien. A partir de aquí **no lo toques**: si se mueve, hay que repetir la calibración.
3. Necesitas un **metro**.
4. Abre dos terminales:
   - **Terminal A (contenedor):** el puente al seguidor. Déjalo en marcha todo el rato.
     ```bash
     ros2 run robobo_ros2 robobo_container --ros-args -p ip:=10.20.29.232 -p modules:="['camera','object_recognition']"
     ```
     Cambia la IP si hoy la app muestra otra.
   - **Terminal B (contenedor, en `/docker-ros/ws/RIA/p3`):** aquí van todos los comandos de calibración.

**Medir «entre centros»:** desde el centro del seguidor (el punto medio entre sus dos ruedas) hasta el centro del guía (igual). Es la distancia que usa el programa.

---

## Paso 1 · Cámara (1 min)

**Para qué:** comprobar que llega imagen y que YOLO detecta al guía.

**Cómo:** el guía, parado y delante del seguidor, a unos 50 cm.
```bash
python3 real/calibrar_real.py --ver --segundos 10
```
**Qué apuntar:** que diga «guía visible» y una distancia `d` parecida a la real.

---

## Paso 2 · Motores (5 min)

**Para qué:** el robot real no gira exactamente lo que se le pide (con la batería cambia). Se corrige con `correccion_w` (giro sobre sí mismo) y `correccion_w_marcha` (giro avanzando).

**Cómo:** el seguidor en el suelo con al menos 1 m libre alrededor. Pon un trozo de cinta en el suelo marcando la dirección hacia la que mira el robot.
```bash
python3 real/calibrar_real.py --motores
```
Hace 3 movimientos y antes de cada uno pide Intro:

| Movimiento | Qué hace | Qué medir | Debería salir |
|---|---|---|---|
| Giro | Gira sobre sí mismo 2 s | **Grados** girados y **hacia qué lado** | ~34° a la izquierda |
| Avance | Avanza recto 3 s | **Centímetros** avanzados | ~30 cm |
| Arco | Avanza girando 4 s | **Grados** girados (cuánto ha cambiado su orientación) | ~70° a la izquierda |

Truco para los grados: marca con cinta la dirección inicial y compara al final con la del robot. 90° es un ángulo recto y 45° la mitad.

**Qué apuntar:** los tres números.

---

## Paso 3 · Distancia al guía (5 min)

**Para qué:** que la distancia que calcula YOLO coincida con la real. Si no, el seguidor va más cerca o más lejos de lo que debe y choca.

**Cómo:** el guía parado, recto y **centrado** delante del seguidor, en una recta. Mide **entre centros** con el metro. Haz las tres distancias:
```bash
python3 real/calibrar_real.py --guia 0.30
```
```bash
python3 real/calibrar_real.py --guia 0.45
```
```bash
python3 real/calibrar_real.py --guia 0.60
```
**Qué apuntar:** la salida completa de las tres.

---

## Paso 4 · Distancia de choque y freno (5 min)

**Para qué:**
- Saber a qué distancia **se tocan** los robots, para que el seguidor frene a tiempo (`suelo_d_freno_m`, ahora 0,37 m).
- Ver a qué distancia la base del guía **sale por abajo de la imagen** (`suelo_borde_px`). Desde ahí ya no se puede medir la distancia y se frena siempre.

**Cómo:**

**4a. Tocándose.** Empuja el seguidor hasta que **toque** al guía por detrás, los dos rectos y centrados.
```bash
python3 real/calibrar_real.py --ver --segundos 8
```
Apunta la `d` que muestra y la distancia **entre centros** con el metro.

**4b. A 5 cm.** Separa el seguidor **5 cm** hacia atrás y repite el mismo comando.

**Qué apuntar:** las dos salidas y las dos medidas del metro. Las imágenes se guardan solas en `capturas/real_calib/` y las miro yo.

**4c. Banda de separación: dónde se para el seguidor.**
La política aprendió en simulación a ir a **0,45 m** del guía (entre centros), aceptando entre 0,33 y 0,65 m. En el real, a qué distancia se queda de verdad depende de la calibración de la distancia y de `suelo_margen_m` (ahora −0,04: la política ve al guía 4 cm más lejos, así que va un poco más cerca). Esta prueba mide dónde se para de verdad.

- El guía **parado**, recto y centrado, en una recta. **Su script no se lanza.**
- El seguidor detrás, en el mismo carril, a **0,80 m** entre centros.
- Lanza un episodio corto (unos 20 s):
  ```bash
  python3 train_p3.py --evaluar --etiqueta c4_ruido --perfil perfiles/perfil_real.json --episodios 1 --pasos-max 80
  ```
- El seguidor avanza y se para detrás del guía. Cuando esté quieto, **mide la distancia entre centros** con el metro.
- Hazlo **2 veces**.

**Qué apuntar:** las dos distancias a las que se paró. Si sale muy lejos de 0,45 m, corrijo `suelo_margen_m`.

---

## Paso 5 · Carril (10–15 min)

**Para qué:** que la posición del robot en el carril que ve la CNN coincida con la real:
- **Sesgo:** con el robot centrado y recto debe dar 0. La cámara del móvil no está en el centro del robot, así que no da 0 sola.
- **Escala:** si el robot está 5 cm a la derecha, la política debe ver 5 cm, no 3 ni 8.

**Dónde:** en una **recta larga**, lejos de las curvas (que no se vea una curva al fondo).

**5a. Centrado y recto, en 3 sitios distintos de las rectas.** Mide con el metro que la distancia a la línea izquierda y a la derecha es la misma, y que el robot está paralelo a las líneas.
```bash
python3 real/calibrar_real.py --carril centrado_recta --desp-cm 0 --ang-grados 0
```
(3 veces, moviendo el robot a otra recta o a otro punto de la misma.)

**5b. Desplazado 5 cm, recto.** Mueve el robot 5 cm de lado sin girarlo:
- A la **derecha**:
  ```bash
  python3 real/calibrar_real.py --carril der5 --desp-cm 5 --ang-grados 0
  ```
- A la **izquierda**:
  ```bash
  python3 real/calibrar_real.py --carril izq5 --desp-cm -5 --ang-grados 0
  ```

**5c. Centrado pero girado unos 15°.** Con el centro del robot en mitad del carril, gíralo (15° es más o menos la sexta parte de un ángulo recto):
- Mirando a la **izquierda**:
  ```bash
  python3 real/calibrar_real.py --carril giro_izq15 --desp-cm 0 --ang-grados 15
  ```
- Mirando a la **derecha**:
  ```bash
  python3 real/calibrar_real.py --carril giro_der15 --desp-cm 0 --ang-grados -15
  ```

**Qué apuntar:** las 7 salidas.

---

## Paso 6 · Guía (2 min)

**Para qué:** que el guía siga bien su carril. Esto va en la **terminal del Mac**, no en el contenedor.

**Cómo:** el guía en su carril, en una recta.
```bash
/opt/anaconda3/bin/python3 /Users/claudiafernandezvilela/robotica/pc-robobo/macOS/docker-ros/ws/RIA/p3/robot_guia/guia_robobo.py --ip 10.20.30.35 --comprobar
```
Si dice que está descentrado:
```bash
/opt/anaconda3/bin/python3 /Users/claudiafernandezvilela/robotica/pc-robobo/macOS/docker-ros/ws/RIA/p3/robot_guia/guia_robobo.py --ip 10.20.30.35 --recentrar
```

---

## Al terminar

Pega en el chat todas las salidas en orden y estas notas:
- **Motores:** giro ___° hacia ___, avance ___ cm, arco ___°.
- **Choque:** tocándose, metro ___ m y `d` ___; a 5 cm, metro ___ m y `d` ___.
- **Separación:** se paró a ___ m y a ___ m.

Con eso ajusto el perfil y te digo qué ha cambiado y por qué.
