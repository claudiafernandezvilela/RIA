#!/usr/bin/env python3
"""
Práctica 3 — Detección y redescripción del Robobo guía.

Entrada: los mensajes de smartphone/detected_object (readDetectedObject),
con x, y, width, height en píxeles de la imagen de la cámara, confidence,
label y timestamp; y el bloque "guia" del perfil. Nada del simulador.

El nodo object_recognition del puente publica a 5 Hz SOLO cuando hay una
detección: si el guía no se ve, no llega ningún mensaje. Por eso "no
visible" se decide por la antigüedad de la última detección aceptada.

Salida (redescripción análoga al blob de las P1 y P2):
    visible   1.0 si hay una detección aceptada de antigüedad <= antiguedad_max
    x         posición horizontal del centro del guía, centrada y normalizada
              a [-1, 1] (> 0 = a la derecha del robot)
    tamano    tamaño aparente (ancho de la caja / ancho_ref_px), recortado a
              [0, 1]; crece al acercarse. Se usa el ancho y no la altura:
              en la calibración (evaluar_guia.py, ya retirado; datos/evaluacion_guia.csv) el ancho a una distancia
              dada es el mismo en todas las rectas, mientras que la altura
              que da el simulador depende del rumbo del guía (2-21 px a
              cualquier distancia con el guía a 270°).
    confianza confianza de la última detección aceptada (solo registro)

Cuando el guía deja de verse se conservan la última x (hacia qué lado se
perdió) y el último tamaño (si se perdió por estar muy cerca, la política
sigue "viéndolo" cerca, como obs_memoria de la P2).

Con "metodo": "cnn" en el bloque guia del perfil, en vez de detected_object
se usa la red propia (cnn_guia.py, ONNX con cv2.dnn) sobre la imagen de la
cámara en cada paso (procesar_imagen). La red da x y ancho con la misma
escala que detected_object en el simulador (se entrenó con sus cajas), así
que la observación y la política no cambian.

Tamaño por el suelo (solo robot real, "tamano_por_suelo": true): en las
fotos reales el ancho que da la red casi no cambia con la distancia (0,51 /
0,44 / 0,44 a 0,30 / 0,45 / 0,60 m), pero la fila donde termina el cuerpo
blanco del guía sí (suelo plano y tilt fijo): d = suelo_a / (fila - suelo_f0).
Con esa distancia, el tamaño es el que veía la política en simulación a esa
misma separación (tamano_sim), así que la política no cambia. Si en un paso
no se encuentra el cuerpo blanco, se usa el ancho de la red.

Detecciones descartadas:
    - etiqueta distinta de la del perfil;
    - confianza < confianza_min;
    - cajas más estrechas que ancho_min_px (el detector devuelve cajas de
      pocos píxeles cuando el guía está saliendo por el borde de la imagen).
"""

import os
import time

ANCHO_REF, ALTO_REF = 480, 640      # px: imagen de referencia (la del simulador)
ALMACEN = (144, 192)                # px (ancho, alto): paso intermedio, igual que en cnn_guia.py
_REDES = {}


# Tamaño del guía que veía la política en simulación (CNN del guía v2,
# eval/c4_cnn3, guía centrado |x| < 0,3), mediana por tramos de separación
SIM_D = [0.325, 0.375, 0.425, 0.475, 0.525, 0.575]
SIM_TAM = [0.845, 0.738, 0.673, 0.622, 0.575, 0.536]
SIM_K = 0.29        # tamaño · separación (m), para fuera de la tabla


def tamano_sim(d):
    """Separación entre centros (m) -> tamaño que daba la CNN en simulación."""
    import numpy as np
    if SIM_D[0] <= d <= SIM_D[-1]:
        return float(np.interp(d, SIM_D, SIM_TAM))
    return min(1.0, SIM_K / max(d, 1e-3))


def fila_base_guia(img_bgr, cx, p):
    """Fila (px de la imagen preparada) donde termina por abajo el cuerpo
    blanco del guía. En una banda de columnas alrededor de cx (fracción del
    ancho) se marcan las filas con al menos suelo_px_min píxeles blancos
    (poco saturados y brillantes); se agrupan en bloques de filas seguidas
    (huecos de hasta suelo_hueco_max filas) y se toma el final del bloque más
    alto en filas (el cuerpo; las líneas del carril cruzan la banda en
    diagonal y dan pocas filas o pocos píxeles). None si no hay bloque."""
    import cv2
    import numpy as np
    alto, ancho = img_bgr.shape[:2]
    semi = int(p.get('suelo_semibanda_px', 40))
    y0 = int(p.get('suelo_y_min', 150))
    c = int(round(cx * ancho))
    banda = img_bgr[y0:, max(0, c - semi):min(ancho, c + semi)]
    if banda.size == 0:
        return None
    hsv = cv2.cvtColor(banda, cv2.COLOR_BGR2HSV)
    m = (hsv[:, :, 2] >= p.get('suelo_v_min', 170)) & (hsv[:, :, 1] <= p.get('suelo_s_max', 60))
    filas = np.where(m.sum(1) >= p.get('suelo_px_min', 20))[0]
    if filas.size == 0:
        return None
    cortes = np.where(np.diff(filas) > p.get('suelo_hueco_max', 8))[0]
    bloques = np.split(filas, cortes + 1)
    b = max(bloques, key=lambda f: f[-1] - f[0])
    if b[-1] - b[0] < p.get('suelo_alto_min', 20):
        return None
    return int(y0 + b[-1])


# ===================================================================== CNN
def entrada_guia(img_bgr, p):
    """Imagen preparada (preparar_imagen) -> tensor (1, 3, alto, ancho) RGB
    en [0, 1]. Es la MISMA cadena que en el entrenamiento (cnn_guia.py):
    480x640 -> ALMACEN (INTER_AREA) -> cnn_entrada (bilineal)."""
    import cv2
    import numpy as np
    if img_bgr.shape[:2] != (ALTO_REF, ANCHO_REF):
        img_bgr = cv2.resize(img_bgr, (ANCHO_REF, ALTO_REF), interpolation=cv2.INTER_AREA)
    img = cv2.resize(img_bgr, ALMACEN, interpolation=cv2.INTER_AREA)
    an, al = p['cnn_entrada']
    img = cv2.resize(img, (an, al), interpolation=cv2.INTER_LINEAR)
    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def decodificar_guia(salida):
    """Salida de la red (3 x columnas: calor, desfase, ancho, ya con
    sigmoide) -> dict con confianza (calor máximo), cx y w (fracción del
    ancho de la imagen, cx = 0 borde izquierdo) y el calor por columna."""
    import numpy as np
    o = np.asarray(salida, dtype=np.float32).reshape(3, -1)
    calor, desfase, ancho = o
    j = int(np.argmax(calor))
    n = calor.size
    return {'confianza': float(calor[j]), 'cx': float((j + desfase[j]) / n),
            'w': float(ancho[j]), 'calor': calor}


def detectar_guia_cnn(img_bgr, p):
    import cv2
    ruta = p['cnn_modelo']
    if not os.path.isabs(ruta):
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), ruta)
    if ruta not in _REDES:
        _REDES[ruta] = cv2.dnn.readNetFromONNX(ruta)
    red = _REDES[ruta]
    red.setInput(entrada_guia(img_bgr, p))
    return decodificar_guia(red.forward('guia'))


YOLO_IMGSZ = 320


def detectar_guia_yolo(img_bgr, p):
    """Detector YOLO11n (cnn/yolo_guia.py, ONNX con cv2.dnn) sobre la imagen
    preparada (480x640). Mismo preprocesado que Ultralytics: letterbox a
    YOLO_IMGSZ (escala y relleno gris 114 centrado), RGB en [0, 1]. Salida
    (1, 5, N): cx, cy, w, h (px de la entrada) y confianza de la clase guía.
    Devuelve la mejor caja: confianza, cx y w (fracción del ancho), y1 (borde
    inferior en px de la imagen: la base del guía en el suelo)."""
    import cv2
    import numpy as np
    ruta = p.get('yolo_modelo', 'modelos/yolo_guia.onnx')
    if not os.path.isabs(ruta):
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), ruta)
    if ruta not in _REDES:
        _REDES[ruta] = cv2.dnn.readNetFromONNX(ruta)
    red = _REDES[ruta]
    alto, ancho = img_bgr.shape[:2]
    n = YOLO_IMGSZ
    r = min(n / alto, n / ancho)
    na, nh = int(round(ancho * r)), int(round(alto * r))
    px, py = (n - na) / 2.0, (n - nh) / 2.0
    lienzo = np.full((n, n, 3), 114, np.uint8)
    x0, y0 = int(round(px - 0.1)), int(round(py - 0.1))
    lienzo[y0:y0 + nh, x0:x0 + na] = cv2.resize(img_bgr, (na, nh), interpolation=cv2.INTER_LINEAR)
    blob = lienzo[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    red.setInput(np.ascontiguousarray(blob))
    o = np.asarray(red.forward()).reshape(5, -1)
    k = int(np.argmax(o[4]))
    cx, cy, w, h, conf = (float(v) for v in o[:, k])
    cx_img = (cx - x0) / r
    return {'confianza': conf, 'cx': cx_img / ancho, 'w': (w / r) / ancho,
            'y1': min(float(alto - 1), (cy + h / 2.0 - y0) / r),
            'y0': max(0.0, (cy - h / 2.0 - y0) / r)}


class PercepcionGuia:
    def __init__(self, p, ancho_imagen):
        """p: bloque "guia" del perfil; ancho_imagen en px."""
        self.p = p
        self.ancho = float(ancho_imagen)
        self.t_ultima = None        # s (reloj del PC) de la última aceptada
        self.x = 0.0
        self.tamano = 0.0
        self.confianza = 0.0
        self.ultimo_msg = None      # para registro
        self.ultimo_cnn = None      # para registro (metodo cnn)
        self.ultima_fila = None     # para registro (tamano_por_suelo)
        self.ultima_dist = None
        self.vel_alejarse = 0.0     # m/s a la que se aleja el guía (filtrada)
        self.t_dist = None
        self.metodo = p.get('metodo', 'detected_object')
        self.usa_imagen = self.metodo in ('cnn', 'yolo')

    def margen(self):
        """suelo_margen_m, más suelo_margen_lado_m (negativo) cuando el guía
        está a un lado de la imagen (|x| >= lado_x_min, entrando en una
        curva): la política lo cree más lejos y no se queda atrás justo
        cuando se le puede escapar por el borde. En recta no cambia nada."""
        p = self.p
        m = p.get('suelo_margen_m', 0.0)
        extra = p.get('suelo_margen_lado_m', 0.0)
        if extra:
            x0 = p.get('lado_x_min', 0.3)
            f = min(1.0, max(0.0, (abs(self.x) - x0) / max(1e-3, 0.6 - x0)))
            # lado_d_min (10/12): solo con el guía lejos. Cerca y a un lado
            # (seguidor por dentro de la curva) el margen le hacía ver al guía
            # lejos (0,38 m -> 0,54) y lo adelantaba. Crece de 0 en
            # lado_d_min a todo en lado_d_min + 0,10 m (distancia real)
            dmin = p.get('lado_d_min')
            if dmin is not None:
                d = self.ultima_dist if self.ultima_dist is not None else 0.0
                f *= min(1.0, max(0.0, (d - dmin) / 0.10))
            m += extra * f
        return m

    def anticipo(self, d_prev):
        """anticipo_s (10/12, opcional): cuando el guía arranca, la política
        esperaba ~1 s (hasta tenerlo a ~0,5 m) antes de acelerar y se quedaba
        atrás. Se suma a la distancia que ve la política la velocidad a la que
        se aleja el guía (filtrada) por anticipo_s segundos, solo si se aleja,
        con un tope de anticipo_max_m. Sin la clave, 0."""
        p = self.p
        ts = p.get('anticipo_s')
        ahora = time.time()
        if not ts or d_prev is None or self.t_dist is None:
            self.vel_alejarse = 0.0
            self.t_dist = ahora
            return 0.0
        dt = max(1e-3, ahora - self.t_dist)
        self.t_dist = ahora
        vel = (self.ultima_dist - d_prev) / dt
        a = p.get('anticipo_filtro', 0.5)
        self.vel_alejarse = a * vel + (1 - a) * self.vel_alejarse
        return min(p.get('anticipo_max_m', 0.15), ts * max(0.0, self.vel_alejarse))

    def suelo_af0(self):
        """(suelo_a, suelo_f0) del método: con yolo, yolo_suelo_a/_f0
        (borde inferior de la caja); si no, suelo_a/_f0 (cuerpo blanco)."""
        p = self.p
        if self.metodo == 'yolo':
            return p['yolo_suelo_a'], p['yolo_suelo_f0']
        return p['suelo_a'], p['suelo_f0']

    def procesar_imagen(self, img_bgr):
        """Solo con metodo = cnn o yolo: detecta al guía en la imagen preparada.
        True si la detección se acepta (confianza >= cnn_umbral y ancho >=
        ancho_min_px); si no, no cambia nada y "visible" caduca por
        antigüedad igual que con detected_object."""
        p = self.p
        if self.metodo == 'yolo':
            res = detectar_guia_yolo(img_bgr, p)
            umbral = p.get('yolo_umbral', 0.5)
        else:
            res = detectar_guia_cnn(img_bgr, p)
            umbral = p['cnn_umbral']
        self.ultimo_cnn = res
        if res['confianza'] < umbral or res['w'] * self.ancho < p['ancho_min_px']:
            return False
        # cnn_sesgo_x (perfil, opcional): x que da la red con el guía centrado
        # delante (cámara descentrada en el móvil); se resta
        cx = res['cx']
        # yolo_ancho_d (10/12, opcional): con el guía cortado por el borde
        # lateral de la imagen (56 % de las detecciones en curva), el centro
        # de la caja es el de la parte visible y la x se queda corta (~0,12):
        # la política lo cree más centrado y gira de menos. Con la distancia
        # por el borde inferior se sabe el ancho que debería tener
        # (ancho·d ≈ yolo_ancho_d) y se recoloca el centro desde el lado visible
        k = p.get('yolo_ancho_d')
        if k and self.metodo == 'yolo' and res.get('y1') is not None:
            h = img_bgr.shape[0]
            sa, sf0 = self.suelo_af0()
            if res['y1'] < h - p.get('suelo_borde_px', 6) and res['y1'] > sf0 + 1:
                w_exp = min(1.0, k / (sa / (res['y1'] - sf0)))
                x0, x1 = cx - res['w'] / 2, cx + res['w'] / 2
                if w_exp > res['w']:
                    if x0 <= 0.01 < x1 < 0.99:
                        cx = x1 - w_exp / 2
                    elif x1 >= 0.99 and x0 > 0.01:
                        cx = x0 + w_exp / 2
        self.x = max(-1.0, min(1.0, 2.0 * cx - 1.0 - p.get('cnn_sesgo_x', 0.0)))
        # cnn_escala_tamano (perfil, opcional): corrige en el real un sesgo de
        # escala del tamaño medido en la calibración, sin tocar la red
        self.tamano = max(0.0, min(1.0, res['w'] * self.ancho / p['ancho_ref_px']
                                   * p.get('cnn_escala_tamano', 1.0)))
        d_prev = self.ultima_dist
        # tras perder al guía un rato, la última distancia ya no vale
        if self.t_ultima is None or time.time() - self.t_ultima > p['antiguedad_max']:
            d_prev = None
        self.ultima_fila = self.ultima_dist = None
        if p.get('tamano_por_suelo'):
            # con YOLO, la base es el borde inferior de su caja (suelo_a y
            # suelo_f0 calibrados para ese borde); con la CNN propia, la
            # búsqueda del cuerpo blanco
            fila = (int(round(res['y1'])) if self.metodo == 'yolo'
                    else fila_base_guia(img_bgr, res['cx'], p))
            self.ultima_fila = fila
            sa, sf0 = self.suelo_af0()
            if fila is not None and fila > sf0 + 1:
                self.ultima_dist = sa / (fila - sf0)
                # Con el guía muy cerca, la parte blanca más alta de la banda
                # puede ser la pegatina/soporte del móvil y no la base: la
                # distancia "salta" hacia lejos y el seguidor acelera contra
                # él. Alejarse de golpe no es físico: se limita lo que puede
                # crecer la distancia entre imágenes (acercarse, libre)
                salto = p.get('suelo_salto_max_m', None)
                if salto is not None and d_prev is not None:
                    self.ultima_dist = min(self.ultima_dist, d_prev + salto)
                # suelo_margen_m: la política "ve" al guía esa distancia más
                # cerca de lo que está, para que se pare y siga más lejos
                d_pol = self.ultima_dist - self.margen() + self.anticipo(d_prev)
                self.tamano = max(0.0, min(1.0, tamano_sim(d_pol)))
            # Si el cuerpo del guía llega al borde inferior de la imagen, su
            # base real queda fuera y la distancia medida (~0,28 m) es solo
            # un tope: el guía está encima, tamaño 1 para que frene
            if fila is not None and fila >= img_bgr.shape[0] - p.get('suelo_borde_px', 6):
                self.tamano = 1.0
            # suelo_d_freno_m: por debajo de esta distancia REAL, tamaño 1
            # pase lo que pase con suelo_margen_m (que, negativo, hace que
            # la política crea al guía más lejos de lo que está)
            if (self.ultima_dist is not None and p.get('suelo_d_freno_m')
                    and self.ultima_dist <= p['suelo_d_freno_m']):
                self.tamano = 1.0
            # Sin base fiable en esta imagen: se mantiene la última distancia
            # (si no, ultima_dist quedaría vacía y el límite de salto se
            # perdería justo cuando más falta hace)
            if self.ultima_dist is None and d_prev is not None:
                self.ultima_dist = d_prev
                d_pol = d_prev - self.margen()
                self.tamano = max(0.0, min(1.0, tamano_sim(d_pol)))
                if p.get('suelo_d_freno_m') and d_prev <= p['suelo_d_freno_m']:
                    self.tamano = 1.0
        self.confianza = res['confianza']
        self.t_ultima = time.time()
        return True

    def aceptar(self, msg):
        """Comprueba un mensaje DetectedObject; True si se acepta."""
        p = self.p
        if self.usa_imagen:
            return False
        if p.get('etiqueta') and msg.label != p['etiqueta']:
            return False
        if msg.confidence < p['confianza_min'] or msg.width < p['ancho_min_px']:
            return False
        x = float(msg.x)
        # La caja viene en coordenadas de la imagen tal como la entrega la
        # cámara; si la imagen llega volteada, se voltea también la x
        if p.get('espejo_horizontal', False):
            x = self.ancho - x
        self.x = max(-1.0, min(1.0, (x - self.ancho / 2.0) / (self.ancho / 2.0)))
        self.tamano = max(0.0, min(1.0, float(msg.width) / p['ancho_ref_px']))
        self.confianza = float(msg.confidence)
        self.t_ultima = time.time()
        self.ultimo_msg = msg
        return True

    def observacion(self, t=None):
        """(visible, x, tamano) para la observación de la política."""
        t = time.time() if t is None else t
        visible = (self.t_ultima is not None
                   and t - self.t_ultima <= self.p['antiguedad_max'])
        return (1.0 if visible else 0.0), self.x, self.tamano

    def reiniciar(self):
        self.t_ultima = None
        self.ultima_dist = None
        self.vel_alejarse = 0.0
        self.t_dist = None
        self.x = 0.0
        self.tamano = 0.0
        self.confianza = 0.0
        self.ultimo_msg = None
