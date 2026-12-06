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
        self.usa_imagen = p.get('metodo', 'detected_object') == 'cnn'

    def procesar_imagen(self, img_bgr):
        """Solo con metodo = cnn: detecta al guía en la imagen preparada.
        True si la detección se acepta (confianza >= cnn_umbral y ancho >=
        ancho_min_px); si no, no cambia nada y "visible" caduca por
        antigüedad igual que con detected_object."""
        p = self.p
        res = detectar_guia_cnn(img_bgr, p)
        self.ultimo_cnn = res
        if res['confianza'] < p['cnn_umbral'] or res['w'] * self.ancho < p['ancho_min_px']:
            return False
        self.x = max(-1.0, min(1.0, 2.0 * res['cx'] - 1.0))
        # cnn_escala_tamano (perfil, opcional): corrige en el real un sesgo de
        # escala del tamaño medido en la calibración, sin tocar la red
        self.tamano = max(0.0, min(1.0, res['w'] * self.ancho / p['ancho_ref_px']
                                   * p.get('cnn_escala_tamano', 1.0)))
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
        self.x = 0.0
        self.tamano = 0.0
        self.confianza = 0.0
        self.ultimo_msg = None
