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
              en la calibración (evaluar_guia.py) el ancho a una distancia
              dada es el mismo en todas las rectas, mientras que la altura
              que da el simulador depende del rumbo del guía (2-21 px a
              cualquier distancia con el guía a 270°).
    confianza confianza de la última detección aceptada (solo registro)

Cuando el guía deja de verse se conservan la última x (hacia qué lado se
perdió) y el último tamaño (si se perdió por estar muy cerca, la política
sigue "viéndolo" cerca, como obs_memoria de la P2).

Detecciones descartadas:
    - etiqueta distinta de la del perfil;
    - confianza < confianza_min;
    - cajas más estrechas que ancho_min_px (el detector devuelve cajas de
      pocos píxeles cuando el guía está saliendo por el borde de la imagen).
"""

import time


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

    def aceptar(self, msg):
        """Comprueba un mensaje DetectedObject; True si se acepta."""
        p = self.p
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
