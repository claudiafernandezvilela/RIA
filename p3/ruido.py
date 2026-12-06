"""
Práctica 3 — Ruido y perturbaciones en simulación para reducir el reality
gap (domain randomization). Lo usa env_p3.py si el perfil tiene el bloque
"ruido"; sin el bloque no cambia nada. NUNCA va en perfil_real.json.

No se toca la imagen (las CNN ya se entrenaron con fotos reales y aumentos
de color, brillo, recorte y zoom): se perturba lo que no se puede calibrar
del todo, la salida de la percepción y los actuadores.

Claves del bloque (todas opcionales). Las "por episodio" aceptan un número
(valor fijo, para evaluar) o [mínimo, máximo] (uniforme en cada episodio,
para entrenar):

  Por episodio
    escala_tamano     multiplica el tamaño del guía (error de calibración de
                      cnn_escala_tamano en el real)
    ganancia_v        multiplica la v publicada (motores reales)
    ganancia_w        multiplica la w publicada
  Por paso
    sigma_x           desviación del ruido gaussiano en la x del guía
    sigma_tamano      ídem en el tamaño del guía (relativo: tamaño·(1 + N(0, σ)))
    p_perdida_guia    probabilidad de que el guía no se vea en un paso
    sigma_carril      desviación del ruido en desplazamiento y ángulo del carril
                      (salida de la CNN, antes del filtro)
    p_perdida_carril  probabilidad de que el carril salga no válido en un paso
    p_retraso         probabilidad de que en un paso se publique la orden del
                      paso anterior en vez de la nueva (latencia de la wifi);
                      1 = siempre un paso de retraso
  semilla             semilla del generador (por defecto, aleatoria)
"""

import numpy as np


class Ruido:
    def __init__(self, p):
        self.p = p or {}
        self.activo = bool(self.p)
        self.rng = np.random.default_rng(self.p.get('semilla'))
        self.orden_anterior = (0.0, 0.0)
        self.nuevo_episodio()

    def _por_episodio(self, clave):
        v = self.p.get(clave, 1.0)
        if isinstance(v, (list, tuple)):
            return float(self.rng.uniform(v[0], v[1]))
        return float(v)

    def nuevo_episodio(self):
        self.escala_tamano = self._por_episodio('escala_tamano')
        self.ganancia_v = self._por_episodio('ganancia_v')
        self.ganancia_w = self._por_episodio('ganancia_w')
        self.orden_anterior = (0.0, 0.0)

    def resumen(self):
        return 'escala_tamano={:.2f} ganancia_v={:.2f} ganancia_w={:.2f}'.format(
            self.escala_tamano, self.ganancia_v, self.ganancia_w)

    def guia(self, visible, x, tam):
        """(visible, x, tam) de la percepción -> perturbados. Sin ver al guía,
        x y tamaño son el último valor visto (igual que PercepcionGuia)."""
        if not self.activo:
            return visible, x, tam
        p, r = self.p, self.rng
        if visible:
            x = float(np.clip(x + r.normal(0.0, p.get('sigma_x', 0.0)), -1.0, 1.0))
            tam = tam * self.escala_tamano * (1.0 + r.normal(0.0, p.get('sigma_tamano', 0.0)))
            tam = float(np.clip(tam, 0.0, 1.0))
            if r.random() < p.get('p_perdida_guia', 0.0):
                visible = 0.0
        return visible, x, tam

    def carril(self, carril):
        """Diccionario de detectar_carril -> copia perturbada (antes del filtro)."""
        if not self.activo or not carril['valido']:
            return carril
        p, r = self.p, self.rng
        c = dict(carril)
        if r.random() < p.get('p_perdida_carril', 0.0):
            c['valido'], c['validez'] = 0.0, 0.0
            return c
        s = p.get('sigma_carril', 0.0)
        for k in ('desplazamiento', 'angulo'):
            c[k] = float(np.clip(c[k] + r.normal(0.0, s), -1.0, 1.0))
        return c

    def orden(self, v, w):
        """(v, w) que se van a publicar -> con ganancias y, a veces, la del paso anterior."""
        if not self.activo:
            return v, w
        nueva = (v * self.ganancia_v, w * self.ganancia_w)
        if self.rng.random() < self.p.get('p_retraso', 0.0):
            sale = self.orden_anterior
        else:
            sale = nueva
        self.orden_anterior = nueva
        return sale
