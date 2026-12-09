#!/usr/bin/env python3
"""
Práctica 3 — Respuesta de la política a observaciones fijas (sin robot).

Con el guía centrado y el carril centrado, barre el tamaño del guía y la
velocidad anterior (obs_v_ant) y muestra la v y la w que pide la política.
Sirve para ver si, parada mucho rato (v_ant = -1), le cuesta arrancar.

Dentro del contenedor (necesita stable-baselines3), desde p3/:
    python3 analisis/probar_politica.py --etiqueta c4_ruido
"""
import argparse
import os

import numpy as np
from stable_baselines3 import SAC

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/

ap = argparse.ArgumentParser()
ap.add_argument('--etiqueta', default='c4_ruido')
ap.add_argument('--v-max', type=float, default=0.20)
ap.add_argument('--v-min', type=float, default=-0.05)
a = ap.parse_args()
m = SAC.load(os.path.join(DIR, 'modelos', 'p3_sac_{}.zip'.format(a.etiqueta)), device='cpu')
V_ANT = [-1.0, -0.5, 0.0, 0.5]
print('modelo', a.etiqueta, '| v (m/s) pedida según tamaño (filas) y v_ant (columnas)')
print('tam   dist~  ' + '  '.join('v_ant={:+.1f}'.format(v) for v in V_ANT))
for tam in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90):
    fila = []
    for va in V_ANT:
        obs = np.array([1.0, 0.0, tam, 0.0, 0.95, 0.0, 0.0, -0.2, va, 0.0], np.float32)
        acc, _ = m.predict(obs, deterministic=True)
        v = max(0.0, a.v_min + (acc[0] + 1) * 0.5 * (a.v_max - a.v_min))
        fila.append('{:+.2f}->{:.2f}'.format(acc[0], v))
    print('{:.2f}  {:.2f}m  '.format(tam, 0.29 / tam) + '  '.join(fila))

# Respuesta al carril: guía centrado a ~0,48 m (tam 0,60), v_ant 0. Para
# volver al centro, con desplazamiento > 0 (robot a la derecha) debería
# girar a la izquierda (w > 0), y con ángulo > 0 (carril hacia la derecha),
# a la derecha (w < 0).
print()
print('w (acción, -1..1) según desplazamiento (filas) y ángulo (columnas); guía centrado, tam 0,60')
ANG = [-0.3, -0.1, 0.0, 0.1, 0.3]
print('desp   ' + '  '.join('ang={:+.1f}'.format(x) for x in ANG))
for desp in (-0.6, -0.3, 0.0, 0.3, 0.6):
    fila = []
    for ang in ANG:
        obs = np.array([1.0, 0.0, 0.60, 0.0, 0.95, desp, ang, -0.2, 0.0, 0.0], np.float32)
        acc, _ = m.predict(obs, deterministic=True)
        fila.append('{:+.2f}   '.format(acc[1]))
    print('{:+.1f}   '.format(desp) + '  '.join(fila))
print()
print('w según la x del guía (guía a 0,48 m, carril centrado):')
print('  ' + '  '.join('x={:+.1f}:{:+.2f}'.format(x, m.predict(np.array(
    [1.0, x, 0.60, 0.0, 0.95, 0.0, 0.0, -0.2, 0.0, 0.0], np.float32), deterministic=True)[0][1])
    for x in (-0.6, -0.3, 0.0, 0.3, 0.6)))
