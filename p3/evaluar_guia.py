#!/usr/bin/env python3
"""
Práctica 3 — Calibración de la detección del guía en simulación.

Coloca el seguidor detrás del guía, a distancias y giros conocidos, y
guarda la caja de detected_object junto con la verdad del simulador en el
momento de la captura (distancia entre centros y rumbo hacia el guía).
Información privilegiada: solo para calibrar la normalización del perfil,
nunca entra en la observación.

Es la calibración del apartado 3.3 ("colocar el guía a distancias
conocidas, por ejemplo 0,25, 0,35 y 0,50 m"); en el robot real se repite
colocándolos a mano y midiendo con regla.

    python3 evaluar_guia.py --salida datos/evaluacion_guia.csv
    python dibujar_evaluacion_guia.py datos/evaluacion_guia.csv   (en Windows)
"""

import argparse
import csv
import math
import os
import sys
import time

import rclpy
from robobosim.RoboboSim import RoboboSim

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from capturar import Capturador  # noqa: E402
from percepcion_carril import cargar_perfil  # noqa: E402

GUIA = 'PATHFOLLOWROBOBO'


def lista(texto):
    return [float(v) for v in texto.split(',')]


def verdad(sim):
    """(distancia entre centros en m, rumbo hacia el guía en grados, > 0 a
    la derecha del seguidor). El robot mira hacia (sin θ, cos θ) en (x, z),
    como en env.py."""
    g = sim.getObjectLocation(GUIA)
    r = sim.getRobotLocation(0)
    if not g or not r:
        return None, None
    dx = g['position']['x'] - r['position']['x']
    dz = g['position']['z'] - r['position']['z']
    th = math.radians(r['rotation']['y'])
    hx, hz = math.sin(th), math.cos(th)
    rumbo = math.degrees(math.atan2(hz * dx - hx * dz, hx * dx + hz * dz))
    return math.hypot(dx, dz) / 1000.0, rumbo


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--salida', default=os.path.join(DIR, 'datos', 'evaluacion_guia.csv'))
    ap.add_argument('--distancias', default='0.25,0.35,0.5,0.7,0.9', help='m entre centros')
    ap.add_argument('--giros', default='-20,-10,0,10,20',
                    help='grados del seguidor respecto al rumbo del guía')
    ap.add_argument('--repeticiones', type=int, default=2)
    ap.add_argument('--espera', type=float, default=1.5)
    ap.add_argument('--ip', default='host.docker.internal')
    args = ap.parse_args()

    perfil = cargar_perfil(args.perfil)
    rclpy.init()
    nodo = Capturador(perfil)
    nodo.fijar_tilt()
    sim = RoboboSim(args.ip)
    sim.connect()
    time.sleep(1.0)

    poses = [(d, g) for _ in range(args.repeticiones)
             for d in lista(args.distancias) for g in lista(args.giros)]
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    with open(args.salida, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['distancia_pedida_m', 'giro_pedido_grados', 'distancia_m', 'rumbo_grados',
                    'detectado', 'x_px', 'y_px', 'ancho_px', 'alto_px', 'confianza',
                    'etiqueta', 'guia_x_mm', 'guia_z_mm', 'guia_rot_grados'])
        for i, (d, giro) in enumerate(poses):
            g = sim.getObjectLocation(GUIA)
            th_g = math.radians(g['rotation']['y'])
            # Detrás del guía, sobre su rumbo, y girado 'giro' grados
            px = g['position']['x'] - d * 1000.0 * math.sin(th_g)
            pz = g['position']['z'] - d * 1000.0 * math.cos(th_g)
            sim.setRobotLocation(0, {'x': float(px), 'y': 37.0, 'z': float(pz)},
                                 {'x': 0.0, 'y': float(g['rotation']['y'] + giro), 'z': 0.0})
            nodo.det = None
            nodo.girar_spin(args.espera)
            dist, rumbo = verdad(sim)
            m = nodo.det
            fila = ['%.2f' % d, giro,
                    '' if dist is None else '%.3f' % dist,
                    '' if rumbo is None else '%.1f' % rumbo, int(m is not None)]
            fila += ([m.x, m.y, m.width, m.height, '%.3f' % m.confidence, m.label]
                     if m is not None else [''] * 6)
            fila += ['%.0f' % g['position']['x'], '%.0f' % g['position']['z'],
                     '%.1f' % g['rotation']['y']]
            w.writerow(fila)
            f.flush()
            print('[{:2d}/{}] d={:.2f} giro={:+3.0f} -> dist={} rumbo={} det={}'.format(
                i + 1, len(poses), d, giro,
                'NA' if dist is None else '%.2f' % dist,
                'NA' if rumbo is None else '%+.1f' % rumbo,
                'no' if m is None else 'x={} w={} h={} c={:.2f}'.format(
                    m.x, m.width, m.height, m.confidence)), flush=True)
    sim.disconnect()
    nodo.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
