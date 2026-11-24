#!/usr/bin/env python3
"""
Práctica 3 — Evaluación del detector de carril contra la verdad del
simulador (calibración de la percepción en simulación).

Coloca el seguidor con setRobotLocation en puntos de las rectas del
recorrido del guía, con desplazamientos laterales y giros conocidos, y
guarda para cada pose la verdad (lateral en m, giro en grados respecto al
carril) y la salida del detector. Información privilegiada: solo para
evaluar, nunca entra en la observación de la política.

    python3 evaluar_carril.py --salida datos/evaluacion_carril.csv

Después, en Windows (el matplotlib del contenedor no funciona):
    python dibujar_evaluacion_carril.py datos/evaluacion_carril.csv
"""

import argparse
import csv
import os
import sys
import time

import rclpy
from robobosim.RoboboSim import RoboboSim

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from capturar import Capturador  # noqa: E402
from percepcion_carril import cargar_perfil, detectar_carril  # noqa: E402
from probar_carril_recorrido import leer_recorrido, pose_en  # noqa: E402


def lista(texto):
    return [float(v) for v in texto.split(',')]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--recorrido', default=os.path.join(DIR, 'datos', 'recorrido_guia.csv'))
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--salida', default=os.path.join(DIR, 'datos', 'evaluacion_carril.csv'))
    # Mitad de cada recta del anillo (m recorridos desde el inicio del guía)
    ap.add_argument('--s', default='0.6,3.8,7.0,10.3')
    ap.add_argument('--laterales', default='-0.08,-0.04,0,0.04,0.08', help='m, > 0 derecha')
    ap.add_argument('--giros', default='-20,-10,0,10,20', help='grados, > 0 derecha')
    ap.add_argument('--espera', type=float, default=1.5, help='s tras colocar el robot')
    ap.add_argument('--ip', default='host.docker.internal')
    args = ap.parse_args()

    perfil = cargar_perfil(args.perfil)
    p = perfil['carril']
    x, z, s = leer_recorrido(args.recorrido)

    rclpy.init()
    nodo = Capturador(perfil)
    nodo.fijar_tilt()
    sim = RoboboSim(args.ip)
    sim.connect()
    time.sleep(1.0)

    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    poses = [(sm, lat, giro) for sm in lista(args.s)
             for lat in lista(args.laterales) for giro in lista(args.giros)]
    with open(args.salida, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['s_m', 'lateral_m', 'giro_grados', 'x_mm', 'z_mm', 'rumbo_grados',
                    'colocado', 'guia_visible', 'valido', 'validez', 'desplazamiento',
                    'angulo', 'curvatura', 'filas'])
        for i, (sm, lat, giro) in enumerate(poses):
            px, pz, th = pose_en(x, z, s, sm * 1000.0, lat * 1000.0, giro)
            sim.setRobotLocation(0, {'x': px, 'y': 37.0, 'z': pz},
                                 {'x': 0.0, 'y': th, 'z': 0.0})
            nodo.det = None
            nodo.girar_spin(args.espera)
            real = sim.getRobotLocation(0)
            colocado = int(real is not None and
                           abs(real['position']['x'] - px) < 50 and
                           abs(real['position']['z'] - pz) < 50)
            r = detectar_carril(nodo.img, p)
            w.writerow(['%.2f' % sm, lat, giro, '%.0f' % px, '%.0f' % pz, '%.1f' % th,
                        colocado, int(nodo.det is not None), int(r['valido']),
                        '%.3f' % r['validez'], '%.3f' % r['desplazamiento'],
                        '%.3f' % r['angulo'], '%.3f' % r['curvatura'], len(r['puntos'])])
            f.flush()
            print('[{:3d}/{}] s={:.1f} lat={:+.2f} giro={:+3.0f}  valido={:.0f} '
                  'desp={:+.2f} ang={:+.2f}{}'.format(
                      i + 1, len(poses), sm, lat, giro, r['valido'],
                      r['desplazamiento'], r['angulo'],
                      '' if colocado else '  [NO COLOCADO]'), flush=True)
    sim.disconnect()
    nodo.destroy_node()
    rclpy.shutdown()
    print('guardado en', args.salida)


if __name__ == '__main__':
    main()
