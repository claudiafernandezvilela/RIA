#!/usr/bin/env python3
"""
Práctica 3 — Captura del conjunto de datos de simulación para la CNN del
guía (cnn_guia.py).

Coloca el seguidor con setRobotLocation detrás del guía, en poses ALEATORIAS
(distancia, desplazamiento lateral y giro), y guarda la imagen ya preparada
(preparar_imagen) junto con la detección que da detected_object en ese
momento. La etiqueta de la red es esa detección: así la red aprende a dar
x y tamaño con la MISMA escala que la percepción con la que se entrenó la
política SAC, y se puede cambiar de detector sin reentrenarla.

Con probabilidad --frac-fuera el giro es grande (el guía queda fuera de la
imagen o en el borde): son los ejemplos de "no visible".

La distancia y el rumbo reales al guía (getObjectLocation, información
privilegiada) solo se guardan para analizar los errores; no son etiqueta.

Se puede interrumpir y continuar (añade a verdad_guia.csv). El guía puede
estar parado o en marcha: la pose se toma justo antes de colocar al seguidor.

En el contenedor, con RoboboSim abierto EN PRIMER PLANO y el puente lanzado:
    python3 captura_sim/capturar_dataset_guia.py --n 2500 --tilts 100,105,110
(unas 1-1,5 imágenes por segundo: 2500 imágenes ≈ 30-40 min)
"""

import argparse
import csv
import math
import os
import sys
import time

import cv2
import numpy as np
from rosidl_runtime_py.utilities import get_message

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
sys.path.insert(0, DIR)
from env_p3 import RoboboSeguirP3Env, _esperar_tipo  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--salida', default=os.path.join(DIR, 'capturas', 'dataset_guia_sim'))
    ap.add_argument('--n', type=int, default=2500)
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--dist-min', type=float, default=0.22, help='m entre centros')
    ap.add_argument('--dist-max', type=float, default=1.3, help='m entre centros')
    ap.add_argument('--lateral-max', type=float, default=0.15, help='m')
    ap.add_argument('--giro-max', type=float, default=30.0, help='grados')
    ap.add_argument('--frac-fuera', type=float, default=0.15)
    ap.add_argument('--tilts', default=None, help='p. ej. 100,105,110 (por defecto el del perfil)')
    ap.add_argument('--espera', type=float, default=0.9, help='s tras colocar el robot')
    args = ap.parse_args()

    env = RoboboSeguirP3Env(args.perfil)
    pe, pg = env.pe, env.pg
    ancho = float(env.pc['ancho'])
    espejo = bool(pg.get('espejo_horizontal', False))

    # Segunda suscripción a detected_object, SIN los filtros de PercepcionGuia
    # (etiqueta, confianza, ancho mínimo): se guarda todo y se decide luego
    dets = []
    tipo = _esperar_tipo(env.nodo, pg['topico']) or 'robobo_ros2_interfaces/msg/DetectedObject'
    env.nodo.create_subscription(get_message(tipo), pg['topico'],
                                 lambda m: dets.append((time.time(), m)), 10)

    tilts = ([float(t) for t in args.tilts.split(',')] if args.tilts
             else [float(env.pc['tilt'])])
    os.makedirs(args.salida, exist_ok=True)
    ruta_csv = os.path.join(args.salida, 'verdad_guia.csv')
    hechas = 0
    if os.path.exists(ruta_csv):
        with open(ruta_csv) as f:
            hechas = sum(1 for _ in csv.DictReader(f))
        print('Continuando desde la imagen', hechas)

    rng = np.random.default_rng(args.semilla)
    poses = []
    for k in range(args.n):
        fuera = rng.random() < args.frac_fuera
        d = rng.uniform(args.dist_min, args.dist_max)
        lat = rng.uniform(-1, 1) * args.lateral_max
        giro = (rng.choice([-1, 1]) * rng.uniform(35, 150) if fuera
                else rng.uniform(-1, 1) * args.giro_max)
        poses.append((tilts[k * len(tilts) // args.n], d, lat, giro, int(fuera)))

    t0 = time.time()
    tilt_actual = None
    try:
        with open(ruta_csv, 'a', newline='') as f:
            w = csv.writer(f)
            if hechas == 0:
                w.writerow(['imagen', 'tilt', 'd_pedida_m', 'lateral_m', 'giro_grados', 'fuera',
                            'dist_m', 'rumbo_grados', 'detectado', 'x_px', 'y_px', 'ancho_px',
                            'alto_px', 'confianza', 'etiqueta', 'n_det', 'cx', 'w'])
            for k in range(hechas, args.n):
                tilt, d, lat, giro, fuera = poses[k]
                if tilt != tilt_actual:
                    env.pc['tilt'] = tilt
                    env._fijar_tilt()
                    tilt_actual = tilt
                g = env._sim.getObjectLocation(pe['guia_objeto'])
                if not g:
                    print('   no se encuentra el guía: se salta')
                    continue
                th = math.radians(g['rotation']['y'])
                hx, hz = math.sin(th), math.cos(th)          # hacia donde mira el guía
                px = g['position']['x'] - d * 1000.0 * hx + lat * 1000.0 * hz
                pz = g['position']['z'] - d * 1000.0 * hz - lat * 1000.0 * hx
                env._detener()
                env._sim.setRobotLocation(0, {'x': float(px), 'y': 37.0, 'z': float(pz)},
                                          {'x': 0.0, 'y': float(g['rotation']['y'] + giro),
                                           'z': 0.0})
                t = time.time()
                env._spin(args.espera)
                if not env._esperar_imagen(t + 0.4):
                    print('   sin imagen nueva: se salta')
                    continue
                img = env._imagen()
                t_img = env._t_img
                # verdad (solo análisis): distancia y rumbo hacia el guía (> 0 derecha)
                g2, r = env._sim.getObjectLocation(pe['guia_objeto']), env._sim.getRobotLocation(0)
                dist = rumbo = float('nan')
                if g2 and r:
                    dx = g2['position']['x'] - r['position']['x']
                    dz = g2['position']['z'] - r['position']['z']
                    tr = math.radians(r['rotation']['y'])
                    ux, uz = math.sin(tr), math.cos(tr)
                    dist = math.hypot(dx, dz) / 1000.0
                    rumbo = math.degrees(math.atan2(uz * dx - ux * dz, ux * dx + uz * dz))
                # detección: la última llegada entre t+0,4 s y la imagen (+0,25 s)
                ventana = [m for tt, m in dets if t + 0.4 <= tt <= t_img + 0.25]
                del dets[:]
                m = ventana[-1] if ventana else None
                if m is not None:
                    x = ancho - float(m.x) if espejo else float(m.x)
                    cx, wn = x / ancho, float(m.width) / ancho
                    det = [1, m.x, m.y, m.width, m.height, '%.3f' % m.confidence, m.label]
                else:
                    cx = wn = float('nan')
                    det = [0, '', '', '', '', '', '']
                nombre = 'img_{:05d}.png'.format(k)
                cv2.imwrite(os.path.join(args.salida, nombre), img)
                w.writerow([nombre, tilt, '%.3f' % d, '%.3f' % lat, '%.1f' % giro, fuera,
                            '%.3f' % dist, '%.1f' % rumbo] + det
                           + [len(ventana), '%.4f' % cx, '%.4f' % wn])
                f.flush()
                if k % 25 == 0:
                    vel = (k + 1 - hechas) / max(time.time() - t0, 1e-6)
                    print('[{:5d}/{}] tilt={:.0f} d={:.2f} lat={:+.2f} giro={:+4.0f} -> {}  ({:.1f} img/s)'.format(
                        k + 1, args.n, tilt, d, lat, giro,
                        'no' if m is None else 'x={} w={} c={:.2f}'.format(m.x, m.width, m.confidence),
                        vel), flush=True)
    finally:
        env.close()
    print('Guardado en', args.salida)


if __name__ == '__main__':
    main()
