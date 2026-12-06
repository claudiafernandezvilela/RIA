#!/usr/bin/env python3
"""
Práctica 3 — Captura del conjunto de datos de simulación para la CNN del
carril (cnn_carril.py).

Coloca el seguidor con setRobotLocation en poses ALEATORIAS del anillo
exterior (más en las curvas, que es donde falla la visión clásica), con
desplazamiento lateral y giro respecto al carril, y guarda la imagen ya
preparada (preparar_imagen) y la pose leída del simulador. Las etiquetas
(desplazamiento, ángulo, curvatura, validez) se calculan después, fuera de
línea, con dataset_carril.py a partir de esa pose y del recorrido del guía.
Es información privilegiada del simulador: solo se usa para ENTRENAR la red;
en ejecución la red solo ve la imagen.

Muestreo de cada pose
  - s (m recorridos desde el inicio del recorrido): con probabilidad
    --frac-curva en un tramo de curva y si no en uno recto.
  - Pose normal: lateral uniforme en ±--lateral-max m y giro en ±--giro-max
    grados (> 0 derecha).
  - Con probabilidad --frac-extremo, pose extrema (lateral hasta
    ±--lateral-extremo, giro hasta ±--giro-extremo): enseñan a la red cuándo
    el carril NO es fiable (validez baja).
  - --tilts: varios tilt de la cámara (p. ej. 100,105,110) para que la red no
    dependa de un tilt exacto (en el real puede no coincidir).

Se puede interrumpir y continuar: con un verdad.csv existente en --salida se
añaden imágenes a partir de la última.

En el contenedor, con RoboboSim abierto EN PRIMER PLANO y el puente lanzado:
    python3 captura_sim/capturar_dataset_carril.py --n 3000 --salida capturas/dataset_sim
(unas 2-3 imágenes por segundo: 3000 imágenes ≈ 20-30 min)
"""

import argparse
import csv
import math
import os
import sys
import time

import cv2
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
sys.path.insert(0, DIR)
from capturar_curvas import pose_en, recorrido  # noqa: E402
from env_p3 import RoboboSeguirP3Env  # noqa: E402

CURVATURA_CURVA = 0.6     # 1/m: a partir de aquí un tramo cuenta como curva


def tramos_de_curva(p, s):
    """Máscara (cada 1 cm del recorrido) de los puntos que están en curva o a
    menos de 30 cm de una (para tener también las entradas y salidas)."""
    ss = np.arange(0.0, s[-1], 10.0)
    x, z = np.interp(ss, s, p[:, 0]), np.interp(ss, s, p[:, 1])
    th = np.unwrap(np.arctan2(np.gradient(x), np.gradient(z)))
    k = np.abs(np.roll(th, -20) - np.roll(th, 20)) / 0.4          # 1/m en 40 cm
    curva = k > CURVATURA_CURVA
    curva = np.convolve(curva, np.ones(61), 'same') > 0           # ±30 cm
    return ss, curva


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--salida', default=os.path.join(DIR, 'capturas', 'dataset_sim'))
    ap.add_argument('--n', type=int, default=3000, help='imágenes en total')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--frac-curva', type=float, default=0.6)
    ap.add_argument('--lateral-max', type=float, default=0.15, help='m')
    ap.add_argument('--giro-max', type=float, default=35.0, help='grados')
    ap.add_argument('--frac-extremo', type=float, default=0.15)
    ap.add_argument('--lateral-extremo', type=float, default=0.35, help='m')
    ap.add_argument('--giro-extremo', type=float, default=80.0, help='grados')
    ap.add_argument('--tilts', default=None,
                    help='tilts a usar, p. ej. 100,105,110 (por defecto el del perfil)')
    ap.add_argument('--espera', type=float, default=0.7, help='s tras colocar el robot')
    args = ap.parse_args()

    env = RoboboSeguirP3Env(args.perfil)
    p, s = recorrido(os.path.join(DIR, env.pe['recorrido']))
    ss, curva = tramos_de_curva(p, s)
    s_curva, s_recta = ss[curva], ss[~curva]
    print('Recorrido {:.2f} m: {:.0f} % en curva'.format(s[-1] / 1000.0, 100 * curva.mean()))
    tilts = ([float(t) for t in args.tilts.split(',')] if args.tilts
             else [float(env.pc['tilt'])])

    os.makedirs(args.salida, exist_ok=True)
    ruta_csv = os.path.join(args.salida, 'verdad.csv')
    hechas = 0
    if os.path.exists(ruta_csv):
        with open(ruta_csv) as f:
            hechas = sum(1 for _ in csv.DictReader(f))
        print('Continuando desde la imagen', hechas)
    rng = np.random.default_rng(args.semilla)
    # Todas las poses se sortean de una vez (misma semilla -> mismas poses),
    # agrupadas por tilt para mover el atril pocas veces
    poses = []
    for k in range(args.n):
        en_curva = rng.random() < args.frac_curva
        sm = float(rng.choice(s_curva if en_curva else s_recta))
        extremo = rng.random() < args.frac_extremo
        lat = rng.uniform(-1, 1) * (args.lateral_extremo if extremo else args.lateral_max)
        giro = rng.uniform(-1, 1) * (args.giro_extremo if extremo else args.giro_max)
        tilt = tilts[k * len(tilts) // args.n]
        poses.append((tilt, sm, 'curva' if en_curva else 'recta', int(extremo), lat, giro))

    nuevo = hechas == 0
    tilt_actual = None
    t0 = time.time()
    try:
        with open(ruta_csv, 'a', newline='') as f:
            w = csv.writer(f)
            if nuevo:
                w.writerow(['imagen', 'tilt', 'tipo', 'extremo', 's_m', 'lateral_m',
                            'giro_grados', 'x_mm', 'z_mm', 'rumbo_grados', 'colocado'])
            for k in range(hechas, args.n):
                tilt, sm, tipo, extremo, lat, giro = poses[k]
                if tilt != tilt_actual:
                    env.pc['tilt'] = tilt
                    env._fijar_tilt()
                    tilt_actual = tilt
                x, z, th = pose_en(p, s, sm, lat * 1000.0, giro)
                env._detener()
                env._sim.setRobotLocation(0, {'x': float(x), 'y': 37.0, 'z': float(z)},
                                          {'x': 0.0, 'y': float(th), 'z': 0.0})
                t = time.time()
                env._spin(args.espera)
                if not env._esperar_imagen(t + 0.3):
                    print('   sin imagen nueva: se salta')
                    continue
                real = env._sim.getRobotLocation(0)
                if real:
                    rx, rz = real['position']['x'], real['position']['z']
                    rot = real.get('rotation', {}).get('y', th)
                else:
                    rx, rz, rot = float('nan'), float('nan'), th
                colocado = int(real is not None and abs(rx - x) < 30 and abs(rz - z) < 30)
                nombre = 'img_{:05d}.png'.format(k)
                cv2.imwrite(os.path.join(args.salida, nombre), env._imagen())
                w.writerow([nombre, tilt, tipo, extremo, '%.3f' % (sm / 1000.0), '%.3f' % lat,
                            '%.1f' % giro, '%.1f' % rx, '%.1f' % rz, '%.1f' % rot, colocado])
                f.flush()
                if k % 25 == 0 or not colocado:
                    vel = (k + 1 - hechas) / max(time.time() - t0, 1e-6)
                    print('[{:5d}/{}] tilt={:.0f} {} s={:.2f} lat={:+.2f} giro={:+4.0f}{}  ({:.1f} img/s)'.format(
                        k + 1, args.n, tilt, tipo, sm / 1000.0, lat, giro,
                        '' if colocado else '  [NO COLOCADO]', vel), flush=True)
    finally:
        env.close()
    print('Guardado en', args.salida)


if __name__ == '__main__':
    main()
