#!/usr/bin/env python3
"""
Práctica 3 — Captura de imágenes del carril con verdad del simulador, en
rectas y en curvas, para evaluar el detector de carril fuera de línea.

Coloca el seguidor con setRobotLocation en puntos del recorrido del guía
(s en m desde su inicio), con desplazamientos laterales y giros conocidos
respecto al carril, y guarda la imagen ya preparada (preparar_imagen) y una
fila de CSV con la verdad. Información privilegiada: solo para evaluar.

En el contenedor, con RoboboSim abierto y el puente lanzado:
    python3 captura_sim/capturar_curvas.py
Después, en el Mac (no necesita ROS):
    python3 analisis/analizar_carril_curvas.py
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
from env_p3 import NS_BASE, RoboboSeguirP3Env, _esperar_tipo  # noqa: E402
import rclpy  # noqa: E402
from rosidl_runtime_py.utilities import get_service  # noqa: E402

# Rectas (mitad) y tres puntos por curva del anillo exterior (m recorridos)
S_RECTAS = [0.6, 3.8, 7.0, 10.3]
S_CURVAS = [2.05, 2.30, 2.55, 5.00, 5.30, 5.55, 8.45, 8.75, 9.00, 11.50, 11.80, 12.05]


def lista(texto):
    return [float(v) for v in texto.split(',')]


def recorrido(ruta):
    """Puntos (mm) del recorrido sin repetidos y su distancia acumulada."""
    with open(ruta) as f:
        p = np.array([[float(r['x_mm']), float(r['z_mm'])] for r in csv.DictReader(f)])
    sep = np.r_[np.inf, np.hypot(*np.diff(p, axis=0).T)]
    p = p[sep > 1.0]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return p, s


def pose_en(p, s, s_mm, lateral_mm, giro):
    """(x, z, θ en grados) a s_mm del inicio, desplazado lateral_mm a la
    derecha del sentido de marcha y girado giro grados (> 0 derecha).
    El robot mira hacia (sin θ, cos θ) y su derecha es (cos θ, -sin θ)."""
    i = int(np.clip(np.searchsorted(s, s_mm) - 1, 0, len(p) - 2))
    # dirección media en ±10 cm para que no dependa de un solo segmento
    j0 = int(np.searchsorted(s, s_mm - 100.0))
    j1 = int(min(np.searchsorted(s, s_mm + 100.0), len(p) - 1))
    dx, dz = p[j1] - p[j0]
    t = (s_mm - s[i]) / max(s[i + 1] - s[i], 1e-9)
    x, z = p[i] + t * (p[i + 1] - p[i])
    th = math.atan2(dx, dz)
    x += lateral_mm * math.cos(th)
    z -= lateral_mm * math.sin(th)
    return x, z, (math.degrees(th) + giro) % 360.0


def cliente_pan(env):
    """(tipo de servicio, cliente) de base/move_pan, o None."""
    nombre = NS_BASE + '/move_pan'
    tipo = _esperar_tipo(env.nodo, nombre, servicio=True)
    if tipo is None:
        print('[aviso] no aparece {}: no se puede mover el pan'.format(nombre))
        return None
    srv = get_service(tipo)
    return srv, env.nodo.create_client(srv, nombre)


def mover_pan(env, cli, grados, velocidad, espera):
    """Mueve el pan y espera a que el atril llegue (el servicio responde antes)."""
    srv, c = cli
    if not c.wait_for_service(timeout_sec=3.0):
        raise RuntimeError('move_pan no responde')
    req = srv.Request()
    req.angle = int(round(grados))      # MovePan usa enteros
    req.speed = int(round(velocidad))
    rclpy.spin_until_future_complete(env.nodo, c.call_async(req), timeout_sec=10.0)
    env._spin(espera)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--salida', default=os.path.join(DIR, 'capturas', 'curvas'))
    ap.add_argument('--laterales', default='-0.08,-0.04,0,0.04,0.08', help='m, > 0 derecha')
    ap.add_argument('--giros', default='-15,0,15', help='grados, > 0 derecha')
    ap.add_argument('--espera', type=float, default=1.2, help='s tras colocar el robot')
    ap.add_argument('--pans', default='0',
                    help='grados de pan a probar (p. ej. 0,20,-20); el pan 0 es el de siempre')
    ap.add_argument('--pan-velocidad', type=float, default=20)
    ap.add_argument('--pan-espera', type=float, default=4.0, help='s tras mover el pan')
    args = ap.parse_args()

    env = RoboboSeguirP3Env(args.perfil)
    p, s = recorrido(os.path.join(DIR, env.pe['recorrido']))
    os.makedirs(args.salida, exist_ok=True)
    pans = lista(args.pans)
    cli = cliente_pan(env) if pans != [0.0] else None
    if pans != [0.0] and cli is None:
        raise SystemExit('Sin move_pan no se puede medir el pan.')
    poses = [(pan, sm, tipo, lat, giro) for pan in pans
             for sm, tipo in [(v, 'recta') for v in S_RECTAS] + [(v, 'curva') for v in S_CURVAS]
             for lat in lista(args.laterales) for giro in lista(args.giros)]
    ruta_csv = os.path.join(args.salida, 'verdad.csv')
    try:
        with open(ruta_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['imagen', 'pan_grados', 'tipo', 's_m', 'lateral_m', 'giro_grados', 'x_mm', 'z_mm',
                        'rumbo_grados', 'colocado', 'dc_m'])
            pan_actual = None
            for k, (pan, sm, tipo, lat, giro) in enumerate(poses):
                if cli is not None and pan != pan_actual:
                    print('-- pan {:+.0f} grados'.format(pan), flush=True)
                    mover_pan(env, cli, pan, args.pan_velocidad, args.pan_espera)
                    pan_actual = pan
                x, z, th = pose_en(p, s, sm * 1000.0, lat * 1000.0, giro)
                env._detener()
                env._sim.setRobotLocation(0, {'x': float(x), 'y': 37.0, 'z': float(z)},
                                          {'x': 0.0, 'y': float(th), 'z': 0.0})
                t = time.time()
                env._spin(args.espera)
                env._esperar_imagen(t + 0.3)
                # Pose leída del simulador (no del tópico, que puede ir con retraso)
                real = env._sim.getRobotLocation(0)
                pose = ((real['position']['x'], real['position']['z'])
                        if real else None)
                colocado = int(pose is not None and abs(pose[0] - x) < 50
                               and abs(pose[1] - z) < 50)
                dc = (env.recorrido.distancia_con_signo(pose[0], pose[1]) / 1000.0
                      if pose is not None else float('nan'))
                if not colocado:
                    print('   pedido x={:.0f} z={:.0f}; simulador {}'.format(x, z, pose))
                nombre = 'img_{:04d}.png'.format(k)
                cv2.imwrite(os.path.join(args.salida, nombre), env._imagen())
                w.writerow([nombre, pan, tipo, sm, lat, giro, '%.0f' % x, '%.0f' % z,
                            '%.1f' % th, colocado, '%.3f' % dc])
                f.flush()
                print('[{:3d}/{}] pan={:+.0f} {} s={:.2f} lat={:+.2f} giro={:+3.0f} dc={:+.3f}{}'.format(
                    k + 1, len(poses), pan, tipo, sm, lat, giro, dc,
                    '' if colocado else '  [NO COLOCADO]'), flush=True)
    finally:
        if cli is not None:
            mover_pan(env, cli, 0, args.pan_velocidad, args.pan_espera)
        env.close()
    print('Guardado en', args.salida)


if __name__ == '__main__':
    main()
