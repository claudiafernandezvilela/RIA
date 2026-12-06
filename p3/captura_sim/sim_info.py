"""P3 - Información del simulador para completar el perfil.

1. Lista los robots y objetos de la escena (para saber cómo se llama el
   guía: perfil_sim.json -> simulador.guia).
2. Imprime en continuo la separación centro a centro seguidor-guía (m) junto
   con lo que da detected_object (x, ancho, confianza). Con el guía a varias
   distancias sirve para fijar la banda de separación de la recompensa y
   para la calibración de detecciones (reality gap).

Uso (en el contenedor, con el puente y RoboboSim abiertos):
    python3 p3/captura_sim/sim_info.py                         # solo listar
    python3 p3/captura_sim/sim_info.py --guia objeto NOMBRE    # medir con un objeto
    python3 p3/captura_sim/sim_info.py --guia robot 1          # medir con un robot
Ctrl-C para salir. Con --csv FICHERO guarda las medidas.
"""
import argparse
import csv
import math
import time

import rclpy
from rosidl_runtime_py.utilities import get_message
from robobosim.RoboboSim import RoboboSim

NS = '/robobo/robot_0/smartphone'


def pose(d):
    if not d:
        return None
    return d['position']['x'], d['position']['z'], d['rotation']['y']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ip', default='host.docker.internal')
    p.add_argument('--guia', nargs=2, metavar=('TIPO', 'ID'))
    p.add_argument('--csv')
    a = p.parse_args()

    sim = RoboboSim(a.ip)
    sim.connect()
    time.sleep(1.0)
    for nombre in ('getRobots', 'getObjects'):
        f = getattr(sim, nombre, None)
        try:
            print('{}: {}'.format(nombre, f() if f else '(no existe)'))
        except Exception as e:
            print('{}: error {}'.format(nombre, e))
    for i in range(3):
        try:
            print('robot {}: {}'.format(i, sim.getRobotLocation(i)))
        except Exception as e:
            print('robot {}: error {}'.format(i, e))
    if not a.guia:
        sim.disconnect()
        return

    tipo, gid = a.guia
    rclpy.init()
    nodo = rclpy.create_node('p3_sim_info')
    det = {'m': None, 't': 0.0}
    top = NS + '/detected_object'
    t = None
    for _ in range(50):
        for n, ts in nodo.get_topic_names_and_types():
            if n == top:
                t = ts[0]
        if t:
            break
        rclpy.spin_once(nodo, timeout_sec=0.1)

    def cb(m):
        det['m'], det['t'] = m, time.time()
    nodo.create_subscription(get_message(t), top, cb, 10)

    w = None
    if a.csv:
        f = open(a.csv, 'w', newline='')
        w = csv.writer(f)
        w.writerow(['t', 'sep_m', 'det_x_px', 'det_w_px', 'det_conf'])
    print('{:>7s} {:>7s} {:>6s} {:>6s}'.format('sep_m', 'x_px', 'w_px', 'conf'))
    try:
        while True:
            rclpy.spin_once(nodo, timeout_sec=0.2)
            s = pose(sim.getRobotLocation(0))
            g = pose(sim.getRobotLocation(int(gid)) if tipo == 'robot'
                     else sim.getObjectLocation(gid))
            if s is None or g is None:
                print('sin pose (seguidor {}, guía {})'.format(s, g))
                continue
            sep = math.hypot(g[0] - s[0], g[1] - s[1]) / 1000.0
            m = det['m'] if time.time() - det['t'] < 0.5 else None
            print('{:7.3f} {:>7s} {:>6s} {:>6s}'.format(
                sep, *(('{:.0f}'.format(m.x), '{:.0f}'.format(m.width),
                        '{:.2f}'.format(m.confidence)) if m else ('-', '-', '-'))))
            if w:
                w.writerow(['{:.3f}'.format(time.time()), '{:.4f}'.format(sep),
                            m.x if m else '', m.width if m else '',
                            m.confidence if m else ''])
    except KeyboardInterrupt:
        pass
    sim.disconnect()


if __name__ == '__main__':
    main()
