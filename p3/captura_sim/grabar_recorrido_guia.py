#!/usr/bin/env python3
"""
Práctica 3 — Graba el recorrido del guía en el simulador (información
privilegiada: SOLO para simulación, nunca entra en la observación).

El recorrido del guía es la línea central del carril. Sirve para:
  - colocar el seguidor en cualquier punto del carril, orientado según él,
    y probar la percepción del carril en las curvas;
  - medir en simulación las salidas de carril (distancia del seguidor a
    esta línea central).

El guía no arranca hasta que el seguidor se le acerca (a ~0,4-0,5 m), así
que primero se hace avanzar al seguidor por cmd_vel hasta que el guía se
mueve, y después el seguidor se queda quieto.
Se graba la pose del guía hasta que vuelve al punto de salida (una vuelta)
o hasta --max-s.

Salida: CSV con t (s), x (mm), z (mm), rot_y (grados).

    python3 captura_sim/grabar_recorrido_guia.py --salida datos/recorrido_guia.csv
"""

import argparse
import csv
import math
import os
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from robobosim.RoboboSim import RoboboSim

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/


def avanzar_hasta_que_arranque(sim, guia, v, t_max):
    """Avanza el seguidor hasta que el guía se mueve (arranca cuando el
    seguidor se le acerca a ~0,4-0,5 m, visto en los registros de la P2) o
    hasta t_max s. Devuelve True si el guía ha arrancado."""
    rclpy.init()
    n = Node('p3_empujon')
    pub = n.create_publisher(Twist, '/robobo/robot_0/base/cmd_vel', 10)
    t0 = time.time()
    while pub.get_subscription_count() == 0 and time.time() - t0 < 10.0:
        rclpy.spin_once(n, timeout_sec=0.1)
    z0 = sim.getObjectLocation(guia)['position']['z']
    x0 = sim.getObjectLocation(guia)['position']['x']
    msg = Twist()
    msg.linear.x = float(v)
    arrancado = False
    t0 = time.time()
    while time.time() - t0 < t_max and not arrancado:
        pub.publish(msg)
        rclpy.spin_once(n, timeout_sec=0.1)
        g = sim.getObjectLocation(guia)['position']
        arrancado = math.hypot(g['x'] - x0, g['z'] - z0) > 5.0
    for _ in range(5):
        pub.publish(Twist())
        rclpy.spin_once(n, timeout_sec=0.05)
    n.destroy_node()
    rclpy.shutdown()
    return arrancado


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--salida', default=os.path.join(DIR, 'datos', 'recorrido_guia.csv'))
    ap.add_argument('--ip', default='host.docker.internal')
    ap.add_argument('--guia', default='PATHFOLLOWROBOBO')
    ap.add_argument('--v', type=float, default=0.1, help='avance inicial, m/s')
    ap.add_argument('--t', type=float, default=8.0,
                    help='tiempo máximo de avance esperando a que arranque el guía, s')
    ap.add_argument('--periodo', type=float, default=0.2, help='s entre muestras')
    ap.add_argument('--max-s', type=float, default=900.0)
    args = ap.parse_args()

    sim = RoboboSim(args.ip)
    sim.connect()
    time.sleep(1.0)
    g0 = sim.getObjectLocation(args.guia)
    if not g0:
        raise SystemExit('El simulador no devuelve la pose de ' + args.guia)
    print('guía al empezar:', g0['position'], flush=True)

    if not avanzar_hasta_que_arranque(sim, args.guia, args.v, args.t):
        print('[aviso] el guía no ha arrancado en {} s'.format(args.t), flush=True)
    else:
        print('el guía ha arrancado', flush=True)

    os.makedirs(os.path.dirname(args.salida), exist_ok=True)
    x0, z0 = g0['position']['x'], g0['position']['z']
    recorrido, ultimo, t0 = 0.0, (x0, z0), time.time()
    with open(args.salida, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 'x_mm', 'z_mm', 'rot_y_grados'])
        while time.time() - t0 < args.max_s:
            g = sim.getObjectLocation(args.guia)
            if g:
                x, z = g['position']['x'], g['position']['z']
                t = time.time() - t0
                w.writerow(['%.2f' % t, '%.1f' % x, '%.1f' % z,
                            '%.2f' % g['rotation']['y']])
                f.flush()
                recorrido += math.hypot(x - ultimo[0], z - ultimo[1])
                ultimo = (x, z)
                if int(t / args.periodo) % 50 == 0:
                    print('t=%5.0f s  recorrido=%7.0f mm  pos=(%.0f, %.0f)'
                          % (t, recorrido, x, z), flush=True)
                # Vuelta completa: lejos del inicio y luego otra vez cerca
                if recorrido > 3000 and math.hypot(x - x0, z - z0) < 150:
                    print('vuelta completa en %.0f s, %.0f mm' % (t, recorrido))
                    break
            time.sleep(args.periodo)
    sim.disconnect()
    print('guardado en', args.salida)


if __name__ == '__main__':
    main()
