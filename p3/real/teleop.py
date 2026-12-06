"""P3 - Teleoperación por teclado del Robobo seguidor (base/cmd_vel).

Para mover el robot a mano (pruebas y calibración en el real, junto con real/calibrar_real.py --ver).

    w / s : avanzar / retroceder      a / d : girar izquierda / derecha
    espacio : parar                   t / g : tilt arriba / abajo (5°)
    q : salir

El robot mantiene la última orden hasta que pulses otra tecla.

Uso (otra terminal del contenedor):
    python3 p3/real/teleop.py --v 0.10 --w 0.4
"""
import argparse
import sys
import termios
import tty

import rclpy
from geometry_msgs.msg import Twist
from rosidl_runtime_py.utilities import get_service

NS_BASE = '/robobo/robot_0/base'


def leer_tecla():
    fd = sys.stdin.fileno()
    viejo = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, viejo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--v', type=float, default=0.10, help='velocidad lineal (m/s)')
    p.add_argument('--w', type=float, default=0.4, help='velocidad angular (rad/s)')
    p.add_argument('--tilt', type=float, default=90.0, help='tilt inicial (grados)')
    a = p.parse_args()

    rclpy.init()
    nodo = rclpy.create_node('p3_teleop')
    pub = nodo.create_publisher(Twist, NS_BASE + '/cmd_vel', 10)

    # Tilt (opcional: si el servicio no aparece, se ignora)
    cli, srv = None, None
    for _ in range(20):          # dar tiempo a descubrir el grafo de ROS
        rclpy.spin_once(nodo, timeout_sec=0.1)
    for nombre, tipos in nodo.get_service_names_and_types():
        if nombre == NS_BASE + '/move_tilt' and tipos:
            srv = get_service(tipos[0])
            cli = nodo.create_client(srv, nombre)
    tilt = a.tilt

    def mover_tilt(angulo):
        if cli is None or not cli.wait_for_service(timeout_sec=2.0):
            print('move_tilt no disponible\r')
            return
        req = srv.Request()
        req.angle = float(angulo)
        req.speed = 10.0
        rclpy.spin_until_future_complete(nodo, cli.call_async(req), timeout_sec=5.0)
        print('tilt = {:.0f}°\r'.format(angulo))

    if cli is not None:
        mover_tilt(tilt)

    print(__doc__.split('Uso')[0].replace('\n', '\r\n'))
    vel = {'v': a.v}
    ultima = ' '

    def orden(k):
        v = vel['v']
        return {'w': (v, 0.0), 's': (-v, 0.0), 'a': (0.0, a.w),
                'd': (0.0, -a.w), 'e': (v, a.w / 2), 'r': (v, -a.w / 2),
                ' ': (0.0, 0.0)}[k]

    print('+ / - : subir / bajar la velocidad lineal 0,02 m/s   '
          'e / r : avanzar girando a izquierda / derecha\r')
    try:
        while True:
            k = leer_tecla()
            if k in ('q', '\x03'):
                break
            if k in ('+', '=', '-'):
                paso = 0.02 if k != '-' else -0.02
                vel['v'] = min(0.4, max(0.02, vel['v'] + paso))
                k = ultima               # reaplicar el movimiento actual
            if k in ('w', 's', 'a', 'd', 'e', 'r', ' '):
                ultima = k
                msg = Twist()
                msg.linear.x, msg.angular.z = orden(k)
                pub.publish(msg)
                print('v = {:+.2f} m/s  w = {:+.2f} rad/s   (velocidad {:.2f})\r'
                      .format(msg.linear.x, msg.angular.z, vel['v']))
            elif k in ('t', 'g'):
                tilt += 5.0 if k == 't' else -5.0
                mover_tilt(tilt)
            rclpy.spin_once(nodo, timeout_sec=0.0)
    finally:
        pub.publish(Twist())
        nodo.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
