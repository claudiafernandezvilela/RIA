#!/usr/bin/env python3
"""
Práctica 3 — Entorno Gymnasium para seguir al Robobo guía por el anillo
exterior de la RoboboCity con percepción del guía y del carril.

El mismo código sirve para el simulador y para el robot real: todo lo
ajustable sale del perfil (perfiles/perfil_sim.json o perfil_real.json).
El perfil del simulador tiene además el bloque "entrenamiento"; si existe,
se usa la información privilegiada del simulador para la recompensa, el
fin de episodio y las métricas. NUNCA para la observación.
Con el bloque "ruido" (solo simulación, ruido.py) se perturban la salida
de la percepción y las órdenes a los motores (domain randomization).

Observación (Box float32, dimensión 10) — solo sensores del Robobo
    [0] guia_visible       {0, 1}   detección reciente (detected_object o CNN propia,
                                    según guia.metodo; percepcion_guia)
    [1] guia_x             [-1, 1]  posición horizontal (> 0 derecha; ±1 ≈ ±25°)
    [2] guia_tamano        [0, 1]   ancho de la caja / ancho_ref_px
    [3] guia_delta_tamano  [-1, 1]  variación del tamaño desde el paso anterior
                                    (> 0 se acerca: el guía frena o para); 0 si
                                    no se ve en alguno de los dos pasos
    [4] carril_validez     [0, 1]   indicador de validez del carril
    [5] carril_desplaz.    [-1, 1]  robot respecto al centro (> 0 a la derecha)
    [6] carril_angulo      [-1, 1]  hacia el centro del carril adelante (> 0 derecha)
    [7] carril_curvatura   [-1, 1]  (> 0 curva a la derecha)
    [8] v anterior         [-1, 1]  acción ordenada en el paso anterior
    [9] w anterior         [-1, 1]
    Con el carril no válido, [5]-[7] valen 0 y la política lo sabe por [4].
    Sin ver al guía, [1] y [2] conservan el último valor visto.

Acción (Box float32, dimensión 2): [v, w] en [-1, 1], reescalada con el
bloque "politica" y publicada en base/cmd_vel. La inclinación de la cámara
(tilt) queda fija en el valor del perfil.

Parada operativa (solo sensores, igual en simulación y en el real): si el
carril lleva más de tiempo_max_sin_carril sin ser válido y además no se ve
al guía, se publica v = w = 0 y el episodio termina.

Recompensa y fin de episodio en simulación: ver _recompensa() y step().
"""

import csv
import math
import os
import time
from collections import deque

import gymnasium as gym
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from gymnasium import spaces
from rclpy.node import Node
from rosidl_runtime_py.utilities import get_message, get_service
from sensor_msgs.msg import Image

from percepcion_carril import FiltroCarril, cargar_perfil, detectar_carril, preparar_imagen
from percepcion_guia import PercepcionGuia
from ruido import Ruido

DIR = os.path.dirname(os.path.abspath(__file__))
NS_BASE = '/robobo/robot_0/base'


def _esperar_tipo(nodo, nombre, servicio=False, espera_s=5.0):
    """Tipo ('pkg/msg/Tipo') de un tópico o servicio del grafo, o None."""
    t0 = time.time()
    while time.time() - t0 < espera_s:
        lista = (nodo.get_service_names_and_types() if servicio
                 else nodo.get_topic_names_and_types())
        for n, tipos in lista:
            if n == nombre and tipos:
                return tipos[0]
        rclpy.spin_once(nodo, timeout_sec=0.1)
    return None


class Recorrido:
    """Polilínea cerrada del recorrido del guía (aproxima la línea central
    del carril). Solo simulación."""

    def __init__(self, ruta):
        with open(ruta) as f:
            filas = list(csv.DictReader(f))
        p = np.array([[float(r['x_mm']), float(r['z_mm'])] for r in filas])
        # Quitar puntos repetidos (guía quieto)
        sep = np.r_[np.inf, np.hypot(*np.diff(p, axis=0).T)]
        self.a = p[sep > 1.0]
        self.b = np.roll(self.a, -1, axis=0)            # cerrada
        self.d = self.b - self.a
        self.l2 = np.maximum((self.d ** 2).sum(axis=1), 1e-9)

    def distancia_con_signo(self, x, z):
        """Distancia (mm) del punto al recorrido; > 0 si está a la derecha
        según el sentido de marcha. El robot mira hacia (sin θ, cos θ) en
        (x, z) y su derecha es (cos θ, -sin θ): para una dirección (dx, dz),
        la derecha es (dz, -dx)."""
        q = np.array([x, z])
        t = np.clip(((q - self.a) * self.d).sum(axis=1) / self.l2, 0.0, 1.0)
        proy = self.a + t[:, None] * self.d
        dist = np.hypot(*(q - proy).T)
        i = int(np.argmin(dist))
        dx, dz = self.d[i]
        signo = np.sign((q - proy[i]) @ np.array([dz, -dx])) or 1.0
        return float(signo * dist[i])


class RoboboSeguirP3Env(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, perfil=None, pasos_max=300, verbose=False):
        super().__init__()
        if perfil is None or isinstance(perfil, str):
            perfil = cargar_perfil(perfil or os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
        self.perfil = perfil
        self.pc, self.pg, self.pk = perfil['camara'], perfil['guia'], perfil['carril']
        self.pp, self.ps = perfil['politica'], perfil['seguridad']
        self.filtro_carril = FiltroCarril(self.pk)
        self.pe = perfil.get('entrenamiento')       # None en el robot real
        # Ruido de simulación (ruido.py): solo si el perfil tiene el bloque
        self.ruido = Ruido(perfil.get('ruido'))
        if self.ruido.activo and self.pe is None:
            raise ValueError('El bloque "ruido" es solo para simulación (el perfil no tiene '
                             '"entrenamiento": ¿es el del robot real?)')
        self.pasos_max = pasos_max
        self.verbose = verbose

        # ------------------------------------------------------------ ROS 2
        if not rclpy.ok():
            rclpy.init()
        self.nodo = Node('p3_entorno')
        self.pub_vel = self.nodo.create_publisher(Twist, NS_BASE + '/cmd_vel', 10)

        self._msg_img = None
        self._t_img = 0.0
        self.nodo.create_subscription(Image, self.pc['topico'], self._cb_img, 1)

        self.guia = PercepcionGuia(self.pg, self.pc['ancho'])
        tipo = _esperar_tipo(self.nodo, self.pg['topico'])
        if tipo is None:
            print('[aviso] no aparece {} (¿módulo object_recognition del puente?); '
                  'se suscribe igualmente'.format(self.pg['topico']))
            tipo = 'robobo_ros2_interfaces/msg/DetectedObject'
        self.nodo.create_subscription(get_message(tipo), self.pg['topico'],
                                      self.guia.aceptar, 10)

        self._cli_tilt = None
        tipo = _esperar_tipo(self.nodo, NS_BASE + '/move_tilt', servicio=True)
        if tipo is not None:
            self._srv_tilt = get_service(tipo)
            self._cli_tilt = self.nodo.create_client(self._srv_tilt, NS_BASE + '/move_tilt')
        else:
            print('[aviso] no aparece {}/move_tilt; no se fija el tilt'.format(NS_BASE))

        # ------------------------------------------- simulador (privilegiado)
        self._cli_reset = None
        self._sim = None
        self._pose = None
        self.recorrido = None
        if self.pe is not None:
            self._preparar_simulador()

        # ------------------------------------------------------------ espacios
        bajo = np.array([0, -1, 0, -1, 0, -1, -1, -1, -1, -1], dtype=np.float32)
        alto = np.ones(10, dtype=np.float32)
        self.observation_space = spaces.Box(bajo, alto, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self._reiniciar_estado()
        self._fijar_tilt()
        self._esperar_imagen(time.time())

    # ================================================================ ROS
    def _cb_img(self, msg):
        self._msg_img = msg
        self._t_img = time.time()

    def _imagen(self):
        m = self._msg_img
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        if m.encoding.lower().startswith('rgb'):
            img = img[:, :, ::-1]
        return preparar_imagen(np.ascontiguousarray(img), self.pc)

    def _spin(self, s):
        t0 = time.time()
        while time.time() - t0 < s:
            rclpy.spin_once(self.nodo, timeout_sec=0.02)

    def _esperar_imagen(self, t_desde):
        """Espera una imagen recibida después de t_desde (máx. espera_max s).
        Devuelve False si no llega: la imagen anterior es demasiado vieja."""
        t0 = time.time()
        while time.time() - t0 < self.ps['espera_max']:
            rclpy.spin_once(self.nodo, timeout_sec=0.02)
            if self._msg_img is not None and self._t_img > t_desde:
                return True
        return False

    def _publicar(self, v, w):
        # politica.correccion_w (opcional, robot real): el Robobo real gira
        # más que lo ordenado (medido con calibrar_real.py --motores); se
        # multiplica la w enviada para que gire como en el simulador
        # Con correccion_w_marcha, la corrección depende de la velocidad: el
        # giro sobre sí mismo (v ~ 0) sale amplificado, pero avanzando las
        # diferencias pequeñas entre ruedas casi no hacen girar. Se interpola
        # entre correccion_w (v = 0) y correccion_w_marcha (v >= v_marcha).
        # politica.t_freno_s (opcional, robot real, 10/12): tope de v según la
        # distancia REAL al guía, para que con el retraso de la wifi pueda
        # pararse antes de guia.suelo_d_freno_m: v <= (d - d_freno) / t_freno.
        # Al arrancar a 0,18 m/s contra el guía, el freno de 0,37 m llegaba
        # tarde y chocaba. Lejos del guía no limita (a 0,56 m: 0,24 m/s).
        tf = self.pp.get('t_freno_s')
        d = getattr(getattr(self, 'guia', None), 'ultima_dist', None)
        if tf and d is not None and v > 0:
            d_freno = self.guia.p.get('suelo_d_freno_m', 0.37)
            v = min(v, max(0.0, (d - d_freno) / tf))
        c0 = self.pp.get('correccion_w', 1.0)
        c1 = self.pp.get('correccion_w_marcha', c0)
        f = min(1.0, max(0.0, abs(v) / self.pp.get('v_marcha', 0.05)))
        w = w * (c0 + (c1 - c0) * f)
        # politica.correccion_v (opcional, robot real, 10/12): el Robobo real
        # avanza más que lo ordenado (con la batería cargada, v = 0,10 m/s
        # 3 s avanzó 48 cm en vez de 30): se multiplica la v enviada
        v = v * self.pp.get('correccion_v', 1.0)
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.pub_vel.publish(m)

    def publicar_anotada(self, img):
        """Publica una imagen BGR en /p3/anotada (verla en directo con
        rqt_image_view). Solo la usan la evaluación real y calibrar_real.py."""
        if getattr(self, '_pub_anotada', None) is None:
            self._pub_anotada = self.nodo.create_publisher(Image, '/p3/anotada', 1)
        m = Image()
        m.height, m.width = int(img.shape[0]), int(img.shape[1])
        m.encoding = 'bgr8'
        m.step = m.width * 3
        m.data = np.ascontiguousarray(img).tobytes()
        self._pub_anotada.publish(m)

    def _detener(self):
        for _ in range(3):
            self._publicar(0.0, 0.0)
            rclpy.spin_once(self.nodo, timeout_sec=0.02)

    def _fijar_tilt(self):
        if self._cli_tilt is None or not self._cli_tilt.wait_for_service(timeout_sec=3.0):
            return
        req = self._srv_tilt.Request()
        req.angle = float(self.pc['tilt'])
        req.speed = float(self.pc['tilt_velocidad'])
        rclpy.spin_until_future_complete(self.nodo, self._cli_tilt.call_async(req),
                                         timeout_sec=10.0)
        self._spin(1.0)                # que termine de moverse

    # ======================================================= simulador
    def _preparar_simulador(self):
        pe = self.pe
        nombre = pe['ns_sim'] + '/reset_simulation'
        tipo = _esperar_tipo(self.nodo, nombre, servicio=True)
        if tipo is None:
            raise RuntimeError('No aparece {}: lanza el puente con el módulo sim'.format(nombre))
        self._srv_reset = get_service(tipo)
        self._cli_reset = self.nodo.create_client(self._srv_reset, nombre)

        topico = pe['ns_sim'] + '/robot_location'
        tipo = _esperar_tipo(self.nodo, topico)
        if tipo is not None:
            def cb(m):
                self._pose = (m.position.x, m.position.z, m.rotation.y)
            self.nodo.create_subscription(get_message(tipo), topico, cb, 1)

        from robobosim.RoboboSim import RoboboSim
        self._sim = RoboboSim(pe['sim_ip'])
        self._sim.connect()
        time.sleep(1.0)
        self.recorrido = Recorrido(os.path.join(DIR, pe['recorrido']))
        self._poses_recientes = deque(maxlen=pe['atasco_pasos'] + 1)

    def _verdad(self):
        """(separación entre centros en m, distancia con signo al centro del
        carril en m, pose del guía) o Nones. Solo simulación."""
        if self._sim is None or self._pose is None:
            return None, None, None
        try:
            g = self._sim.getObjectLocation(self.pe['guia_objeto'])
        except Exception:
            g = None
        fx, fz, _ = self._pose
        dc = self.recorrido.distancia_con_signo(fx, fz) / 1000.0
        if not g:
            return None, dc, None
        gx, gz = g['position']['x'], g['position']['z']
        return float(math.hypot(gx - fx, gz - fz) / 1000.0), dc, (gx, gz)

    def _atasco(self, v):
        """Avanzando (v >= atasco_v_min) durante atasco_pasos pasos sin
        recorrer atasco_mm: choque con el entorno. Solo simulación."""
        pe = self.pe
        if self._pose is None or v < pe['atasco_v_min']:
            self._poses_recientes.clear()
            return False
        self._poses_recientes.append(self._pose[:2])
        if len(self._poses_recientes) < self._poses_recientes.maxlen:
            return False
        (x0, z0), (x1, z1) = self._poses_recientes[0], self._poses_recientes[-1]
        return bool(math.hypot(x1 - x0, z1 - z0) < pe['atasco_mm'])

    # ===================================================== observación
    def _reiniciar_estado(self):
        self.pasos = 0
        self.ultima_accion = np.zeros(2, dtype=np.float32)
        self._vw_suave = None               # (v, w) suavizados (politica.suavizado, solo real)
        self.guia.reiniciar()
        self.ruido.nuevo_episodio()
        self._tam_anterior = None
        self.filtro_carril.reiniciar()
        self._t_carril_valido = time.time()
        self._t_guia_visible = time.time()
        if self.pe is not None:
            self._poses_recientes.clear()

    def _observacion(self):
        """(obs, carril, (visible, x, tamaño)) a partir de la última imagen
        y de la última detección del guía."""
        img = self._imagen()
        self.ultima_img = img               # para guardar imágenes en la evaluación real
        carril = self.ruido.carril(detectar_carril(img, self.pk))
        self.ultimo_carril = carril
        if self.guia.usa_imagen:            # guia.metodo = "cnn": red propia sobre la imagen
            self.guia.procesar_imagen(img)
        visible, x, tam = self.ruido.guia(*self.guia.observacion())
        if visible and self._tam_anterior is not None:
            dtam = np.clip((tam - self._tam_anterior) / self.pp['delta_tamano_max'], -1, 1)
        else:
            dtam = 0.0
        self._tam_anterior = tam if visible else None
        # Sin filtro_alfa en el perfil, el filtro devuelve la medida tal cual
        validez, desp, ang, curv = self.filtro_carril.actualizar(carril)
        obs = np.array([visible, x, tam, dtam, validez, desp, ang, curv,
                        self.ultima_accion[0], self.ultima_accion[1]], dtype=np.float32)
        return obs, carril, (visible, x, tam)

    # ======================================================= recompensa
    def _recompensa(self, visible, x, sep, dc, cambio, choque, fin_malo, giro=0.0):
        """Solo simulación (usa la separación y la distancia al centro del
        carril reales). Términos, con los pesos del bloque entrenamiento:
          distancia:  1 - |sep - sep_objetivo| / tol (tol asimétrica), en
                      [0, 1], solo si se ve al guía. No negativo: con valores
                      negativos el agente aprendía a perder al guía para
                      acabar antes (P1).
          centrado:   1 - |x del guía|, solo si se ve (y si sep <= premios_sep_max_m).
          carril:     1 - |dc| / semiancho, en [0, 1] (si sep <= premios_sep_max_m); y -k_salida_carril
                      por cada paso con |dc| > semiancho (salida de carril).
          visibilidad: -k_no_visible por paso sin ver al guía.
          búsqueda (opcional, k_buscar): sin ver al guía y con la última x
                      vista a un lado (|x| > buscar_x_min), + k_buscar · giro
                      hacia ese lado (giro = acción w en [-1, 1], > 0
                      izquierda). Solo usa la observación (la última x).
          suavidad:   -k_suavidad · (|Δv| + |Δw|).
          finales:    r_choque (contacto); r_perdido (guía perdido, fuera
                      de carril, atasco o parada operativa)."""
        pe = self.pe
        r = 0.0
        # premios_sep_max_m (opcional): los premios de centrado y de carril solo
        # se dan con el guía a esa separación o menos. Sin esto, quedarse parado
        # lejos del guía seguía dando unos +0,3 por paso (c4_s3 se paraba antes
        # de la curva hasta perder al guía). Las penalizaciones no cambian.
        cerca = (pe.get('premios_sep_max_m') is None
                 or (sep is not None and sep <= pe['premios_sep_max_m']))
        if visible and sep is not None:
            d = sep - pe['sep_objetivo_m']
            tol = pe['sep_tolerancia_cerca_m'] if d < 0 else pe['sep_tolerancia_lejos_m']
            r += pe['k_distancia'] * (1.0 - min(abs(d) / tol, 1.0))
            if cerca:
                r += pe['k_centrado_guia'] * (1.0 - abs(x))
        elif not visible:
            r -= pe['k_no_visible']
            # c4_cnn: al perder al guía por un lado en una curva, la política
            # se paraba y giraba a un lado y a otro hasta perderlo del todo
            if pe.get('k_buscar') and abs(x) > pe.get('buscar_x_min', 0.2):
                r += pe['k_buscar'] * max(0.0, -math.copysign(1.0, x) * giro)
        if dc is not None:
            if cerca:
                r += pe['k_carril'] * (1.0 - min(abs(dc) / pe['semiancho_carril_m'], 1.0))
            if abs(dc) > pe['semiancho_carril_m']:
                r -= pe['k_salida_carril']
        r -= pe['k_suavidad'] * cambio
        if choque:
            r += pe['r_choque']
        elif fin_malo:
            r += pe['r_perdido']
        return float(r)

    # ====================================================== Gymnasium
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._detener()
        if self._cli_reset is not None:
            self._cli_reset.wait_for_service(timeout_sec=3.0)
            rclpy.spin_until_future_complete(
                self.nodo, self._cli_reset.call_async(self._srv_reset.Request()),
                timeout_sec=5.0)
            self._spin(0.5)
            self._fijar_tilt()          # el reinicio devuelve la cámara a su sitio
        self._reiniciar_estado()
        if self.ruido.activo:
            print('[ruido] ' + self.ruido.resumen())
        t = time.time()
        self._spin(0.3)                 # deja llegar detecciones del guía
        self._esperar_imagen(t)
        obs, _, _ = self._observacion()
        return obs, {}

    def step(self, accion):
        pp, ps = self.pp, self.ps
        accion = np.clip(np.asarray(accion, dtype=np.float32), -1.0, 1.0)
        cambio = float(np.abs(accion - self.ultima_accion).sum())
        self.ultima_accion = accion

        # 1. Reescalar y publicar
        v = pp['v_min'] + (accion[0] + 1.0) * 0.5 * (pp['v_max'] - pp['v_min'])
        if pp.get('v_sin_marcha_atras', False):
            v = max(0.0, v)
        w = float(accion[1]) * pp['w_max'] * pp.get('signo_w', 1)
        # politica.factor_w_recta (opcional, robot real): en recta (carril
        # válido y |curvatura| < curv_recta) el giro se multiplica por este
        # factor; en curva queda igual. Quita oscilación en rectas sin
        # quitar giro en las curvas
        fr = pp.get('factor_w_recta')
        c = getattr(self, 'ultimo_carril', None)
        if fr is not None and c is not None and c.get('valido') \
                and abs(c.get('curvatura', 0.0)) < pp.get('curv_recta', 0.22):
            w *= float(fr)
        # politica.suavizado (0..1, opcional, robot real): filtro de primer
        # orden sobre (v, w) publicados; quita los tirones que la latencia
        # de la wifi convierte en oscilaciones. 0 = sin filtro (simulación)
        a = float(pp.get('suavizado', 0.0))
        if a > 0.0:
            if self._vw_suave is None:
                self._vw_suave = (0.0, 0.0)
            v = a * self._vw_suave[0] + (1.0 - a) * v
            w = a * self._vw_suave[1] + (1.0 - a) * w
            self._vw_suave = (v, w)
        t_orden = time.time()
        self._publicar(*self.ruido.orden(v, w))     # sin bloque ruido: (v, w) tal cual

        # 2. Dejar actuar un periodo de control y esperar una imagen nueva
        self._spin(ps['periodo_control'])
        imagen_nueva = self._esperar_imagen(t_orden)

        # 3. Percepción (solo sensores)
        self.pasos += 1
        obs, carril, (visible, x, tam) = self._observacion()
        ahora = time.time()
        if carril['valido']:
            self._t_carril_valido = ahora
        if visible:
            self._t_guia_visible = ahora
        parada = bool(ahora - self._t_carril_valido > ps['tiempo_max_sin_carril']
                      and not visible)
        if parada:
            self._detener()

        # 4. Verdad del simulador (recompensa, fin de episodio, métricas)
        sep = dc = guia_pos = None
        choque = perdido = fuera = atascado = False
        r = 0.0
        if self.pe is not None:
            pe = self.pe
            sep, dc, guia_pos = self._verdad()
            choque = sep is not None and sep < pe['sep_colision_m']
            perdido = ((sep is not None and sep > pe['sep_perdido_m'])
                       or ahora - self._t_guia_visible > pe['sin_ver_max'])
            fuera = dc is not None and abs(dc) > pe['fuera_carril_max_m']
            atascado = self._atasco(v)
            giro = float(accion[1]) * pp.get('signo_w', 1)      # > 0 izquierda
            r = self._recompensa(visible, x, sep, dc, cambio, choque,
                                 perdido or fuera or atascado or parada, giro=giro)

        terminated = bool(choque or perdido or fuera or atascado or parada)
        truncated = bool(self.pasos >= self.pasos_max)
        if terminated or truncated:
            self._detener()

        info = {
            't': ahora, 'v': float(v), 'w': float(w), 'imagen_nueva': imagen_nueva,
            'guia_visible': bool(visible), 'guia_x': x, 'guia_tamano': tam,
            'guia_confianza': self.guia.confianza,
            'carril_valido': bool(carril['valido']), 'carril_validez': carril['validez'],
            'parada_operativa': parada,
            # Solo simulación (None en el real): verdad para métricas
            'separacion_m': sep, 'dist_carril_m': dc,
            'fuera_de_carril': (dc is not None and abs(dc) > self.pe['semiancho_carril_m'])
                               if self.pe is not None else None,
            'choque': choque, 'perdido': perdido, 'fuera_max': fuera, 'atascado': atascado,
            'pose_sim': self._pose, 'guia_sim': guia_pos,
        }
        if self.verbose:
            print('paso {:3d} vis={:d} x={:+.2f} tam={:.2f} carril={:.2f}/{:+.2f}/{:+.2f} '
                  'v={:+.2f} w={:+.2f} sep={} dc={} r={:+.2f}{}'.format(
                      self.pasos, int(visible), x, tam, carril['validez'],
                      obs[5], obs[6], v, w,
                      '-' if sep is None else '%.2f' % sep,
                      '-' if dc is None else '%+.3f' % dc, r,
                      ' CHOQUE' if choque else ' PERDIDO' if perdido else
                      ' FUERA' if fuera else ' ATASCO' if atascado else
                      ' PARADA' if parada else ''))
        return obs, r, terminated, truncated, info

    def close(self):
        try:
            self._detener()
        except Exception:
            pass
        if self._sim is not None:
            try:
                self._sim.disconnect()
            except Exception:
                pass
        try:
            self.nodo.destroy_node()
        except Exception:
            pass
