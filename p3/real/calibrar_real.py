#!/usr/bin/env python3
"""
Práctica 3 — Comprobaciones y calibración en el robot real, con el perfil
perfiles/perfil_real.json (la misma percepción que usa la política).

Modos (dentro del contenedor, con el puente conectado al robot real):

  --ver [--segundos 20]
      Imprime el tamaño y la codificación de la imagen que llega y, cada
      0,5 s, lo que ven las CNN: guía (visible, confianza, x, tamaño) y
      carril (validez, desplazamiento, ángulo, curvatura). Guarda una imagen
      anotada por segundo en capturas/real_calib/ (para comprobar el espejo,
      el tilt y para la memoria).

  --guia D
      Con el guía PARADO delante, centrado, a D metros ENTRE CENTROS (p. ej.
      0.30, 0.45, 0.60). Mide el tamaño durante 3 s y lo compara con el que
      daba la CNN en simulación a esa distancia (evaluación de c4_cnn3:
      tamaño ≈ 0,29 / d). Lo anota en capturas/real_calib/guia.csv y propone
      cnn_escala_tamano con todas las medidas hechas.

  --carril ETIQUETA
      Mide 3 s la salida de la CNN del carril con el robot quieto en una pose
      que se describe en ETIQUETA (centrado, der5cm, izq5cm, giro_izq...).
      Se anota en capturas/real_calib/carril.csv.

  --motores
      Prueba de signos y velocidad: w > 0 durante 2 s (debe girar a la
      IZQUIERDA) y v = 0,10 m/s durante 3 s (debe avanzar ~0,30 m). Pide
      Intro antes de cada movimiento.

    python3 real/calibrar_real.py --ver
    python3 real/calibrar_real.py --guia 0.45
    python3 real/calibrar_real.py --carril centrado
    python3 real/calibrar_real.py --motores
"""

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
sys.path.insert(0, DIR)
from env_p3 import RoboboSeguirP3Env  # noqa: E402
from percepcion_carril import cargar_perfil, detectar_carril, dibujar  # noqa: E402

SALIDA = os.path.join(DIR, 'capturas', 'real_calib')

# Tamaño del guía que veía la política en simulación (CNN del guía v2,
# eval/c4_cnn3, guía centrado |x| < 0,3), mediana por tramos de separación
SIM_D = [0.325, 0.375, 0.425, 0.475, 0.525, 0.575]
SIM_TAM = [0.845, 0.738, 0.673, 0.622, 0.575, 0.536]
SIM_K = 0.29        # tamaño · separación (m), para fuera de la tabla


def tamano_sim(d):
    if SIM_D[0] <= d <= SIM_D[-1]:
        return float(np.interp(d, SIM_D, SIM_TAM))
    return min(1.0, SIM_K / d)


def medir(env, segundos):
    """Lista de (img, carril, (visible, x, tam), confianza) durante segundos."""
    out = []
    t0 = time.time()
    while time.time() - t0 < segundos:
        t = time.time()
        if not env._esperar_imagen(t):
            print('   [aviso] no llega imagen nueva')
            continue
        img = env._imagen()
        carril = detectar_carril(img, env.pk)
        env.guia.procesar_imagen(img)
        out.append((img, carril, env.guia.observacion(), env.guia.confianza))
    return out


def anotar(img, carril, guia, conf, pk):
    out = dibujar(img, carril, pk)
    visible, x, tam = guia
    h, w = out.shape[:2]
    if visible:
        cx = int((x + 1) / 2 * w)
        cv2.line(out, (cx, 0), (cx, h), (0, 0, 255), 2)
    txt = 'guia vis={:d} conf={:.2f} x={:+.2f} tam={:.2f}'.format(int(visible), conf, x, tam)
    cv2.putText(out, txt, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(out, txt, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return out


def anexar(ruta, campos, fila):
    nuevo = not os.path.exists(ruta)
    with open(ruta, 'a', newline='') as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(campos)
        w.writerow(fila)


def modo_ver(env, args):
    m = env._msg_img
    print('Imagen que llega: {}x{} (ancho x alto), codificación {}; el perfil espera {}x{}'.format(
        m.width, m.height, m.encoding, env.pc['ancho'], env.pc['alto']))
    if m.width > m.height:
        print('   [aviso] llega APAISADA: la CNN se entrenó con imágenes verticales')
    t0 = time.time()
    n = 0
    ultima = 0.0
    while time.time() - t0 < args.segundos:
        for img, carril, guia, conf in medir(env, 0.5):
            pass
        visible, x, tam = guia
        print('t={:5.1f}  guía vis={:d} conf={:.2f} x={:+.2f} tam={:.2f} | carril validez={:.2f} '
              'desp={:+.2f} ang={:+.2f} curv={:+.2f}'.format(
                  time.time() - t0, int(visible), conf, x, tam, carril['validez'],
                  carril['desplazamiento'], carril['angulo'], carril['curvatura']), flush=True)
        if time.time() - ultima >= 1.0:
            cv2.imwrite(os.path.join(SALIDA, 'ver_{}_{:03d}.png'.format(args.sello, n)),
                        anotar(img, carril, guia, conf, env.pk))
            n += 1
            ultima = time.time()
    print('Imágenes anotadas en', SALIDA, '(ver_{}_*.png)'.format(args.sello))
    print('Espejo: pon un objeto a la IZQUIERDA del robot; en las imágenes guardadas debe salir '
          'a la izquierda (y la x del guía, con el guía a la izquierda, < 0).')


def modo_guia(env, args):
    d = args.guia
    med = medir(env, 3.0)
    vis = [g for _, _, g, _ in med if g[0]]
    print('{} imágenes, guía visible en {}'.format(len(med), len(vis)))
    if len(vis) < len(med) * 0.5:
        print('   [aviso] el guía no se ve en la mitad de las imágenes: no se anota')
        return
    tam = float(np.median([g[2] for g in vis]))
    x = float(np.median([g[1] for g in vis]))
    conf = float(np.median([c for _, _, g, c in med if g[0]]))
    esc = float(env.pg.get('cnn_escala_tamano', 1.0))
    ref = tamano_sim(d)
    print('d = {:.2f} m: tamaño medido {:.3f} (con cnn_escala_tamano {:.2f}), x {:+.2f}, '
          'confianza {:.2f}; en simulación {:.3f}'.format(d, tam, esc, x, conf, ref))
    if tam >= 0.99:
        print('   [aviso] tamaño saturado en 1: aleja el guía o baja la escala; no se anota')
        return
    if abs(x) > 0.3:
        print('   [aviso] el guía no está centrado (|x| > 0,3): centra el robot')
    bruto = tam / esc          # tamaño de la red sin la escala del perfil
    ruta = os.path.join(SALIDA, 'guia.csv')
    anexar(ruta, ['sello', 'dist_m', 'tam_medido', 'escala_perfil', 'tam_bruto', 'x', 'confianza',
                  'tam_sim', 'escala_propuesta'],
           [args.sello, d, '%.4f' % tam, esc, '%.4f' % bruto, '%.3f' % x, '%.3f' % conf,
            '%.4f' % ref, '%.3f' % (ref / bruto)])
    cv2.imwrite(os.path.join(SALIDA, 'guia_{:.2f}m_{}.png'.format(d, args.sello)),
                anotar(*med[-1][:3], med[-1][3], env.pk))
    with open(ruta) as f:
        filas = list(csv.DictReader(f))
    props = [float(r['escala_propuesta']) for r in filas]
    print('Medidas hasta ahora:')
    for r in filas:
        print('   d={} m  tam bruto={}  sim={}  -> escala {}'.format(
            r['dist_m'], r['tam_bruto'], r['tam_sim'], r['escala_propuesta']))
    print('cnn_escala_tamano propuesta (mediana de {} medidas): {:.2f}'.format(
        len(props), float(np.median(props))))
    if len(props) >= 2 and (max(props) - min(props)) / np.median(props) > 0.25:
        print('   [aviso] las escalas varían más de un 25 % entre distancias: el tamaño real no '
              'cambia con la distancia igual que en simulación; prioriza la de 0,45 m (objetivo)')


def modo_carril(env, args):
    med = medir(env, 3.0)
    car = [c for _, c, _, _ in med]
    v = {k: float(np.median([c[k] for c in car]))
         for k in ('validez', 'desplazamiento', 'angulo', 'curvatura')}
    print('{} ({} imágenes): validez {:.2f}, desplazamiento {:+.2f}, ángulo {:+.2f}, curvatura {:+.2f}'
          .format(args.carril, len(car), v['validez'], v['desplazamiento'], v['angulo'],
                  v['curvatura']))
    anexar(os.path.join(SALIDA, 'carril.csv'),
           ['sello', 'pose', 'validez', 'desplazamiento', 'angulo', 'curvatura'],
           [args.sello, args.carril] + ['%.3f' % v[k] for k in
                                        ('validez', 'desplazamiento', 'angulo', 'curvatura')])
    cv2.imwrite(os.path.join(SALIDA, 'carril_{}_{}.png'.format(args.carril, args.sello)),
                anotar(*med[-1][:3], med[-1][3], env.pk))
    print('En simulación: centrado -> ~0 / ~0; desplazado a la derecha -> desplazamiento de '
          'un signo y a la izquierda del otro (compáralo con una captura del simulador).')


def mover(env, v, w, s):
    t0 = time.time()
    while time.time() - t0 < s:
        env._publicar(v, w)
        env._spin(0.1)
    env._detener()


def modo_motores(env, args):
    signo = env.pp.get('signo_w', 1)
    input('Giro: w = +0,3 rad/s (con signo_w {}) durante 2 s. Debe girar a la IZQUIERDA. '
          'Intro...'.format(signo))
    mover(env, 0.0, 0.3 * signo, 2.0)
    print('   Si ha girado a la derecha: signo_w = {} en perfil_real.json'.format(-signo))
    input('Avance: v = 0,10 m/s durante 3 s (debería avanzar ~0,30 m). Marca la posición e Intro...')
    mover(env, 0.10, 0.0, 3.0)
    print('   Mide lo que ha avanzado y anótalo en _calibracion.avance_0_10ms_3s_m')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = ap.add_mutually_exclusive_group(required=True)
    modo.add_argument('--ver', action='store_true')
    modo.add_argument('--guia', type=float, metavar='D', help='distancia entre centros (m)')
    modo.add_argument('--carril', metavar='ETIQUETA')
    modo.add_argument('--motores', action='store_true')
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_real.json'))
    ap.add_argument('--segundos', type=float, default=20.0)
    args = ap.parse_args()
    args.sello = time.strftime('%H%M%S')
    os.makedirs(SALIDA, exist_ok=True)

    perfil = cargar_perfil(args.perfil)
    if 'entrenamiento' in perfil:
        print('[aviso] el perfil tiene bloque entrenamiento (¿es el del simulador?)')
    env = RoboboSeguirP3Env(perfil)
    try:
        if env._msg_img is None:
            raise SystemExit('No llega imagen de {} (¿puente con el módulo camera? '
                             '¿streaming activado en la app?)'.format(env.pc['topico']))
        env._detener()
        if args.ver:
            modo_ver(env, args)
        elif args.guia is not None:
            modo_guia(env, args)
        elif args.carril:
            modo_carril(env, args)
        else:
            modo_motores(env, args)
    finally:
        env.close()


if __name__ == '__main__':
    main()
