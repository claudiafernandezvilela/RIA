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
      el tilt y para la memoria). La imagen anotada se publica también en
      /p3/anotada: verla en directo con rqt_image_view /p3/anotada.

  --guia D
      Con el guía PARADO delante, centrado, a D metros ENTRE CENTROS (p. ej.
      0.30, 0.45, 0.60). Mide el tamaño durante 3 s y lo compara con el que
      daba la CNN en simulación a esa distancia (evaluación de c4_cnn3:
      tamaño ≈ 0,29 / d). Lo anota en capturas/real_calib/guia.csv y propone
      cnn_escala_tamano con todas las medidas hechas, y cnn_sesgo_x (la x
      que da con el guía centrado: cámara descentrada en el móvil).
      También mide la fila donde termina el cuerpo blanco del guía y ajusta
      suelo_a y suelo_f0 (tamano_por_suelo; capturas/real_calib/guia_suelo.csv).

  --carril ETIQUETA
      Mide 3 s la salida de la CNN del carril con el robot quieto en una pose
      que se describe en ETIQUETA (centrado, der5cm, izq5cm, giro_izq...).
      Se anota en capturas/real_calib/carril.csv. Con --desp-cm y
      --ang-grados (pose medida) se anota también en carril_poses.csv y, con
      varias poses, propone sesgo y escala de desplazamiento y ángulo.
      Con ETIQUETA "centrado"
      (robot centrado y recto) propone cnn_sesgo_desplazamiento, para una
      cámara descentrada en el móvil.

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
FILAS = []          # fila de la base del guía en cada imagen con el guía visible (medir)

from percepcion_guia import fila_base_guia, tamano_sim  # noqa: E402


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
        if env.guia.procesar_imagen(img):
            # con metodo yolo, borde inferior de la caja; con cnn, cuerpo blanco
            fila = (int(round(env.guia.ultimo_cnn['y1'])) if env.guia.metodo == 'yolo'
                    else fila_base_guia(img, env.guia.ultimo_cnn['cx'], env.pg))
            if fila is not None:
                FILAS.append(fila)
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
        os.makedirs(os.path.join(SALIDA, 'crudas'), exist_ok=True)
        cv2.imwrite(os.path.join(SALIDA, 'crudas', 'ver_{}_{:05.1f}.jpg'.format(
            args.sello, time.time() - t0)), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        visible, x, tam = guia
        dist = env.guia.ultima_dist
        print('t={:5.1f}  guía vis={:d} conf={:.2f} x={:+.2f} tam={:.2f} d≈{} | carril validez={:.2f} '
              'desp={:+.2f} ang={:+.2f} curv={:+.2f}'.format(
                  time.time() - t0, int(visible), conf, x, tam,
                  '{:.2f}m'.format(dist) if dist else '-', carril['validez'],
                  carril['desplazamiento'], carril['angulo'], carril['curvatura']), flush=True)
        anotada = anotar(img, carril, guia, conf, env.pk)
        if env.guia.ultima_fila is not None:
            cv2.line(anotada, (0, env.guia.ultima_fila), (anotada.shape[1], env.guia.ultima_fila),
                     (255, 0, 255), 2)
        env.publicar_anotada(anotada)
        if time.time() - ultima >= 1.0:
            cv2.imwrite(os.path.join(SALIDA, 'ver_{}_{:03d}.png'.format(args.sello, n)), anotada)
            n += 1
            ultima = time.time()
    print('Imágenes anotadas en', SALIDA, '(ver_{}_*.png)'.format(args.sello))
    print('Espejo: pon un objeto a la IZQUIERDA del robot; en las imágenes guardadas debe salir '
          'a la izquierda (y la x del guía, con el guía a la izquierda, < 0).')


def ajustar_suelo(ds, filas):
    """d = a / (fila - f0) por mínimos cuadrados: d·fila = a + f0·d."""
    ds, filas = np.asarray(ds, float), np.asarray(filas, float)
    A = np.stack([np.ones_like(ds), ds], 1)
    (a, f0), *_ = np.linalg.lstsq(A, ds * filas, rcond=None)
    return float(a), float(f0)


def anotar_suelo(env, args, d):
    """Mediana de la fila de la base del guía -> guia_suelo.csv y ajuste."""
    if not FILAS:
        print('   [aviso] no se encontró la base del guía (fila)')
        return
    fila = float(np.median(FILAS))
    # cada método mide una 'base' distinta: cada uno su archivo y su ajuste
    ruta = os.path.join(SALIDA, 'guia_suelo_yolo.csv' if env.guia.metodo == 'yolo'
                        else 'guia_suelo.csv')
    anexar(ruta, ['sello', 'dist_m', 'fila'], [args.sello, d, '%.1f' % fila])
    with open(ruta) as f:
        filas = list(csv.DictReader(f))
    print('Fila de la base del guía: {:.0f} px. Medidas hasta ahora: {}'.format(
        fila, ', '.join('{} m -> {} px'.format(r['dist_m'], r['fila']) for r in filas)))
    if len({r['dist_m'] for r in filas}) >= 2:
        a, f0 = ajustar_suelo([float(r['dist_m']) for r in filas], [float(r['fila']) for r in filas])
        pre = 'yolo_' if env.guia.metodo == 'yolo' else ''
        print('{0}suelo_a = {1:.2f}, {0}suelo_f0 = {2:.1f} (d = a / (fila - f0))'.format(pre, a, f0))
        for r in filas:
            print('   {} m: estimada {:.3f} m'.format(r['dist_m'], a / (float(r['fila']) - f0)))
    pg = env.pg
    sa, sf0 = env.guia.suelo_af0()
    if pg.get('tamano_por_suelo') and fila > sf0 + 1:
        de = sa / (fila - sf0)
        print('Con el perfil actual: distancia estimada {:.3f} m (real {:.2f}), tamaño {:.3f} '
              '(simulación a {:.2f} m: {:.3f})'.format(de, d, tamano_sim(de), d, tamano_sim(d)))


def modo_guia(env, args):
    d = args.guia
    FILAS.clear()
    med = medir(env, 3.0)
    anotar_suelo(env, args, d)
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
    sx = float(env.pg.get('cnn_sesgo_x', 0.0))
    print('cnn_sesgo_x propuesto (guía centrado a ojo, sobre todo a 0,45 m): {:+.3f} '
          '(ahora {:+.3f}; x medida {:+.3f})'.format(sx + x, sx, x))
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
    if args.carril.startswith('centrado'):
        sd = float(env.pk.get('cnn_sesgo_desplazamiento', 0.0))
        ed = float(env.pk.get('cnn_escala', [1.0, 1.0, 1.0])[0]) or 1.0
        print('cnn_sesgo_desplazamiento propuesto: {:+.3f} (ahora {:+.3f}). Con la cámara '
              'descentrada en el móvil, el robot centrado no da 0.'.format(
                  sd + v['desplazamiento'] / ed, sd))
        sa = float(env.pk.get('cnn_sesgo_angulo', 0.0))
        ea = float(env.pk.get('cnn_escala', [1.0, 1.0, 1.0])[1]) or 1.0
        print('cnn_sesgo_angulo propuesto: {:+.3f} (ahora {:+.3f}). Solo vale si el robot está '
              'RECTO en mitad de una recta larga (en simulación, ahí el ángulo es ~0).'.format(
                  sa + v['angulo'] / ea, sa))
    if args.desp_cm is not None and args.ang_grados is not None:
        anotar_pose_carril(env, args, v)
    print('En simulación: centrado -> ~0 / ~0; desplazado a la derecha -> desplazamiento de '
          'un signo y a la izquierda del otro (compáralo con una captura del simulador).')


# Normalización de las etiquetas de la CNN del carril (dataset_carril.ETIQUETAS)
SEMIANCHO_M, DESP_MAX, ANG_MAX = 0.12, 1.0, 45.0


def anotar_pose_carril(env, args, v):
    """Pose conocida (desplazamiento en cm, > 0 = robot a la DERECHA del
    centro; giro en grados, > 0 = robot girado a la IZQUIERDA, que es cuando
    el carril "gira a la derecha" respecto al robot) -> carril_poses.csv. Con
    varias poses ajusta, para desplazamiento y ángulo por separado,
    red_sin_corregir = k · verdad + b, y propone cnn_sesgo_* = b y
    cnn_escala = 1/k. Hacerlo en una RECTA larga, lejos de las curvas."""
    pk = env.pk
    esc = pk.get('cnn_escala', [1.0, 1.0, 1.0])
    sd, sa = pk.get('cnn_sesgo_desplazamiento', 0.0), pk.get('cnn_sesgo_angulo', 0.0)
    crudo_d = v['desplazamiento'] / (esc[0] or 1.0) + sd     # salida de la red sin corregir
    crudo_a = v['angulo'] / (esc[1] or 1.0) + sa
    ver_d = args.desp_cm / 100.0 / SEMIANCHO_M / DESP_MAX
    ver_a = args.ang_grados / ANG_MAX
    ruta = os.path.join(SALIDA, 'carril_poses.csv')
    anexar(ruta, ['sello', 'pose', 'desp_cm', 'ang_grados', 'verdad_desp', 'verdad_ang',
                  'red_desp', 'red_ang', 'validez'],
           [args.sello, args.carril, args.desp_cm, args.ang_grados, '%.3f' % ver_d, '%.3f' % ver_a,
            '%.3f' % crudo_d, '%.3f' % crudo_a, '%.3f' % v['validez']])
    with open(ruta) as f:
        filas = list(csv.DictReader(f))
    print('Poses hasta ahora (verdad -> red sin corregir):')
    for r in filas:
        print('   {:14s} {:+5.1f} cm {:+5.1f}°: desp {:+.2f} -> {:+.2f}   ang {:+.2f} -> {:+.2f}'.format(
            r['pose'], float(r['desp_cm']), float(r['ang_grados']), float(r['verdad_desp']),
            float(r['red_desp']), float(r['verdad_ang']), float(r['red_ang'])))
    for nombre, cv, cr, clave in [('desplazamiento', 'verdad_desp', 'red_desp', 'cnn_sesgo_desplazamiento'),
                                  ('ángulo', 'verdad_ang', 'red_ang', 'cnn_sesgo_angulo')]:
        x = np.array([float(r[cv]) for r in filas])
        y = np.array([float(r[cr]) for r in filas])
        if len(np.unique(np.round(x, 3))) < 2:
            print('{}: sesgo {:+.3f} (falta otra pose con distinto {} para la escala)'.format(
                nombre, float(np.mean(y - x)), nombre))
            continue
        k, b = np.polyfit(x, y, 1)
        res = y - (k * x + b)
        print('{}: red = {:.2f} · verdad {:+.3f}  (residuo máx {:.3f}) -> {} = {:+.3f}, '
              'escala = {:.2f}'.format(nombre, k, b, float(np.abs(res).max()), clave, b, 1.0 / k))
    print('cnn_escala es [desplazamiento, ángulo, curvatura]; la curvatura se deja en 1.')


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
    cw = env.pp.get('correccion_w_marcha', env.pp.get('correccion_w', 1.0))
    input('Arco (giro avanzando, como en una curva): v = 0,08 m/s y w = +0,3 rad/s durante 4 s '
          '(correccion_w_marcha {:.2f}). Debe girar ~70° a la izquierda. Marca la orientación e Intro...'
          .format(cw))
    mover(env, 0.08, 0.3 * signo, 4.0)
    print('   correccion_w_marcha nueva = {:.2f} x 70 / grados medidos '
          '(correccion_w sigue siendo la del giro sobre sí mismo)'.format(cw))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = ap.add_mutually_exclusive_group(required=True)
    modo.add_argument('--ver', action='store_true')
    modo.add_argument('--guia', type=float, metavar='D', help='distancia entre centros (m)')
    modo.add_argument('--carril', metavar='ETIQUETA')
    ap.add_argument('--desp-cm', type=float, help='con --carril: desplazamiento real (cm, > 0 = a la derecha)')
    ap.add_argument('--ang-grados', type=float,
                    help='con --carril: giro real del robot (grados, > 0 = girado a la izquierda)')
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
