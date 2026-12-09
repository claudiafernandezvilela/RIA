#!/usr/bin/env python3
"""
Práctica 3 — Imágenes REALES de la cámara del robot para la CNN del carril.

Toma las imágenes sin anotar que guarda la evaluación en el robot real
(eval/*/img_*/crudas/paso_XXX.jpg, 480x640 ya preparadas) y las añade como
dominio "real" con la misma etiqueta semiautomática de segmentación que
dataset_carril.py (sin regresión: no hay pose verdadera). Así el tronco de la
red ve la cámara, el soporte y la luz del robot de verdad, no solo las fotos
del móvil de capturas/fotos_real.

Uso (en el Mac):
    python3 cnn/dataset_carril_robot.py               # datos_cnn/real_robot.npz
    python3 cnn/dataset_carril_robot.py --cada 3 --revision
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DIR)
sys.path.insert(0, os.path.join(DIR, 'cnn'))
from percepcion_carril import cargar_perfil  # noqa: E402
from dataset_carril import (UMBRALES, a_x, guardar, hoja_revision,  # noqa: E402
                            leer_descartes, mascara_lineas, mascara_red)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--salida', default=os.path.join(DIR, 'datos_cnn', 'real_robot.npz'))
    ap.add_argument('--cada', type=int, default=3, help='una imagen de cada N pasos (seguidas se parecen mucho)')
    ap.add_argument('--blanco-min', type=float, default=0.002,
                    help='fracción mínima de línea en la máscara (descarta imágenes sin carril: pared, suelo)')
    ap.add_argument('--revision', action='store_true')
    args = ap.parse_args()
    p = cargar_perfil(args.perfil)['carril']
    descartes = leer_descartes()
    rutas = sorted(glob.glob(os.path.join(DIR, 'eval', '*', 'img_*', 'crudas', 'paso_*.jpg')))
    X, S, Y, N, T, W, muestra = [], [], [], [], [], [], []
    sin_carril = 0
    for i, ruta in enumerate(rutas):
        if i % args.cada:
            continue
        nombre = os.path.relpath(ruta, DIR)
        if nombre in descartes:
            continue
        img = cv2.imread(ruta)
        if img is None or img.shape[:2] != (640, 480):
            continue
        m, dudoso = mascara_lineas(img, UMBRALES['real'], con_dudoso=True)
        s = mascara_red(m, p)
        if (s > 127).mean() < args.blanco_min:
            sin_carril += 1
            continue
        X.append(a_x(img, p)); S.append(s); Y.append([np.nan] * 4)
        W.append(255 - mascara_red(dudoso & (1 - m), p))
        N.append(nombre); T.append('robot')
        if args.revision and len(N) % 25 == 0:
            muestra.append((nombre, img, m))
    guardar(args.salida, X, S, Y, N, T, 'real', W)
    print('{} imágenes del robot ({} descartadas sin carril) -> {}'.format(
        len(X), sin_carril, os.path.relpath(args.salida, DIR)))
    if muestra:
        rev = os.path.join(DIR, 'capturas', 'revision_mascaras')
        os.makedirs(rev, exist_ok=True)
        for k in range(0, len(muestra), 48):
            hoja_revision(muestra[k:k + 48], os.path.join(rev, 'robot_{:03d}.jpg'.format(k // 48)))
        print('Hojas de revisión en capturas/revision_mascaras/robot_*.jpg')


if __name__ == '__main__':
    main()
