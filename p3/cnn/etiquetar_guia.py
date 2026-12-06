#!/usr/bin/env python3
"""
Práctica 3 — Etiquetador de la caja del Robobo guía en las imágenes reales
(capturas/fotos_real: fotos y fotogramas de los vídeos), para cnn_guia.py.

Cada imagen se muestra ya llevada a 480x640 (la misma transformación que
usa el entrenamiento, dataset_carril.a_480x640), y la caja se guarda en
píxeles de esa imagen en capturas/fotos_real/cajas_guia.csv:
    imagen, estado, x0, y0, x1, y1
    estado = guia (con caja) | sin_guia (no se ve el guía) | dudosa (no se usa)

Controles (con la ventana seleccionada):
    arrastrar con el ratón   dibujar la caja del guía (se puede rehacer)
    Intro o espacio          guardar la caja y pasar a la siguiente
    n                        no se ve el guía (ejemplo negativo)
    d                        dudosa: no se usa en el entrenamiento
    b                        volver a la imagen anterior
    q o Esc                  salir (lo hecho queda guardado)

Criterio de la caja: el robot guía entero (base y móvil), lo más ajustada
posible. Si está cortado por el borde de la imagen, la caja llega hasta el
borde. Si se ve menos de la mitad del guía, mejor "d".

Se puede interrumpir y continuar: al volver a lanzarlo empieza por la primera
imagen sin etiquetar (con --todas revisa también las etiquetadas).

En el Mac (no en el contenedor):
    python3 cnn/etiquetar_guia.py
"""

import argparse
import csv
import os
import sys

import cv2

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
sys.path.insert(0, DIR)
from dataset_carril import imagenes_reales  # noqa: E402

CADA_VIDEO_S = 1.0      # s entre fotogramas de los vídeos (lo mismo en cnn_guia.py)
RUTA = os.path.join(DIR, 'capturas', 'fotos_real', 'cajas_guia.csv')
CAMPOS = ['imagen', 'estado', 'x0', 'y0', 'x1', 'y1']


def leer_cajas(ruta=RUTA):
    """{imagen: fila} del CSV de etiquetas (vacío si no existe)."""
    if not os.path.exists(ruta):
        return {}
    with open(ruta) as f:
        return {r['imagen']: r for r in csv.DictReader(f)}


def guardar_cajas(cajas, ruta=RUTA):
    tmp = ruta + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        for r in cajas.values():
            w.writerow({k: r.get(k, '') for k in CAMPOS})
    os.replace(tmp, ruta)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--todas', action='store_true', help='empezar por la primera, aunque esté hecha')
    ap.add_argument('--escala', type=float, default=1.2, help='zoom de la ventana')
    args = ap.parse_args()

    imagenes = imagenes_reales(cada_s=CADA_VIDEO_S)
    cajas = leer_cajas()
    print('{} imágenes; {} ya etiquetadas'.format(len(imagenes), len(cajas)))
    i = 0
    if not args.todas:
        while i < len(imagenes) and imagenes[i][0] in cajas:
            i += 1

    est = {'p0': None, 'p1': None, 'arrastrando': False}
    k_esc = args.escala

    def raton(evento, x, y, flags, _):
        x, y = int(x / k_esc), int(y / k_esc)
        if evento == cv2.EVENT_LBUTTONDOWN:
            est.update(p0=(x, y), p1=(x, y), arrastrando=True)
        elif evento == cv2.EVENT_MOUSEMOVE and est['arrastrando']:
            est['p1'] = (x, y)
        elif evento == cv2.EVENT_LBUTTONUP and est['arrastrando']:
            est.update(p1=(x, y), arrastrando=False)

    ventana = 'guia  [arrastrar: caja | Intro: guardar | n: sin guia | d: dudosa | b: atras | q: salir]'
    cv2.namedWindow(ventana, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(ventana, raton)

    while 0 <= i < len(imagenes):
        nombre, img = imagenes[i]
        previa = cajas.get(nombre)
        if previa and previa['estado'] == 'guia':
            est.update(p0=(int(float(previa['x0'])), int(float(previa['y0']))),
                       p1=(int(float(previa['x1'])), int(float(previa['y1']))))
        else:
            est.update(p0=None, p1=None)
        est['arrastrando'] = False
        while True:
            vista = img.copy()
            if est['p0'] and est['p1']:
                cv2.rectangle(vista, est['p0'], est['p1'], (0, 255, 0), 2)
            texto = '{}/{}  {}'.format(i + 1, len(imagenes), nombre[-28:])
            if previa:
                texto += '  [{}]'.format(previa['estado'])
            cv2.putText(vista, texto, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(vista, texto, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow(ventana, cv2.resize(vista, None, fx=k_esc, fy=k_esc))
            tecla = cv2.waitKey(30) & 0xFF
            if tecla in (13, 10, 32):                       # Intro / espacio
                if est['p0'] and est['p1']:
                    (xa, ya), (xb, yb) = est['p0'], est['p1']
                    x0, x1 = sorted((max(0, min(479, xa)), max(0, min(479, xb))))
                    y0, y1 = sorted((max(0, min(639, ya)), max(0, min(639, yb))))
                    if x1 - x0 >= 5 and y1 - y0 >= 5:
                        cajas[nombre] = {'imagen': nombre, 'estado': 'guia',
                                         'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1}
                        break
                print('  dibuja primero la caja (o "n" si no hay guía)')
            elif tecla == ord('n'):
                cajas[nombre] = {'imagen': nombre, 'estado': 'sin_guia'}
                break
            elif tecla == ord('d'):
                cajas[nombre] = {'imagen': nombre, 'estado': 'dudosa'}
                break
            elif tecla == ord('b'):
                i -= 2
                break
            elif tecla in (ord('q'), 27):
                guardar_cajas(cajas)
                cv2.destroyAllWindows()
                print('Guardado en', RUTA, '({} etiquetadas)'.format(len(cajas)))
                return
        guardar_cajas(cajas)
        i = max(i + 1, 0)

    cv2.destroyAllWindows()
    n = {e: sum(r['estado'] == e for r in cajas.values()) for e in ('guia', 'sin_guia', 'dudosa')}
    print('Terminado: {} con guía, {} sin guía, {} dudosas -> {}'.format(
        n['guia'], n['sin_guia'], n['dudosa'], RUTA))


if __name__ == '__main__':
    main()
