#!/usr/bin/env python3
"""
Práctica 3 — Detector YOLO (Ultralytics, YOLO11n) del Robobo guía, como
alternativa a la CNN propia (cnn_guia.py). En el Mac (no en el contenedor).

Datos: las fotos reales etiquetadas con etiquetar_guia.py
(capturas/fotos_real/cajas_guia.csv: caja del robot entero o "sin_guia").
La separación entrenamiento/validación es LA MISMA que la de cnn_guia.py
(cargar_datos con la misma semilla y frac_val), para comparar las dos redes
sobre las mismas imágenes de validación.

    python3 cnn/yolo_guia.py --preparar     # datos_cnn/yolo_guia/ (formato YOLO)
    python3 cnn/yolo_guia.py --entrenar     # modelos/yolo_guia/ (pesos y curvas)
    python3 cnn/yolo_guia.py --evaluar      # YOLO vs CNN propia en validación real
    python3 cnn/yolo_guia.py --exportar     # modelos/yolo_guia.onnx (para cv2.dnn)
"""

import argparse
import csv
import json
import os
import shutil
import sys
from types import SimpleNamespace

import cv2
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
sys.path.insert(0, DIR)
sys.path.insert(0, os.path.join(DIR, 'cnn'))
from dataset_carril import imagenes_reales  # noqa: E402
from etiquetar_guia import CADA_VIDEO_S, leer_cajas  # noqa: E402

DATOS = os.path.join(DIR, 'datos_cnn', 'yolo_guia')
SALIDA = os.path.join(DIR, 'modelos', 'yolo_guia')
IMGSZ = 320


def nombre_archivo(n):
    """Nombre de imagen (o vídeo#fotograma) -> nombre de archivo sin espacios."""
    return ''.join(c if c.isalnum() else '_' for c in n) + '.jpg'


def separacion_cnn():
    """Nombres de validación real de cnn_guia.py (misma semilla y fracción)."""
    import cnn_guia
    a = SimpleNamespace(datos=os.path.join(DIR, 'datos_cnn'), semilla=0, frac_val=0.15)
    d = cnn_guia.cargar_datos(a)
    return set(d['real']['N'][d['real']['val']].tolist())


def preparar(args):
    cajas = leer_cajas()
    val = separacion_cnn()
    if os.path.exists(DATOS):
        shutil.rmtree(DATOS)
    for parte in ('train', 'val'):
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(DATOS, sub, parte))
    n = {'train': [0, 0], 'val': [0, 0]}
    lista_val = []
    for nombre, img in imagenes_reales(cada_s=CADA_VIDEO_S):
        r = cajas.get(nombre)
        if r is None or r['estado'] not in ('guia', 'sin_guia'):
            continue
        parte = 'val' if nombre in val else 'train'
        f = nombre_archivo(nombre)
        cv2.imwrite(os.path.join(DATOS, 'images', parte, f), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h, w = img.shape[:2]
        with open(os.path.join(DATOS, 'labels', parte, f[:-4] + '.txt'), 'w') as fl:
            if r['estado'] == 'guia':
                x0, y0, x1, y1 = (float(r[k]) for k in ('x0', 'y0', 'x1', 'y1'))
                fl.write('0 {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(
                    (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
        n[parte][0 if r['estado'] == 'guia' else 1] += 1
        if parte == 'val':
            lista_val.append(nombre)
    with open(os.path.join(DATOS, 'guia.yaml'), 'w') as f:
        f.write('path: {}\ntrain: images/train\nval: images/val\nnames:\n  0: robobo\n'.format(DATOS))
    with open(os.path.join(DATOS, 'val.json'), 'w') as f:
        json.dump(lista_val, f, ensure_ascii=False, indent=1)
    for parte in n:
        print('{}: {} con guía, {} sin guía'.format(parte, *n[parte]))


def entrenar(args):
    from ultralytics import YOLO
    m = YOLO(args.base)
    m.train(data=os.path.join(DATOS, 'guia.yaml'), imgsz=IMGSZ, epochs=args.epocas,
            batch=16, device=args.dispositivo, project=os.path.dirname(SALIDA),
            name=os.path.basename(SALIDA), exist_ok=True, seed=0, patience=40,
            # aumentos: el guía se ve de lado, cortado, con poca luz; el volteo
            # horizontal es válido (el robot es simétrico)
            fliplr=0.5, degrees=5, scale=0.5, translate=0.15, hsv_v=0.5, hsv_s=0.6,
            mosaic=1.0, close_mosaic=10, plots=True, verbose=False)


def ruta_pesos():
    return os.path.join(SALIDA, 'weights', 'best.pt')


def detectar_yolo(modelo, img, umbral):
    """Mejor caja (confianza, x0, y0, x1, y1 en px) o None."""
    r = modelo.predict(img, imgsz=IMGSZ, conf=umbral, verbose=False)[0]
    if len(r.boxes) == 0:
        return None
    k = int(r.boxes.conf.argmax())
    return (float(r.boxes.conf[k]),) + tuple(float(v) for v in r.boxes.xyxy[k])


def evaluar(args):
    """YOLO y CNN propia sobre las MISMAS imágenes de validación real.
    Métricas: detección (guía visto cuando está, falsos positivos cuando no),
    error de la x del centro y, en YOLO, error de ancho y del borde inferior
    respecto a la caja a mano."""
    from ultralytics import YOLO
    from percepcion_carril import cargar_perfil
    from percepcion_guia import detectar_guia_cnn
    pg = cargar_perfil(os.path.join(DIR, 'perfiles', 'perfil_real.json'))['guia']
    yolo = YOLO(ruta_pesos())
    cajas = leer_cajas()
    val = set(json.load(open(os.path.join(DATOS, 'val.json'))))
    filas = []
    for nombre, img in imagenes_reales(cada_s=CADA_VIDEO_S):
        if nombre not in val:
            continue
        r = cajas[nombre]
        h, w = img.shape[:2]
        hay = r['estado'] == 'guia'
        if hay:
            x0, y0, x1, y1 = (float(r[k]) for k in ('x0', 'y0', 'x1', 'y1'))
        c = detectar_guia_cnn(img, pg)
        y = detectar_yolo(yolo, img, 0.05)
        fila = dict(imagen=nombre, hay=int(hay),
                    cnn_conf=c['confianza'], cnn_cx=c['cx'],
                    yolo_conf=y[0] if y else 0.0,
                    yolo_cx=(y[1] + y[3]) / 2 / w if y else np.nan,
                    yolo_w=(y[3] - y[1]) / w if y else np.nan,
                    yolo_y1=y[4] / h if y else np.nan)
        if hay:
            fila.update(cx=(x0 + x1) / 2 / w, ancho=(x1 - x0) / w, y1=y1 / h)
        filas.append(fila)
    os.makedirs(SALIDA, exist_ok=True)
    ruta = os.path.join(SALIDA, 'evaluacion_val_real.csv')
    with open(ruta, 'w', newline='') as f:
        campos = sorted({k for fl in filas for k in fl})
        wr = csv.DictWriter(f, fieldnames=campos)
        wr.writeheader()
        wr.writerows(filas)
    pos = [f for f in filas if f['hay']]
    neg = [f for f in filas if not f['hay']]
    print('Validación real: {} con guía, {} sin guía (detalle en {})'.format(len(pos), len(neg), ruta))
    for umbral_cnn, umbral_yolo in [(pg['cnn_umbral'], args.umbral)]:
        for red, conf, cx, u in [('CNN propia', 'cnn_conf', 'cnn_cx', umbral_cnn),
                                 ('YOLO', 'yolo_conf', 'yolo_cx', umbral_yolo)]:
            tp = [f for f in pos if f[conf] >= u]
            fp = [f for f in neg if f[conf] >= u]
            ex = [abs(f[cx] - f['cx']) * 2 for f in tp]    # en unidades de la x de la política (-1..1)
            print('  {:10s} (umbral {:.2f}): ve al guía {}/{} ({:.0f} %), falsos positivos {}/{}, '
                  'error |x| mediana {:.3f} p90 {:.3f}'.format(
                      red, u, len(tp), len(pos), 100 * len(tp) / max(len(pos), 1), len(fp), len(neg),
                      np.median(ex) if ex else np.nan, np.percentile(ex, 90) if ex else np.nan))
    tp = [f for f in pos if f['yolo_conf'] >= args.umbral]
    if tp:
        ew = [f['yolo_w'] / f['ancho'] for f in tp]
        ey = [abs(f['yolo_y1'] - f['y1']) * 640 for f in tp]
        print('  YOLO: ancho / ancho a mano mediana {:.2f} [p10 {:.2f} - p90 {:.2f}]; '
              'borde inferior |error| mediana {:.0f} px, p90 {:.0f} px'.format(
                  np.median(ew), np.percentile(ew, 10), np.percentile(ew, 90),
                  np.median(ey), np.percentile(ey, 90)))


def exportar(args):
    from ultralytics import YOLO
    m = YOLO(ruta_pesos())
    ruta = m.export(format='onnx', imgsz=IMGSZ, opset=12, simplify=True, dynamic=False)
    destino = os.path.join(DIR, 'modelos', 'yolo_guia.onnx')
    shutil.copy(ruta, destino)
    print('ONNX en', destino)
    # comprobación con cv2.dnn (lo que usaría el contenedor) y tiempo por imagen
    import time
    red = cv2.dnn.readNetFromONNX(destino)
    x = np.random.rand(1, 3, IMGSZ, IMGSZ).astype(np.float32)
    red.setInput(x)
    red.forward()
    t = time.time()
    for _ in range(20):
        red.setInput(x)
        out = red.forward()
    print('cv2.dnn: salida {}, {:.1f} ms por imagen'.format(out.shape, (time.time() - t) / 20 * 1000))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = ap.add_mutually_exclusive_group(required=True)
    modo.add_argument('--preparar', action='store_true')
    modo.add_argument('--entrenar', action='store_true')
    modo.add_argument('--evaluar', action='store_true')
    modo.add_argument('--exportar', action='store_true')
    ap.add_argument('--base', default='yolo11n.pt', help='pesos de partida (COCO)')
    ap.add_argument('--epocas', type=int, default=100)
    ap.add_argument('--dispositivo', default='mps')
    ap.add_argument('--umbral', type=float, default=0.5)
    args = ap.parse_args()
    if args.preparar:
        preparar(args)
    elif args.entrenar:
        entrenar(args)
    elif args.evaluar:
        evaluar(args)
    else:
        exportar(args)


if __name__ == '__main__':
    main()
