#!/usr/bin/env python3
"""
Práctica 3 — Conjunto de datos de la CNN del carril (cnn_carril.py).

Junta imágenes del simulador y del entorno real y les pone dos tipos de
etiqueta:

1. Regresión (solo simulación, con la pose del robot leída del simulador y el
   recorrido del guía como línea central del carril). Misma semántica y
   signos que la salida_suelo de percepcion_carril.py:
     desplazamiento  distancia con signo al centro del carril / semiancho
                     (> 0: robot a la derecha), / desplazamiento_max
     angulo          dirección del carril adelante (adelanto_ang_m) respecto
                     al rumbo del robot (> 0: el carril va hacia la derecha),
                     / angulo_max
     curvatura       curvatura media del carril entre curv_desde_m y
                     curv_hasta_m por delante (1/m, > 0 derecha),
                     / curvatura_max
     validez         1 si el robot está cerca del carril y mirando a lo largo
                     de él (|dc| <= valido_dc_max_m y |ángulo| <=
                     valido_angulo_max), 0 si no: la red aprende cuándo su
                     estimación no es fiable.
   Las imágenes reales y las de simulación sin pose no tienen regresión (NaN).

2. Segmentación de las líneas (todas las imágenes), semiautomática: máscara
   de blanco en HSV, quedándose con el blanco que queda entre asfalto por los
   dos lados (cierre morfológico del asfalto) y dentro de la alfombra
   (mascara_lineas). Así se quitan el cuerpo blanco del guía, los postes de
   las señales y el suelo de baldosas del aula. En las reales, el blanco
   dudoso (en la alfombra pero no marcado como línea) tiene peso 0 en la
   pérdida. Es una tarea auxiliar: obliga a la red a aprender dónde están las
   líneas también en las imágenes reales (mezcla de dominios).
   Las máscaras reales se revisan en las hojas de --revision; las imágenes
   mal etiquetadas se apuntan en capturas/descartes_mascaras.txt (un nombre
   por línea) y no se usan.

Uso (en el Mac, no necesita ROS):
    python3 cnn/dataset_carril.py                 # genera datos_cnn/*.npz
    python3 cnn/dataset_carril.py --revision      # + hojas de revisión de máscaras
"""

import argparse
import csv
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
sys.path.insert(0, DIR)
from percepcion_carril import ALTO_REF, ANCHO_REF, cargar_perfil, entrada_cnn  # noqa: E402

# Parámetros de las etiquetas (se guardan junto al modelo en modelos/cnn_carril.json)
ETIQUETAS = {
    'semiancho_m': 0.12,          # m (= semiancho_carril_m del perfil)
    'desplazamiento_max': 1.0,    # semianchos que corresponden a |salida| = 1
    'adelanto_ang_m': 0.15,       # m por delante del robot donde se mide el ángulo
    'angulo_max': 45.0,           # grados que corresponden a |salida| = 1
    'curv_desde_m': 0.05,         # m: tramo donde se mide la curvatura
    'curv_hasta_m': 0.45,
    'curvatura_max': 2.5,         # 1/m que corresponden a |salida| = 1 (radio 0,4 m)
    'valido_dc_max_m': 0.20,      # m
    'valido_angulo_max': 45.0,    # grados
}

# Umbrales de la máscara semiautomática por dominio (HSV, 0-255). Los reales
# salen de las fotos del aula (asfalto: V mediana 60, p95 91; líneas: V p5 179)
UMBRALES = {
    'sim': {'blanco_s_max': 40, 'blanco_v_min': 200, 'asfalto_s_max': 40, 'asfalto_v_max': 90},
    'real': {'blanco_s_max': 45, 'blanco_v_min': 175, 'asfalto_s_max': 55, 'asfalto_v_max': 115},
}
# Bandas de filas (fracción del alto) y longitud (px) del cierre del asfalto en
# cada una: tiene que tapar una línea (más ancha cuanto más cerca) pero no el
# cuerpo del guía ni el suelo del aula
BANDAS_CIERRE = [(0.0, 0.45, 41), (0.4, 0.65, 61), (0.6, 1.0, 91)]
ALFOMBRA_AREA_MIN = 0.02     # fracción de la imagen: manchas de asfalto que forman la pista
LINEA_AREA_MIN = 60          # px: manchas de línea más pequeñas se descartan


# ============================================================ recorrido
class Recorrido:
    """Recorrido del guía (cerrado) remuestreado cada 5 mm: s, x, z, rumbo."""

    def __init__(self, ruta, paso_mm=5.0):
        with open(ruta) as f:
            p = np.array([[float(r['x_mm']), float(r['z_mm'])] for r in csv.DictReader(f)])
        sep = np.r_[np.inf, np.hypot(*np.diff(p, axis=0).T)]
        p = p[sep > 1.0]
        p = np.vstack([p, p[:1]])                          # cerrado
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        self.L = s[-1]
        self.paso = paso_mm
        self.s = np.arange(0.0, self.L, paso_mm)
        self.x = np.interp(self.s, s, p[:, 0])
        self.z = np.interp(self.s, s, p[:, 1])
        # rumbo (grados, convención del simulador: atan2(dx, dz), > 0 giro a la
        # derecha) con una cuerda de ±10 cm para no depender de un segmento
        n = int(100 / paso_mm)
        dx = np.roll(self.x, -n) - np.roll(self.x, n)
        dz = np.roll(self.z, -n) - np.roll(self.z, n)
        self.th = np.unwrap(np.arctan2(dx, dz))           # rad

    def _i(self, s_mm):
        return int(round((s_mm % self.L) / self.paso)) % len(self.s)

    def rumbo(self, s_mm):
        return self.th[self._i(s_mm)]

    def proyectar(self, x, z):
        """(s en mm del punto más cercano, distancia con signo en m, > 0 derecha)."""
        d = np.hypot(self.x - x, self.z - z)
        i = int(np.argmin(d))
        t = self.th[i]
        # derecha de la dirección (sin t, cos t) es (cos t, -sin t)
        lado = (x - self.x[i]) * math.cos(t) - (z - self.z[i]) * math.sin(t)
        return self.s[i], math.copysign(d[i], lado) / 1000.0


def _ang(a):
    """Ángulo (rad) a (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def etiquetas(rec, x, z, rumbo_grados, e=ETIQUETAS):
    """[desplazamiento, angulo, curvatura, validez] normalizados."""
    s0, dc = rec.proyectar(x, z)
    rob = math.radians(rumbo_grados)
    ang = math.degrees(_ang(rec.rumbo(s0 + e['adelanto_ang_m'] * 1000) - rob))
    a, b = s0 + e['curv_desde_m'] * 1000, s0 + e['curv_hasta_m'] * 1000
    # rumbo sin desenrollar entre a y b (el recorrido es cerrado)
    curv = _ang(rec.rumbo(b) - rec.rumbo(a)) / ((b - a) / 1000.0)
    valido = float(abs(dc) <= e['valido_dc_max_m'] and abs(ang) <= e['valido_angulo_max'])
    return [float(np.clip(dc / e['semiancho_m'] / e['desplazamiento_max'], -1, 1)),
            float(np.clip(ang / e['angulo_max'], -1, 1)),
            float(np.clip(curv / e['curvatura_max'], -1, 1)),
            valido]


# ============================================================ máscara
def mascara_lineas(img_bgr, u, con_dudoso=False):
    """Máscara 0/1 de las líneas pintadas del carril (semiautomática).
    Con con_dudoso=True devuelve además la máscara del blanco dentro de la
    alfombra que NO se ha marcado como línea (puede ser una línea que el
    método no tapa, o el guía): en las imágenes reales no se penaliza.
    Una línea es blanco (HSV) que queda tapado al cerrar el asfalto
    (morfología) con un elemento horizontal o vertical algo más largo que el
    ancho de la línea: está entre asfalto por los dos lados. El cuerpo blanco
    del guía, los postes y el suelo del aula son más anchos o no están entre
    asfalto y no se tapan. Además, solo cuenta lo que está dentro de la
    alfombra (manchas grandes de asfalto): así no entran los huecos de suelo
    entre las patas negras de las sillas."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    blanco = ((s <= u['blanco_s_max']) & (v >= u['blanco_v_min'])).astype(np.uint8)
    asfalto = ((s <= u['asfalto_s_max']) & (v <= u['asfalto_v_max'])).astype(np.uint8)
    asfalto = cv2.morphologyEx(asfalto, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    alto = img_bgr.shape[0]
    # alfombra: manchas grandes de asfalto, cerradas para incluir sus líneas
    n, comp, est, _ = cv2.connectedComponentsWithStats(asfalto, connectivity=8)
    grandes = np.flatnonzero(est[:, 4] >= ALFOMBRA_AREA_MIN * asfalto.size)
    alfombra = np.isin(comp, grandes[grandes > 0]).astype(np.uint8)
    alfombra = cv2.morphologyEx(alfombra, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    lineas = np.zeros_like(blanco)
    for f0, f1, L in BANDAS_CIERRE:
        y0, y1 = int(f0 * alto), int(f1 * alto)
        a0, a1 = max(y0 - L, 0), min(y1 + L, alto)          # margen para el cierre
        banda = asfalto[a0:a1]
        tapado = (cv2.morphologyEx(banda, cv2.MORPH_CLOSE, np.ones((1, L), np.uint8))
                  | cv2.morphologyEx(banda, cv2.MORPH_CLOSE, np.ones((L, 1), np.uint8)))
        lineas[y0:y1] |= tapado[y0 - a0:y1 - a0] & blanco[y0:y1]
    lineas &= alfombra
    lineas = cv2.morphologyEx(lineas, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, comp, est, _ = cv2.connectedComponentsWithStats(lineas, connectivity=8)
    buenas = np.flatnonzero(est[:, 4] >= LINEA_AREA_MIN)
    lineas = np.isin(comp, buenas[buenas > 0]).astype(np.uint8)
    if not con_dudoso:
        return lineas
    dudoso = cv2.dilate(blanco & alfombra & (1 - lineas), np.ones((5, 5), np.uint8))
    return lineas, dudoso


def mascara_red(mascara, p):
    """Máscara a la resolución de salida de la red (1/4 de la entrada),
    recortada igual que la imagen: valores en [0, 255] (blandos)."""
    if mascara.shape[:2] != (ALTO_REF, ANCHO_REF):
        mascara = cv2.resize(mascara, (ANCHO_REF, ALTO_REF), interpolation=cv2.INTER_NEAREST)
    y0, y1 = p['cnn_recorte_y']
    an, al = p['cnn_entrada']
    m = cv2.resize(mascara[y0:y1].astype(np.float32), (an // 4, al // 4),
                   interpolation=cv2.INTER_AREA)
    return np.clip(m * 255.0, 0, 255).astype(np.uint8)


# ============================================================ fuentes
def a_480x640(img):
    """Lleva una imagen de cualquier tamaño a 480x640 (3:4 vertical).
    Con otra proporción (vídeos 9:16) se recorta por arriba: lo de abajo es
    el suelo cercano, lo que importa."""
    h, w = img.shape[:2]
    if abs(h / w - 4 / 3) > 0.02:
        if h / w > 4 / 3:
            img = img[h - int(round(w * 4 / 3)):]
        else:
            nw = int(round(h * 3 / 4))
            img = img[:, (w - nw) // 2:(w - nw) // 2 + nw]
    return cv2.resize(img, (ANCHO_REF, ALTO_REF), interpolation=cv2.INTER_AREA)


def fuentes_sim_con_pose():
    """[(carpeta, filas de verdad.csv)] de capturas de simulación con pose."""
    out = []
    for ruta in sorted(glob.glob(os.path.join(DIR, 'capturas', '*', 'verdad.csv'))):
        with open(ruta) as f:
            filas = list(csv.DictReader(f))
        if filas and 'rumbo_grados' in filas[0]:
            out.append((os.path.dirname(ruta), filas))
    return out


def imagenes_reales(cada_s=0.5):
    """[(nombre, imagen 480x640)] de capturas/fotos_real: fotos y fotogramas
    de los vídeos (uno cada cada_s segundos)."""
    carpeta = os.path.join(DIR, 'capturas', 'fotos_real')
    out = []
    for ruta in sorted(glob.glob(os.path.join(carpeta, '*'))):
        ext = os.path.splitext(ruta)[1].lower()
        base = os.path.basename(ruta)
        if ext in ('.jpg', '.jpeg', '.png'):
            img = cv2.imread(ruta)
            if img is not None:
                out.append((base, a_480x640(img)))
        elif ext in ('.mp4', '.mov'):
            cap = cv2.VideoCapture(ruta)
            paso = max(int(round(cap.get(cv2.CAP_PROP_FPS) * cada_s)), 1)
            i = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                if i % paso == 0:
                    out.append(('{}#{:05d}'.format(base, i), a_480x640(img)))
                i += 1
    return out


def leer_descartes():
    ruta = os.path.join(DIR, 'capturas', 'descartes_mascaras.txt')
    if not os.path.exists(ruta):
        return set()
    with open(ruta) as f:
        return {l.strip() for l in f if l.strip() and not l.startswith('#')}


def hoja_revision(muestras, ruta, columnas=8):
    """Hoja de miniaturas con la máscara en rojo y el nombre."""
    ims = []
    for nombre, img, m in muestras:
        o = img.copy()
        o[m > 0] = (0, 0, 255)
        o = cv2.resize(o, (180, 240))
        cv2.putText(o, nombre[-22:], (3, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 3)
        cv2.putText(o, nombre[-22:], (3, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        ims.append(o)
    while len(ims) % columnas:
        ims.append(np.zeros_like(ims[0]))
    filas = [np.hstack(ims[i:i + columnas]) for i in range(0, len(ims), columnas)]
    cv2.imwrite(ruta, np.vstack(filas))


def guardar(ruta, X, S, Y, nombres, tipos, dominio, W=None):
    """W: peso de cada píxel de la máscara (0-255; None = todos 255)."""
    W = np.full((len(S),) + np.shape(S[0]), 255, np.uint8) if W is None else np.array(W, np.uint8)
    np.savez_compressed(ruta, X=np.array(X, np.uint8), S=np.array(S, np.uint8), W=W,
                        Y=np.array(Y, np.float32), nombres=np.array(nombres),
                        tipos=np.array(tipos), dominio=dominio)
    print('  {} -> {} imágenes'.format(os.path.relpath(ruta, DIR), len(X)))


def a_x(img, p):
    """Entrada de la red como uint8 HWC (RGB), con la MISMA función que en ejecución."""
    return (entrada_cnn(img, p)[0].transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--salida', default=os.path.join(DIR, 'datos_cnn'))
    ap.add_argument('--revision', action='store_true',
                    help='hojas de revisión de las máscaras (reales y una muestra de simulación)')
    args = ap.parse_args()
    perfil = cargar_perfil(args.perfil)
    p = perfil['carril']
    rec = Recorrido(os.path.join(DIR, perfil['entrenamiento']['recorrido']))
    os.makedirs(args.salida, exist_ok=True)
    rev = os.path.join(DIR, 'capturas', 'revision_mascaras')
    if args.revision:
        os.makedirs(rev, exist_ok=True)
    descartes = leer_descartes()

    # --- simulación con pose: regresión + máscara
    fuentes = fuentes_sim_con_pose()
    # Poses del conjunto de prueba (capturas/curvas): si otra carpeta repite
    # una de esas poses (p. ej. capturas/pan con pan 0), esa imagen solo se usa
    # para segmentación, para que la prueba no tenga imágenes vistas.
    poses_prueba = np.array([[float(r['x_mm']), float(r['z_mm'])]
                             for c, fs in fuentes if os.path.basename(c) == 'curvas'
                             for r in fs] or np.zeros((0, 2)))
    for carpeta, filas in fuentes:
        nombre_f = os.path.basename(carpeta)
        repetidas = 0
        X, S, Y, N, T, muestra = [], [], [], [], [], []
        for r in filas:
            if r.get('colocado', '1') != '1':
                continue
            img = cv2.imread(os.path.join(carpeta, r['imagen']))
            if img is None:
                continue
            m = mascara_lineas(img, UMBRALES['sim'])
            pan = float(r.get('pan_grados', 0) or 0)
            xz = np.array([float(r['x_mm']), float(r['z_mm'])])
            de_prueba = (nombre_f != 'curvas' and len(poses_prueba)
                         and np.min(np.linalg.norm(poses_prueba - xz, axis=1)) < 20.0)
            repetidas += int(bool(de_prueba))
            y = (etiquetas(rec, xz[0], xz[1], float(r['rumbo_grados']))
                 if pan == 0 and not de_prueba else [np.nan] * 4)   # con pan la cámara no mira al frente
            X.append(a_x(img, p)); S.append(mascara_red(m, p)); Y.append(y)
            N.append(r['imagen']); T.append(r.get('tipo', ''))
            if args.revision and len(muestra) < 48 and len(N) % 7 == 0:
                muestra.append((r['imagen'], img, m))
        if repetidas:
            print('  {}: {} imágenes en poses de la prueba -> solo segmentación'.format(nombre_f, repetidas))
        guardar(os.path.join(args.salida, 'sim_' + nombre_f + '.npz'), X, S, Y, N, T, 'sim')
        if muestra:
            hoja_revision(muestra, os.path.join(rev, 'sim_' + nombre_f + '.jpg'))

    # --- simulación sin pose (capturas antiguas): solo máscara
    X, S, Y, N, T = [], [], [], [], []
    for d in ('sim1', 'tilt100', 'tilt105'):
        for ruta in sorted(glob.glob(os.path.join(DIR, 'capturas', d, '*.png'))):
            img = cv2.imread(ruta)
            X.append(a_x(img, p)); S.append(mascara_red(mascara_lineas(img, UMBRALES['sim']), p))
            Y.append([np.nan] * 4); N.append(d + '/' + os.path.basename(ruta)); T.append('')
    if X:
        guardar(os.path.join(args.salida, 'sim_sin_pose.npz'), X, S, Y, N, T, 'sim')

    # --- reales: solo máscara
    X, S, Y, N, T, W, muestra = [], [], [], [], [], [], []
    for nombre, img in imagenes_reales():
        if nombre in descartes:
            continue
        m, dudoso = mascara_lineas(img, UMBRALES['real'], con_dudoso=True)
        X.append(a_x(img, p)); S.append(mascara_red(m, p)); Y.append([np.nan] * 4)
        W.append(255 - mascara_red(dudoso & (1 - m), p))
        N.append(nombre); T.append('')
        if args.revision:
            muestra.append((nombre, img, m))
    guardar(os.path.join(args.salida, 'real.npz'), X, S, Y, N, T, 'real', W)
    if args.revision:
        for k in range(0, len(muestra), 48):
            hoja_revision(muestra[k:k + 48], os.path.join(rev, 'real_{:03d}.jpg'.format(k // 48)))
        print('Hojas de revisión en', os.path.relpath(rev, DIR))

    with open(os.path.join(args.salida, 'etiquetas.json'), 'w') as f:
        json.dump({'etiquetas': ETIQUETAS, 'umbrales': UMBRALES}, f, indent=2)


if __name__ == '__main__':
    main()
