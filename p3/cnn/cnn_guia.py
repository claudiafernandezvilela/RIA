#!/usr/bin/env python3
"""
Práctica 3 — CNN propia para detectar al Robobo guía: conjunto de datos,
entrenamiento, exportación a ONNX y evaluación.

Por qué: en el robot real, detected_object (el modelo preentrenado del
móvil) no ve al guía en muchas posiciones, detecta otras cosas y da
confianzas bajas. El enunciado (2.2) valora entrenar un detector propio.

Qué da la red: lo mismo que la percepción con la que se entrenó la política
(percepcion_guia.py): si se ve al guía, su posición horizontal y su ancho
aparente, con la MISMA escala que detected_object en el simulador. Así se
cambia de detector en el perfil (guia.metodo = "cnn") sin reentrenar SAC.

Red (entrada 3x160x120, imagen completa):
  - codificador convolucional, paso 8 -> mapa de 15 columnas x 20 filas;
  - se resume cada columna (máximo y media en vertical) y se añade el
    contexto global (media de todo el mapa);
  - cabeza 1D por columna: calor (¿el centro del guía está en esta
    columna?), desfase del centro dentro de la columna y ancho del guía.
  Se decodifica tomando la columna de calor máximo (decodificar_guia en
  percepcion_guia.py): confianza = calor, cx = (j + desfase) / 15, w = ancho.
  Al ser convolucional en horizontal, lo aprendido en una zona de la imagen
  vale en las demás (importante con pocas imágenes reales).

Datos:
  - Simulación (capturar_dataset_guia.py): imagen + detected_object. Visible
    si hay detección "robobo" con confianza >= confianza_min y ancho >=
    ancho_min_px; sin detección, no visible. Se IGNORAN las dudosas:
    detección con confianza baja, o sin detección pero con el guía delante
    según la verdad del simulador (|rumbo| < 22° y < 1,5 m: fallo o alcance del detector
    del simulador; información privilegiada solo para limpiar etiquetas).
  - Real (capturas/fotos_real, cajas de etiquetar_guia.py).
  Aumentos: recortes con zoom de las reales (el guía cambia de posición y de
  tamaño, o queda fuera: ejemplos negativos con fondos reales), volteo
  horizontal de todas, y de aspecto (cnn_carril.aumentar).

En el Mac (PyTorch; no hace falta en el contenedor):
    python3 cnn/cnn_guia.py --preparar          # datos_cnn/guia_*.npz
    python3 cnn/cnn_guia.py --entrenar          # modelos/cnn_guia.{pt,onnx,json}
    python3 cnn/cnn_guia.py --evaluar           # figuras/cnn_guia_*.png
"""

import argparse
import csv
import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
sys.path.insert(0, DIR)
from dataset_carril import imagenes_reales  # noqa: E402
from etiquetar_guia import CADA_VIDEO_S, leer_cajas  # noqa: E402
from percepcion_carril import cargar_perfil  # noqa: E402
from percepcion_guia import (ALMACEN, ALTO_REF, ANCHO_REF, decodificar_guia,  # noqa: E402
                             detectar_guia_cnn, entrada_guia)

ENTRADA = (120, 160)        # px (ancho, alto) de la red
COLUMNAS = 15               # ENTRADA[0] / 8


# ================================================================== datos
def _a_almacen(img):
    if img.shape[:2] != (ALTO_REF, ANCHO_REF):
        img = cv2.resize(img, (ANCHO_REF, ALTO_REF), interpolation=cv2.INTER_AREA)
    return cv2.resize(img, ALMACEN, interpolation=cv2.INTER_AREA)


def preparar(args):
    pg = cargar_perfil(args.perfil)['guia']
    os.makedirs(args.datos, exist_ok=True)

    # --- simulación: etiqueta = detected_object (visible y x) y ancho según la
    # distancia real. El ancho de la caja de detected_object en el simulador es
    # muy irregular (a la misma distancia varía x3: p10-p90 de 61 a 263 px entre
    # 0,45 y 0,5 m) y la red, al promediarlo, daba casi el mismo tamaño de 0,35
    # a 0,6 m: la política no distinguía la distancia (c4_cnn2_cero se pegaba al
    # guía o se quedaba parada lejos). Con --ancho distancia la etiqueta es
    # K / distancia, con K = mediana de ancho_px · distancia en las detecciones
    # centradas: la MISMA escala media que detected_object, pero monótona.
    # Información privilegiada solo para la etiqueta, nunca en la observación.
    fuentes = []
    for ruta in sorted(glob.glob(os.path.join(DIR, 'capturas', '*', 'verdad_guia.csv'))):
        with open(ruta) as f:
            fuentes.append((os.path.dirname(ruta), list(csv.DictReader(f))))
    prod = []
    for _, filas in fuentes:
        for r in filas:
            try:
                if (r['detectado'] == '1' and float(r['confianza']) >= pg['confianza_min']
                        and 0.25 < float(r['cx']) < 0.75 and float(r['ancho_px']) >= pg['ancho_min_px']):
                    prod.append(float(r['ancho_px']) * float(r['dist_m']))
            except ValueError:
                pass
    K = float(np.median(prod)) if prod else float('nan')
    print('Ancho del guía en simulación: K = mediana(ancho_px · distancia) = {:.1f} px·m ({} detecciones '
          'centradas) -> tamaño = {:.2f} a 0,45 m'.format(K, len(prod), K / 0.45 / pg['ancho_ref_px']))
    X, Y, N, D = [], [], [], []
    cuenta = {'visible': 0, 'no visible': 0, 'ignorada': 0}
    for carpeta, filas in fuentes:
        for r in filas:
            img = cv2.imread(os.path.join(carpeta, r['imagen']))
            if img is None:
                continue
            det = r['detectado'] == '1' and r['etiqueta'] == pg.get('etiqueta', 'robobo')
            if det:
                conf, ancho = float(r['confianza']), float(r['ancho_px'])
                if conf >= pg['confianza_min'] and ancho >= pg['ancho_min_px']:
                    w = float(r['w'])
                    try:
                        dist = float(r['dist_m'])
                    except ValueError:
                        dist = float('nan')
                    if args.ancho == 'distancia' and np.isfinite(dist) and dist > 0:
                        w = min(K / dist, ANCHO_REF) / ANCHO_REF
                    y = [1.0, float(r['cx']), w, 1.0]
                    cuenta['visible'] += 1
                else:
                    y = [0.0, 0.0, 0.0, 0.0]
                    cuenta['ignorada'] += 1
            else:
                # sin detección con el guía delante y a < 1,5 m: el detector del
                # simulador lo pierde a partir de ~1,2 m (de forma irregular)
                # o falla; no se enseña a la red que ahí "no hay guía"
                try:
                    delante = abs(float(r['rumbo_grados'])) < 22 and float(r['dist_m']) < 1.5
                except ValueError:
                    delante = False
                y = [0.0, 0.0, 0.0, 0.0 if delante else 1.0]
                cuenta['ignorada' if delante else 'no visible'] += 1
            X.append(_a_almacen(img)[:, :, ::-1])
            Y.append(y)
            N.append(os.path.basename(carpeta) + '/' + r['imagen'])
            try:
                D.append(float(r['dist_m']))
            except ValueError:
                D.append(float('nan'))
    if X:
        np.savez_compressed(os.path.join(args.datos, 'guia_sim.npz'), X=np.array(X, np.uint8),
                            Y=np.array(Y, np.float32), N=np.array(N), D=np.array(D, np.float32),
                            K=np.float32(K))
        print('Simulación: {} imágenes ({visible} visibles, {no visible} sin guía, {ignorada} ignoradas)'
              .format(len(X), **cuenta))
    else:
        print('Simulación: no hay capturas (capturas/*/verdad_guia.csv)')

    # --- real: cajas de etiquetar_guia.py
    cajas = leer_cajas()
    X, B, N = [], [], []
    for nombre, img in imagenes_reales(cada_s=CADA_VIDEO_S):
        r = cajas.get(nombre)
        if r is None or r['estado'] == 'dudosa':
            continue
        if r['estado'] == 'guia':
            b = [1.0, float(r['x0']) / ANCHO_REF, float(r['y0']) / ALTO_REF,
                 float(r['x1']) / ANCHO_REF, float(r['y1']) / ALTO_REF]
        else:
            b = [0.0, 0.0, 0.0, 0.0, 0.0]
        X.append(_a_almacen(img)[:, :, ::-1])
        B.append(b)
        N.append(nombre)
    if X:
        B = np.array(B, np.float32)
        np.savez_compressed(os.path.join(args.datos, 'guia_real.npz'), X=np.array(X, np.uint8),
                            B=B, N=np.array(N))
        print('Real: {} imágenes etiquetadas ({} con guía, {} sin guía)'.format(
            len(X), int(B[:, 0].sum()), int((B[:, 0] == 0).sum())))
    else:
        print('Real: no hay imágenes etiquetadas (python3 cnn/etiquetar_guia.py)')


def grupos_real(nombres):
    """Grupo de cada imagen real para separar entrenamiento y validación sin
    fugas: cada foto es su propio grupo; los fotogramas de un vídeo, en
    bloques de 10 s seguidos."""
    out = []
    for n in nombres:
        if '#' in n:
            base, fr = n.split('#')
            out.append('{}#{}'.format(base, int(fr) // 300))
        else:
            out.append(n)
    return np.array(out)


def separar(n, frac_val, rng, grupos=None):
    if grupos is None:
        grupos = np.arange(n).astype(str)
    unicos = np.unique(grupos)
    val_g = set(rng.choice(unicos, max(1, int(round(frac_val * len(unicos)))), replace=False))
    val = np.array([g in val_g for g in grupos])
    return np.where(~val)[0], np.where(val)[0]


def cargar_datos(args):
    rng = np.random.default_rng(args.semilla)
    d = {}
    ruta = os.path.join(args.datos, 'guia_sim.npz')
    if os.path.exists(ruta):
        z = np.load(ruta)
        d['sim'] = dict(X=z['X'], Y=z['Y'], N=z['N'],
                        D=z['D'] if 'D' in z else np.full(len(z['X']), np.nan, np.float32))
        d['sim']['ent'], d['sim']['val'] = separar(len(z['X']), args.frac_val, rng)
    ruta = os.path.join(args.datos, 'guia_real.npz')
    if os.path.exists(ruta):
        z = np.load(ruta)
        d['real'] = dict(X=z['X'], B=z['B'], N=z['N'])
        d['real']['ent'], d['real']['val'] = separar(len(z['X']), args.frac_val, rng,
                                                    grupos_real(z['N']))
    return d


# =============================================================== aumentos
def recortes(B, rng, zoom=True):
    """Parámetros de recorte/volteo y etiquetas resultantes para cajas
    reales B (n, 5: visible, x0, y0, x1, y1 en [0, 1]).
    Devuelve theta (n, 2, 3) para affine_grid y Y (n, 4: visible, cx, w, peso).
    Reglas tras recortar: visible si queda dentro >= 50 % del ancho del guía
    (y >= 50 % del alto) y >= 20 px de 480; no visible si queda < 10 %;
    en medio, peso 0 (se ignora)."""
    n = len(B)
    s = rng.uniform(0.45, 1.0, n) if zoom else np.ones(n)
    s[rng.random(n) < 0.3] = 1.0                       # 30 %: imagen entera
    tx = rng.uniform(-1, 1, n) * (1 - s)
    ty = rng.uniform(-1, 1, n) * (1 - s)
    f = np.where(rng.random(n) < 0.5, -1.0, 1.0)       # volteo horizontal
    theta = np.zeros((n, 2, 3), np.float32)
    theta[:, 0, 0], theta[:, 0, 2] = s * f, tx
    theta[:, 1, 1], theta[:, 1, 2] = s, ty
    Y = np.zeros((n, 4), np.float32)
    for i in range(n):
        if B[i, 0] < 0.5:
            Y[i] = [0, 0, 0, 1]
            continue
        # coordenadas normalizadas [-1, 1] de la entrada -> de la salida
        xa = ((2 * B[i, [1, 3]] - 1) - tx[i]) / (s[i] * f[i])
        ya = ((2 * B[i, [2, 4]] - 1) - ty[i]) / s[i]
        x0, x1 = np.sort(xa)
        y0, y1 = np.sort(ya)
        cx0, cx1 = max(x0, -1), min(x1, 1)
        cy0, cy1 = max(y0, -1), min(y1, 1)
        fx = max(cx1 - cx0, 0) / max(x1 - x0, 1e-6)
        fy = max(cy1 - cy0, 0) / max(y1 - y0, 1e-6)
        wv = max(cx1 - cx0, 0) / 2                     # fracción del ancho visible
        if fx >= 0.5 and fy >= 0.5 and wv >= 20.0 / ANCHO_REF:
            Y[i] = [1, (cx0 + cx1) / 4 + 0.5, wv, 1]
        elif fx < 0.1 or fy < 0.1:
            Y[i] = [0, 0, 0, 1]
        else:
            Y[i] = [0, 0, 0, 0]
    return theta, Y


def volteos(Y, rng):
    """Solo volteo horizontal (simulación: sin caja vertical no se recorta)."""
    n = len(Y)
    f = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    theta = np.zeros((n, 2, 3), np.float32)
    theta[:, 0, 0], theta[:, 1, 1] = f, 1.0
    Y = Y.copy()
    vol = (f < 0) & (Y[:, 0] > 0.5)
    Y[vol, 1] = 1.0 - Y[vol, 1]
    return theta, Y


def objetivos(Y):
    """Y (n, 4) -> calor (n, COLUMNAS), columna del centro, desfase, ancho.
    Calor: gaussiana centrada en el guía con anchura según su tamaño, 1 en
    la columna del centro (como CenterNet, pero en 1D)."""
    n = len(Y)
    calor = np.zeros((n, COLUMNAS), np.float32)
    j = np.clip(np.floor(Y[:, 1] * COLUMNAS), 0, COLUMNAS - 1).astype(int)
    desf = np.clip(Y[:, 1] * COLUMNAS - j, 0, 1).astype(np.float32)
    cols = np.arange(COLUMNAS)
    for i in range(n):
        if Y[i, 0] > 0.5:
            sig = max(0.6, Y[i, 2] * COLUMNAS / 6)
            calor[i] = np.exp(-((cols - (Y[i, 1] * COLUMNAS - 0.5)) ** 2) / (2 * sig ** 2))
            calor[i, j[i]] = 1.0
    return calor, j, desf


# ==================================================================== red
def _red():
    import torch
    import torch.nn as nn

    def bloque(ci, co, s=1, d=1):
        return nn.Sequential(nn.Conv2d(ci, co, 3, s, padding=d, dilation=d, bias=False),
                             nn.BatchNorm2d(co), nn.ReLU(inplace=True))

    class RedGuia(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(bloque(3, 16, 2), bloque(16, 16),
                                     bloque(16, 32, 2), bloque(32, 32),
                                     bloque(32, 64, 2), bloque(64, 64),
                                     bloque(64, 96, 1, 2), bloque(96, 96, 1, 4))
            self.cab = nn.Sequential(nn.Conv2d(96 * 3, 64, (1, 3), padding=(0, 1)),
                                     nn.ReLU(inplace=True), nn.Dropout(0.1),
                                     nn.Conv2d(64, 3, 1))

        def forward(self, x):
            f = self.enc(x)                                        # (B, 96, 20, 15)
            col = torch.cat([f.amax(2, keepdim=True), f.mean(2, keepdim=True)], 1)
            glob_ = f.mean((2, 3), keepdim=True).expand(-1, -1, 1, f.shape[3])
            return self.cab(torch.cat([col, glob_], 1))           # (B, 3, 1, 15) logits

    class ParaExportar(nn.Module):
        def __init__(self, red):
            super().__init__()
            self.red = red

        def forward(self, x):
            return torch.sigmoid(self.red(x))

    return RedGuia, ParaExportar


def perdidas(o, calor, j, desf, Y, torch):
    """Focal (CenterNet) sobre el calor + L1 de desfase y ancho en la
    columna del centro. Las filas con peso 0 no cuentan."""
    peso = Y[:, 3] > 0.5
    o = o[peso, :, 0, :]
    calor, j, desf, Y = calor[peso], j[peso], desf[peso], Y[peso]
    p = torch.sigmoid(o[:, 0]).clamp(1e-4, 1 - 1e-4)
    pos = calor >= 0.999
    l_pos = -((1 - p) ** 2 * torch.log(p))[pos].sum()
    l_neg = -(((1 - calor) ** 4) * p ** 2 * torch.log(1 - p))[~pos].sum()
    npos = max(int(pos.sum()), 1)
    l_calor = (l_pos + l_neg) / npos
    vis = Y[:, 0] > 0.5
    if vis.any():
        idx = torch.arange(len(Y), device=o.device)[vis]
        jj = j[vis]
        l_desf = (torch.sigmoid(o[idx, 1, jj]) - desf[vis]).abs().mean()
        con_ancho = Y[vis, 4] > 0.5                   # solo simulación (ver lote)
        l_ancho = ((torch.sigmoid(o[idx, 2, jj]) - Y[vis, 2]).abs() * con_ancho).sum() / max(
            int(con_ancho.sum()), 1)
    else:
        l_desf = l_ancho = o.sum() * 0
    return l_calor, l_desf, l_ancho


# ============================================================ entrenamiento
def lote(d, idx_sim, idx_real, rng, torch, F, dev, aumentar_aspecto=True):
    from cnn_carril import aumentar
    xs, ths, ys = [], [], []
    if len(idx_sim):
        xs.append(d['sim']['X'][idx_sim])
        th, y = volteos(d['sim']['Y'][idx_sim], rng)
        ths.append(th)
        ys.append(y)
    if len(idx_real):
        xs.append(d['real']['X'][idx_real])
        th, y = recortes(d['real']['B'][idx_real], rng)
        ths.append(th)
        ys.append(y)
    x = torch.from_numpy(np.ascontiguousarray(np.concatenate(xs).transpose(0, 3, 1, 2))).to(dev)
    x = x.float() / 255.0
    theta = torch.from_numpy(np.concatenate(ths)).to(dev)
    rej = F.affine_grid(theta, (len(x), 3, ENTRADA[1], ENTRADA[0]), align_corners=False)
    x = F.grid_sample(x, rej, padding_mode='zeros', align_corners=False)
    if aumentar_aspecto:
        vacio = torch.zeros(len(x), 1, 1, 1, device=dev)
        x, _, _ = aumentar(x, vacio, vacio.clone(), torch.zeros(len(x), dtype=torch.bool), torch, F)
    # 5.ª columna: ¿se aprende el ancho de esta muestra? Solo en simulación.
    # La caja de detected_object en el simulador abarca el cuerpo blanco del
    # robot (sin ruedas ni móvil) y la caja a mano de las reales, el robot
    # entero: son escalas distintas. Las reales enseñan a detectar y la
    # posición (el centro coincide); el ancho, con la escala con la que se
    # entrenó la política, lo enseña solo la simulación.
    ys = [np.c_[y, np.full(len(y), 1.0 if k == 0 and len(idx_sim) else 0.0, np.float32)]
          for k, y in enumerate(ys)]
    Y = np.concatenate(ys)
    calor, j, desf = objetivos(Y)
    t = lambda a, tipo=torch.float32: torch.as_tensor(a, dtype=tipo, device=dev)  # noqa: E731
    return x.contiguous(), t(calor), t(j, torch.long), t(desf), t(Y)


def entrada_val(X, torch, F, dev):
    """Imágenes ALMACEN -> entrada de la red sin aumentos (como en ejecución)."""
    x = torch.from_numpy(np.ascontiguousarray(X.transpose(0, 3, 1, 2))).to(dev).float() / 255.0
    return F.interpolate(x, size=(ENTRADA[1], ENTRADA[0]), mode='bilinear', align_corners=False)


def metricas(pred, Y, ancho_ref_px, umbral):
    """pred (n, 3: conf, cx, w), Y (n, 4). Precisión y exhaustividad de
    'visible', errores de x ([-1, 1]) y tamaño (ancho / ancho_ref_px) en los
    aciertos."""
    ok = Y[:, 3] > 0.5
    pred, Y = pred[ok], Y[ok]
    vp = pred[:, 0] >= umbral
    vt = Y[:, 0] > 0.5
    tp = vp & vt
    out = {'n': int(len(Y)), 'con_guia': int(vt.sum()),
           'precision': float(tp.sum() / max(vp.sum(), 1)),
           'exhaustividad': float(tp.sum() / max(vt.sum(), 1)),
           'falsos_positivos': int((vp & ~vt).sum()), 'no_detectados': int((~vp & vt).sum())}
    if tp.any():
        out['mae_x'] = float(np.abs(2 * (pred[tp, 1] - Y[tp, 1])).mean())
        out['mae_tamano'] = float(np.abs(pred[tp, 2] - Y[tp, 2]).mean() * ANCHO_REF / ancho_ref_px)
        out['ancho_cnn_entre_etiqueta'] = float(np.median(pred[tp, 2] / np.maximum(Y[tp, 2], 1e-3)))
    return out


def predecir(red, x, torch, por=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), por):
            o = torch.sigmoid(red(x[i:i + por]))[:, :, 0, :].cpu().numpy()
            out += [[r['confianza'], r['cx'], r['w']] for r in map(decodificar_guia, o)]
    return np.array(out, np.float32).reshape(-1, 3)


def etiquetas_val_real(d):
    """Etiquetas de validación real sin recorte (imagen entera)."""
    B = d['real']['B'][d['real']['val']]
    Y = np.zeros((len(B), 4), np.float32)
    Y[:, 3] = 1
    v = B[:, 0] > 0.5
    Y[v, 0] = 1
    Y[v, 1] = (B[v, 1] + B[v, 3]) / 2
    Y[v, 2] = B[v, 3] - B[v, 1]
    return Y


def entrenar(args):
    import torch
    import torch.nn.functional as F
    pg = cargar_perfil(args.perfil)['guia']
    dev = torch.device('mps' if torch.backends.mps.is_available()
                       else 'cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.semilla)
    rng = np.random.default_rng(args.semilla)
    d = cargar_datos(args)
    if not d:
        sys.exit('No hay datos: python3 cnn/cnn_guia.py --preparar')
    for k in d:
        print('  {:5s} {:5d} imágenes: {} entrenamiento, {} validación'.format(
            k, len(d[k]['X']), len(d[k]['ent']), len(d[k]['val'])))
    n_real = int(round(args.lote * args.frac_real)) if 'real' in d else 0
    n_sim = args.lote - n_real if 'sim' in d else 0
    if 'sim' not in d:
        n_real = args.lote
    print('Cada lote de {}: {} reales (con recortes), {} de simulación; dispositivo {}'.format(
        args.lote, n_real, n_sim, dev))

    RedGuia, ParaExportar = _red()
    red = RedGuia().to(dev)
    opt = torch.optim.AdamW(red.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iteraciones,
                                                pct_start=0.15)
    val = {k: (entrada_val(d[k]['X'][d[k]['val']], torch, F, dev),
               d['sim']['Y'][d['sim']['val']] if k == 'sim' else etiquetas_val_real(d))
           for k in d}

    os.makedirs(os.path.join(DIR, 'registros'), exist_ok=True)
    ruta_log = os.path.join(DIR, 'registros', 'cnn_guia_entrenamiento.csv')
    campos = ['iteracion', 'lr', 'perdida', 'calor', 'desfase', 'ancho']
    for k in val:
        campos += ['{}_{}'.format(k, m) for m in ('precision', 'exhaustividad', 'mae_x', 'mae_tamano')]
    mejor, t0, acum = -1e9, time.time(), np.zeros(4)
    with open(ruta_log, 'w', newline='') as flog:
        wlog = csv.writer(flog)
        wlog.writerow(campos)
        for it in range(1, args.iteraciones + 1):
            red.train()
            i_sim = rng.choice(d['sim']['ent'], n_sim) if n_sim else np.array([], int)
            i_real = rng.choice(d['real']['ent'], n_real) if n_real else np.array([], int)
            x, calor, j, desf, Y = lote(d, i_sim, i_real, rng, torch, F, dev)
            l_c, l_d, l_a = perdidas(red(x), calor, j, desf, Y, torch)
            loss = l_c + l_d + 5.0 * l_a
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            acum += [loss.item(), l_c.item(), l_d.item(), l_a.item()]
            if it % args.cada == 0 or it == args.iteraciones:
                red.eval()
                m = {k: metricas(predecir(red, val[k][0], torch), val[k][1],
                                 pg['ancho_ref_px'], args.umbral) for k in val}
                # criterio: F1 de "visible" + precisión de x (real si hay, si no sim)
                k = 'real' if 'real' in m else 'sim'
                f1 = 2 * m[k]['precision'] * m[k]['exhaustividad'] / max(
                    m[k]['precision'] + m[k]['exhaustividad'], 1e-6)
                nota = f1 - m[k].get('mae_x', 1.0)
                guardado = nota > mejor
                if guardado:
                    mejor = nota
                    torch.save(red.state_dict(), os.path.join(DIR, args.modelo + '.pt'))
                media = acum / args.cada
                acum[:] = 0
                fila = [it, '%.6f' % sched.get_last_lr()[0]] + ['%.4f' % v for v in media]
                for kk in val:
                    fila += ['%.4f' % m[kk].get(c, float('nan'))
                             for c in ('precision', 'exhaustividad', 'mae_x', 'mae_tamano')]
                wlog.writerow(fila)
                flog.flush()
                txt = ' | '.join('{} P {:.2f} E {:.2f} x {:.3f} tam {:.3f}'.format(
                    kk, m[kk]['precision'], m[kk]['exhaustividad'], m[kk].get('mae_x', float('nan')),
                    m[kk].get('mae_tamano', float('nan'))) for kk in val)
                print('[{:5d}] pérdida {:.3f} | {} | {:.0f} s{}'.format(
                    it, media[0], txt, time.time() - t0, ' *' if guardado else ''), flush=True)

    exportar(args)


def exportar(args):
    """Mejor modelo (.pt) -> ONNX, comprobación con cv2.dnn y evaluación.
    Necesita el paquete onnx (en el Mac: python3 -m pip install onnx)."""
    import torch
    RedGuia, ParaExportar = _red()
    red = RedGuia()
    red.load_state_dict(torch.load(os.path.join(DIR, args.modelo + '.pt'), map_location='cpu'))
    exportable = ParaExportar(red.cpu()).eval()
    ruta_onnx = os.path.join(DIR, args.modelo + '.onnx')
    torch.onnx.export(exportable, torch.zeros(1, 3, ENTRADA[1], ENTRADA[0]), ruta_onnx,
                      input_names=['imagen'], output_names=['guia'], opset_version=13, dynamo=False)
    exportable.eval()
    print('Exportado', os.path.relpath(ruta_onnx, DIR))
    x = torch.rand(4, 3, ENTRADA[1], ENTRADA[0])
    with torch.no_grad():
        ref = exportable(x).numpy()
    net = cv2.dnn.readNetFromONNX(ruta_onnx)
    dif = 0.0
    for i in range(4):
        net.setInput(x[i:i + 1].numpy())
        dif = max(dif, float(np.abs(net.forward('guia') - ref[i:i + 1]).max()))
    print('cv2.dnn frente a torch: diferencia máx. {:.2e}'.format(dif))
    evaluar(args)


# ============================================================== evaluación
def evaluar(args):
    """Evalúa el ONNX con la MISMA función que en ejecución
    (percepcion_guia.detectar_guia_cnn) sobre las imágenes de validación."""
    perfil = cargar_perfil(args.perfil)
    pg = dict(perfil['guia'])
    pg.update(cnn_modelo=args.modelo + '.onnx', cnn_entrada=list(ENTRADA), cnn_umbral=args.umbral)
    d = cargar_datos(args)
    res = {}
    if 'sim' in d:
        nombres = d['sim']['N'][d['sim']['val']]
        pred = []
        for n in nombres:
            img = cv2.imread(os.path.join(DIR, 'capturas', n))
            r = detectar_guia_cnn(img, pg)
            pred.append([r['confianza'], r['cx'], r['w']])
        pred, Y = np.array(pred), d['sim']['Y'][d['sim']['val']]
        res['sim'] = metricas(pred, Y, pg['ancho_ref_px'], args.umbral)
        dist = d['sim']['D'][d['sim']['val']]
        figura_sim(pred, Y, args, pg, dist)
        ok = (Y[:, 3] > 0.5) & (Y[:, 0] > 0.5) & (pred[:, 0] >= args.umbral) & np.isfinite(dist)
        k = ANCHO_REF / pg['ancho_ref_px']
        print('\nTamaño de la CNN según la distancia real (simulación, validación): mediana [p10-p90]')
        for a, b in [(0.2, 0.35), (0.35, 0.45), (0.45, 0.55), (0.55, 0.7), (0.7, 0.9), (0.9, 1.3)]:
            m = ok & (dist > a) & (dist <= b)
            if m.sum():
                t = pred[m, 2] * k
                print('  {:.2f}-{:.2f} m: {:.2f} [{:.2f}-{:.2f}]  ({} imágenes)'.format(
                    a, b, np.median(t), np.percentile(t, 10), np.percentile(t, 90), int(m.sum())))
        if ok.sum() > 2:
            res['sim']['corr_tamano_distancia'] = float(np.corrcoef(pred[ok, 2], dist[ok])[0, 1])
            print('  correlación tamaño-distancia: {:.2f}'.format(res['sim']['corr_tamano_distancia']))
    if 'real' in d:
        reales = dict(imagenes_reales(cada_s=CADA_VIDEO_S))
        nombres = d['real']['N'][d['real']['val']]
        imgs = [reales[n] for n in nombres]
        pred = []
        for img in imgs:
            r = detectar_guia_cnn(img, pg)
            pred.append([r['confianza'], r['cx'], r['w']])
        pred, Y = np.array(pred), etiquetas_val_real(d)
        res['real'] = metricas(pred, Y, pg['ancho_ref_px'], args.umbral)
        figura_real(imgs, pred, d['real']['B'][d['real']['val']], args)
    print('\nValidación (imágenes no usadas en el entrenamiento), umbral de confianza {:.2f}.'
          .format(args.umbral))
    print('x en [-1, 1] (como la observación); tamaño = ancho / ancho_ref_px ({} px).'.format(
        pg['ancho_ref_px']))
    print('dominio  imágenes  con guía  precisión  exhaustividad  falsos+  no detect.  MAE x  MAE tamaño  ancho CNN/etiqueta')
    for k, m in res.items():
        print('{:7s} {:9d} {:9d} {:10.2f} {:14.2f} {:8d} {:11d} {:6.3f} {:11.3f} {:12.2f}'.format(
            k, m['n'], m['con_guia'], m['precision'], m['exhaustividad'], m['falsos_positivos'],
            m['no_detectados'], m.get('mae_x', float('nan')), m.get('mae_tamano', float('nan')),
            m.get('ancho_cnn_entre_etiqueta', float('nan'))))
    if 'real' in res:
        print('En real el tamaño NO se compara con la misma escala: la caja a mano es el robot entero y la\n'
              'red da la escala de detected_object (cuerpo blanco). La última columna es esa relación\n'
              '(mediana); si varía mucho entre imágenes cercanas y lejanas, avisa.')
    with open(os.path.join(DIR, args.modelo + '.json'), 'w') as f:
        json.dump({'entrada_px': list(ENTRADA), 'almacen_px': list(ALMACEN), 'columnas': COLUMNAS,
                   'umbral': args.umbral, 'validacion': res}, f, indent=2)
    print('Métricas en', args.modelo + '.json')


def figura_sim(pred, Y, args, pg, dist=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ok = (Y[:, 3] > 0.5) & (Y[:, 0] > 0.5) & (pred[:, 0] >= args.umbral)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    ax[0].scatter(2 * Y[ok, 1] - 1, 2 * pred[ok, 1] - 1, s=8, label='CNN')
    ax[0].plot([-1, 1], [-1, 1], 'k--', lw=1, label='ideal')
    ax[0].set(xlabel='x de detected_object (-1 izq. … 1 dcha.)', ylabel='x de la CNN',
              title='Posición horizontal del guía')
    k = ANCHO_REF / pg['ancho_ref_px']
    m = ok & np.isfinite(dist) if dist is not None else ok
    ax[1].scatter(dist[m], np.minimum(Y[m, 2] * k, 1), s=8, c='0.6', label='etiqueta (recortada a 1)')
    ax[1].scatter(dist[m], np.minimum(pred[m, 2] * k, 1), s=8, label='CNN (recortada a 1)')
    ax[1].set(xlabel='distancia real entre centros (m)',
              ylabel='tamaño (ancho / {} px)'.format(pg['ancho_ref_px']),
              title='Tamaño aparente del guía frente a la distancia')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle('CNN del guía frente a detected_object (simulación, validación, {} imágenes)'.format(
        int(ok.sum())))
    fig.tight_layout()
    ruta = os.path.join(DIR, 'figuras', 'cnn_guia_sim.png')
    fig.savefig(ruta, dpi=130)
    plt.close(fig)
    print('Figura', os.path.relpath(ruta, DIR))


def figura_real(imgs, pred, B, args, n=24):
    """Hoja de imágenes reales de validación: caja etiquetada (azul) y franja
    de la CNN (verde si la da por visible, roja si no) con su confianza."""
    sel = np.linspace(0, len(imgs) - 1, min(n, len(imgs))).astype(int)
    tiles = []
    for i in sel:
        v = cv2.resize(imgs[i], (240, 320), interpolation=cv2.INTER_AREA)
        if B[i, 0] > 0.5:
            cv2.rectangle(v, (int(B[i, 1] * 240), int(B[i, 2] * 320)),
                          (int(B[i, 3] * 240), int(B[i, 4] * 320)), (255, 128, 0), 2)
        c, cx, w = pred[i]
        col = (0, 200, 0) if c >= args.umbral else (0, 0, 255)
        x0, x1 = int((cx - w / 2) * 240), int((cx + w / 2) * 240)
        cv2.line(v, (int(cx * 240), 0), (int(cx * 240), 319), col, 1)
        cv2.rectangle(v, (x0, 300), (x1, 316), col, -1)
        cv2.putText(v, 'conf {:.2f}'.format(c), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(v, 'conf {:.2f}'.format(c), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        tiles.append(v)
    while len(tiles) % 8:
        tiles.append(np.full_like(tiles[0], 255))
    hoja = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    cab = np.full((40, hoja.shape[1], 3), 255, np.uint8)
    cv2.putText(cab, 'CNN del guia en imagenes reales de validacion: azul = caja etiquetada; '
                'franja verde = CNN visible (ancho y centro), roja = no visible',
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    ruta = os.path.join(DIR, 'figuras', 'cnn_guia_real.png')
    cv2.imwrite(ruta, np.vstack([cab, hoja]))
    print('Figura', os.path.relpath(ruta, DIR))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = ap.add_mutually_exclusive_group(required=True)
    modo.add_argument('--preparar', action='store_true')
    modo.add_argument('--entrenar', action='store_true')
    modo.add_argument('--evaluar', action='store_true')
    modo.add_argument('--exportar', action='store_true',
                      help='solo exportar a ONNX y evaluar el .pt ya entrenado')
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'),
                    help='solo se lee el bloque guia (confianza_min, ancho_min_px, ancho_ref_px)')
    ap.add_argument('--datos', default=os.path.join(DIR, 'datos_cnn'))
    ap.add_argument('--ancho', choices=['distancia', 'deteccion'], default='distancia',
                    help='etiqueta del ancho en simulación (--preparar): K/distancia real o la caja de detected_object')
    ap.add_argument('--modelo', default=os.path.join('modelos', 'cnn_guia'),
                    help='ruta sin extensión, relativa a p3/')
    ap.add_argument('--iteraciones', type=int, default=3000)
    ap.add_argument('--lote', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--frac-real', type=float, default=0.5)
    ap.add_argument('--frac-val', type=float, default=0.15)
    ap.add_argument('--umbral', type=float, default=0.5, help='confianza mínima para "visible"')
    ap.add_argument('--cada', type=int, default=250)
    ap.add_argument('--semilla', type=int, default=0)
    args = ap.parse_args()
    if args.preparar:
        preparar(args)
    elif args.entrenar:
        entrenar(args)
    elif args.exportar:
        exportar(args)
    else:
        evaluar(args)


if __name__ == '__main__':
    main()
