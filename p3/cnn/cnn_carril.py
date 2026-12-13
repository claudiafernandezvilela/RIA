#!/usr/bin/env python3
"""
Práctica 3 — CNN del carril: definición, entrenamiento, exportación a ONNX y
evaluación frente a la visión clásica.

Red multitarea (entrada 3x128x128, recorte de la imagen 480x640 hecho por
percepcion_carril.entrada_cnn):
  - tronco convolucional común (4 bloques con paso 2: 128 -> 8 px);
  - cabeza de REGRESIÓN: [desplazamiento, angulo, curvatura] en [-1, 1]
    (tanh) y validez en [0, 1] (sigmoide). Se aplana el mapa de 8x8 sin
    promediarlo: la posición de las líneas en la imagen es la información;
  - cabeza de SEGMENTACIÓN de las líneas (32x32, sigmoide), con conexiones
    del tronco (tipo U-Net).
La regresión solo se aprende con imágenes de simulación (etiquetas de la
verdad del simulador); la segmentación, con simulación y reales. Como el
tronco es común, la mezcla de imágenes reales le obliga a encontrar las
líneas también en el aula (reflejos, guía blanco, suelo de baldosas).

Datos: datos_cnn/*.npz (dataset_carril.py). sim_curvas.npz es el conjunto de
PRUEBA (las poses fijas con las que se evaluó la visión clásica) y no se usa
para entrenar.

Composición de cada lote (fija, no depende de cuántas imágenes haya de cada
tipo, así que capturar más simulación no diluye las reales):
  --frac-reg  (0,50)  simulación con pose: regresión + segmentación
  --frac-real (0,25)  reales: solo segmentación
  resto       (0,25)  simulación sin pose: solo segmentación

Uso (en el Mac, con torch; usa MPS si lo hay):
    python3 cnn/cnn_carril.py --entrenar            # entrena, exporta y evalúa
    python3 cnn/cnn_carril.py --evaluar             # solo evalúa modelos/cnn_carril.onnx
    python3 cnn/cnn_carril.py --figura              # redibuja la figura con el CSV de prueba
Salidas:
    modelos/cnn_carril.onnx    red para cv2.dnn (la carga percepcion_carril.py)
    modelos/cnn_carril.pt      pesos de torch
    modelos/cnn_carril.json    parámetros de etiquetas, entrada y métricas
    logs/cnn_carril_entrenamiento.csv   pérdidas por iteración
    logs/cnn_carril_prueba.csv          predicción por imagen de prueba
    figuras/cnn_carril_*.png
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
from percepcion_carril import cargar_perfil, detectar_carril  # noqa: E402

PRUEBA = 'sim_curvas.npz'


# ===================================================================== red
def _red():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def bloque(ci, co, paso):
        return nn.Sequential(nn.Conv2d(ci, co, 3, paso, 1, bias=False), nn.BatchNorm2d(co),
                             nn.ReLU(inplace=True),
                             nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co),
                             nn.ReLU(inplace=True))

    class RedCarril(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = bloque(3, 16, 2)       # 64
            self.e2 = bloque(16, 32, 2)      # 32
            self.e3 = bloque(32, 64, 2)      # 16
            self.e4 = bloque(64, 96, 2)      # 8
            # segmentación
            self.d3 = bloque(96 + 64, 64, 1)
            self.d2 = bloque(64 + 32, 32, 1)
            self.seg = nn.Conv2d(32, 1, 1)
            # regresión
            self.red = nn.Sequential(nn.Conv2d(96, 16, 1), nn.ReLU(inplace=True))
            self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(16 * 8 * 8, 128),
                                    nn.ReLU(inplace=True), nn.Linear(128, 4))

        def forward(self, x):
            x1 = self.e1(x)
            x2 = self.e2(x1)
            x3 = self.e3(x2)
            x4 = self.e4(x3)
            u = F.interpolate(x4, scale_factor=2.0, mode='nearest')
            u = self.d3(torch.cat([u, x3], 1))
            u = F.interpolate(u, scale_factor=2.0, mode='nearest')
            u = self.d2(torch.cat([u, x2], 1))
            return self.fc(self.red(x4)), self.seg(u)      # (logits/valores, logits)

    class ParaExportar(nn.Module):
        """Salidas finales: reg = [tanh x3, sigmoide], seg = sigmoide."""

        def __init__(self, red):
            super().__init__()
            self.red = red

        def forward(self, x):
            r, s = self.red(x)
            return torch.cat([torch.tanh(r[:, :3]), torch.sigmoid(r[:, 3:])], 1), torch.sigmoid(s)

    return RedCarril, ParaExportar


# ================================================================== datos
def cargar(carpeta, nombre):
    d = np.load(os.path.join(carpeta, nombre), allow_pickle=False)
    W = d['W'] if 'W' in d.files else np.full(d['S'].shape, 255, np.uint8)
    return {'X': d['X'], 'S': d['S'], 'W': W, 'Y': d['Y'], 'nombres': d['nombres'],
            'tipos': d['tipos'], 'dominio': str(d['dominio'])}


def separar(n, frac_val, rng):
    i = rng.permutation(n)
    k = int(round(n * frac_val))
    return np.sort(i[k:]), np.sort(i[:k])


# ============================================================ aumentos
def aumentar(x, s, w, geom, torch, F):
    """x (B,3,H,W) en [0,1]; s, w (B,1,h,w). Aumentos de aspecto a todo y
    geométricos solo a las filas geom (sin etiqueta de regresión: moverlas
    cambiaría desplazamiento y ángulo)."""
    B, dev = x.shape[0], x.device

    def u(a, b, *forma):
        return a + (b - a) * torch.rand(*(forma or (B, 1, 1, 1)), device=dev)
    # geométricos: escala, giro y traslación (cubre otra altura/ángulo de cámara)
    if geom.any():
        g = geom.nonzero().flatten()
        n = len(g)
        esc = u(0.8, 1.25, n)
        ang = u(-0.17, 0.17, n)
        tx, ty = u(-0.12, 0.12, n), u(-0.12, 0.12, n)
        A = torch.stack([torch.stack([torch.cos(ang) / esc, -torch.sin(ang) / esc, tx], 1),
                         torch.stack([torch.sin(ang) / esc, torch.cos(ang) / esc, ty], 1)], 1)
        rej = F.affine_grid(A, x[g].shape, align_corners=False)
        x[g] = F.grid_sample(x[g], rej, padding_mode='reflection', align_corners=False)
        rej_s = F.affine_grid(A, s[g].shape, align_corners=False)
        s[g] = F.grid_sample(s[g], rej_s, align_corners=False)
        w[g] = F.grid_sample(w[g], rej_s, align_corners=False)
    # aspecto: brillo, contraste, saturación, balance de blancos, gamma
    gris = x.mean(1, keepdim=True)
    x = gris + (x - gris) * u(0.6, 1.4)                                   # saturación
    x = x * u(0.9, 1.1, B, 3, 1, 1)                                       # blancos
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.7, 1.3) + m                                         # contraste
    x = (x * u(0.7, 1.3)).clamp(1e-4, 1) ** u(0.75, 1.35)                 # brillo, gamma
    # reflejos: manchas claras gaussianas (la alfombra real brilla)
    H, W = x.shape[2:]
    yy = torch.linspace(0, 1, H, device=dev).view(1, 1, H, 1)
    xx = torch.linspace(0, 1, W, device=dev).view(1, 1, 1, W)
    cy, cx, r = u(0.2, 1.0), u(0, 1), u(0.08, 0.3)
    mancha = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))
    x = x + mancha * u(0, 0.35) * (torch.rand(B, 1, 1, 1, device=dev) < 0.35)
    # desenfoque y ruido
    bor = torch.rand(B, device=dev) < 0.3
    if bor.any():
        x[bor] = F.avg_pool2d(x[bor], 3, 1, 1, count_include_pad=False)
    x = x + torch.randn_like(x) * u(0, 0.04)
    return x.clamp(0, 1).contiguous(), s, w


# ============================================================ entrenamiento
def entrenar(args):
    import torch
    import torch.nn.functional as F
    RedCarril, ParaExportar = _red()
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    torch.manual_seed(args.semilla)
    rng = np.random.default_rng(args.semilla)

    # ---- conjuntos
    archivos = sorted(os.path.basename(f) for f in glob.glob(os.path.join(args.datos, '*.npz')))
    archivos = [a for a in archivos if a != PRUEBA]
    ent = {k: [] for k in 'XSWY'}
    val = {k: [] for k in 'XSWY'}
    val_dom, ent_dom = [], []
    for a in archivos:
        d = cargar(args.datos, a)
        it, iv = separar(len(d['X']), args.frac_val, rng)
        for k in 'XSWY':
            ent[k].append(d[k][it]); val[k].append(d[k][iv])
        val_dom += [d['dominio']] * len(iv)
        ent_dom += [d['dominio']] * len(it)
        con_reg = int((~np.isnan(d['Y'][:, 0])).sum())
        print('  {:22s} {:5d} imágenes ({} con regresión): {} entrenamiento, {} validación'.format(
            a, len(d['X']), con_reg, len(it), len(iv)))
    ent = {k: np.concatenate(v) for k, v in ent.items()}
    val = {k: np.concatenate(v) for k, v in val.items()}
    val_dom, ent_dom = np.array(val_dom), np.array(ent_dom)
    con_reg = ~np.isnan(ent['Y'][:, 0])
    # Tres grupos de imágenes de entrenamiento; cada lote se forma con una
    # proporción FIJA de cada uno, independiente de cuántas imágenes haya:
    #   regresión (simulación con pose)  -> frac_reg del lote
    #   reales (solo segmentación)       -> frac_real del lote
    #   simulación sin pose (solo seg.)  -> el resto
    i_reg = np.flatnonzero(con_reg)
    i_real = np.flatnonzero(~con_reg & (ent_dom == 'real'))
    i_sim_seg = np.flatnonzero(~con_reg & (ent_dom != 'real'))
    if len(i_reg) == 0:
        raise SystemExit('No hay imágenes con regresión: captura con capturar_dataset_carril.py')
    n_reg = int(round(args.lote * args.frac_reg))
    n_real = min(int(round(args.lote * args.frac_real)), args.lote - n_reg) if len(i_real) else 0
    n_sim_seg = args.lote - n_reg - n_real if len(i_sim_seg) else 0
    n_reg = args.lote - n_real - n_sim_seg          # lo que no se pueda cubrir, con regresión
    print('Entrenamiento: {} con regresión, {} reales y {} de simulación solo segmentación; '
          'validación: {}'.format(len(i_reg), len(i_real), len(i_sim_seg), len(val['X'])))
    print('Cada lote de {}: {} con regresión ({:.0%}), {} reales ({:.0%}), {} de simulación '
          'sin pose ({:.0%})'.format(args.lote, n_reg, n_reg / args.lote, n_real,
                                     n_real / args.lote, n_sim_seg, n_sim_seg / args.lote))

    def a_tensor(D, idx):
        x = torch.from_numpy(np.ascontiguousarray(D["X"][idx].transpose(0, 3, 1, 2))).to(dev).float() / 255.0
        s = torch.from_numpy(D['S'][idx]).to(dev).unsqueeze(1).float() / 255.0
        w = torch.from_numpy(D['W'][idx]).to(dev).unsqueeze(1).float() / 255.0
        y = torch.from_numpy(np.nan_to_num(D['Y'][idx], nan=-9.0)).to(dev)
        return x, s, w, y

    red = RedCarril().to(dev)
    opt = torch.optim.AdamW(red.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iteraciones)
    pos_peso = torch.tensor(4.0, device=dev)

    def perdidas(r, sl, s, w, y):
        """(total, segmentación, regresión, validez)."""
        ls = (F.binary_cross_entropy_with_logits(sl, s, pos_weight=pos_peso, reduction='none')
              * w).sum() / w.sum().clamp(min=1.0)
        tiene = y[:, 0] > -5
        lr_ = torch.zeros((), device=dev)
        lv = torch.zeros((), device=dev)
        if tiene.any():
            lv = F.binary_cross_entropy_with_logits(r[tiene, 3], y[tiene, 3])
            ok = tiene & (y[:, 3] > 0.5)
            if ok.any():
                lr_ = F.smooth_l1_loss(torch.tanh(r[ok, :3]), y[ok, :3], beta=0.1, reduction='none'
                                       ).mean(0) @ torch.tensor([1.0, 1.0, 0.5], device=dev)
        return ls + args.peso_reg * lr_ + 0.5 * lv, ls, lr_, lv

    os.makedirs(os.path.join(DIR, 'logs'), exist_ok=True)
    reg_csv = os.path.join(DIR, 'logs', 'cnn_carril_entrenamiento.csv')
    f_log = open(reg_csv, 'w', newline='')
    log = csv.writer(f_log)
    log.writerow(['iteracion', 'lr', 'perdida', 'seg', 'reg', 'validez',
                  'val_seg', 'val_reg', 'val_validez', 'val_mae_desp', 'val_mae_ang'])
    mejor, t0 = float('inf'), time.time()
    for it in range(1, args.iteraciones + 1):
        red.train()
        idx = np.concatenate([rng.choice(i_reg, n_reg),
                              rng.choice(i_real, n_real) if n_real else np.zeros(0, int),
                              rng.choice(i_sim_seg, n_sim_seg) if n_sim_seg else np.zeros(0, int)])
        x, s, w, y = a_tensor(ent, idx)
        geom = torch.from_numpy(y[:, 0].cpu().numpy() < -5).to(dev)
        x, s, w = aumentar(x, s, w, geom, torch, F)
        r, sl = red(x)
        tot, ls, lr_, lv = perdidas(r, sl, s, w, y)
        opt.zero_grad()
        tot.backward()
        opt.step()
        sched.step()
        if it % args.cada == 0 or it == args.iteraciones:
            red.eval()
            vs = []
            with torch.no_grad():
                R, SL, Sv, Wv, Yv = [], [], [], [], []
                for k in range(0, len(val['X']), 256):
                    xv, sv, wv, yv = a_tensor(val, np.arange(k, min(k + 256, len(val['X']))))
                    rv, slv = red(xv)
                    R.append(rv); SL.append(slv); Sv.append(sv); Wv.append(wv); Yv.append(yv)
                R, SL, Sv, Wv, Yv = map(lambda t: torch.cat(t), (R, SL, Sv, Wv, Yv))
                _, vls, vlr, vlv = perdidas(R, SL, Sv, Wv, Yv)
                ok = (Yv[:, 0] > -5) & (Yv[:, 3] > 0.5)
                mae = (torch.tanh(R[ok, :3]) - Yv[ok, :3]).abs().mean(0).cpu().numpy() \
                    if ok.any() else np.full(3, np.nan)
            vtot = vls.item() + args.peso_reg * vlr.item() + 0.5 * vlv.item()
            log.writerow([it, '%.6f' % sched.get_last_lr()[0], '%.4f' % tot.item(), '%.4f' % ls.item(),
                          '%.4f' % lr_.item(), '%.4f' % lv.item(), '%.4f' % vls.item(),
                          '%.4f' % vlr.item(), '%.4f' % vlv.item(), '%.4f' % mae[0], '%.4f' % mae[1]])
            f_log.flush()
            marca = ''
            if vtot < mejor:
                mejor = vtot
                torch.save(red.state_dict(), os.path.join(DIR, 'modelos', 'cnn_carril.pt'))
                marca = ' *'
            print('[{:5d}] pérdida {:.3f} | val seg {:.3f} reg {:.3f} validez {:.3f} | '
                  'MAE desp {:.3f} ang {:.3f} | {:.0f} s{}'.format(
                      it, tot.item(), vls.item(), vlr.item(), vlv.item(), mae[0], mae[1],
                      time.time() - t0, marca), flush=True)
    f_log.close()

    # ---- exportar el mejor
    red.load_state_dict(torch.load(os.path.join(DIR, 'modelos', 'cnn_carril.pt')))
    exportable = ParaExportar(red.cpu()).eval()
    ruta_onnx = os.path.join(DIR, args.modelo)
    torch.onnx.export(exportable, torch.zeros(1, 3, args.alto, args.ancho), ruta_onnx,
                      input_names=['imagen'], output_names=['reg', 'seg'], opset_version=13,
                      dynamo=False)
    print('Exportado', os.path.relpath(ruta_onnx, DIR))
    # comprobación: cv2.dnn da lo mismo que torch (export deja el modelo en el
    # modo que tenía antes; se vuelve a poner en evaluación por si acaso)
    exportable.eval()
    xprueba = torch.rand(1, 3, args.alto, args.ancho)
    with torch.no_grad():
        rt, st = exportable(xprueba)
    net = cv2.dnn.readNetFromONNX(ruta_onnx)
    net.setInput(xprueba.numpy())
    rc, sc = net.forward(['reg', 'seg'])
    print('cv2.dnn frente a torch: diferencia máx. reg {:.2e}, seg {:.2e}'.format(
        np.abs(rc - rt.numpy()).max(), np.abs(sc - st.numpy()).max()))
    return {'iteraciones': args.iteraciones, 'lote': args.lote, 'lr': args.lr,
            'peso_reg': args.peso_reg, 'semilla': args.semilla,
            'n_entrenamiento_regresion': int(len(i_reg)),
            'n_entrenamiento_reales': int(len(i_real)),
            'n_entrenamiento_sim_sin_pose': int(len(i_sim_seg)),
            'lote_regresion': n_reg, 'lote_reales': n_real, 'lote_sim_sin_pose': n_sim_seg,
            'n_validacion': int(len(val['X'])), 'archivos': archivos}


# ================================================================ evaluación
def evaluar(args, info_ent=None):
    """Compara la CNN (cv2.dnn, como en ejecución) y la visión clásica en el
    conjunto de prueba (capturas/curvas, verdad del simulador), por recta y
    curva, y la segmentación en las imágenes reales."""
    perfil = cargar_perfil(args.perfil)
    p_cnn = dict(perfil['carril'], metodo='cnn', cnn_modelo=args.modelo)
    p_cv = dict(cargar_perfil(args.perfil_opencv)['carril'], metodo='opencv')
    with open(os.path.join(args.datos, 'etiquetas.json')) as f:
        meta = json.load(f)
    E = meta['etiquetas']
    prueba = cargar(args.datos, PRUEBA)
    carpeta = os.path.join(DIR, 'capturas', 'curvas')
    filas = []
    for n, tipo, y in zip(prueba['nombres'], prueba['tipos'], prueba['Y']):
        img = cv2.imread(os.path.join(carpeta, str(n)))
        rc = detectar_carril(img, p_cnn)
        ro = detectar_carril(img, p_cv)
        # la curvatura de la visión clásica va en 1/anchos de carril / curvatura_suelo_max:
        # se pasa a la escala de la etiqueta (1/m / curvatura_max)
        k_cv = p_cv.get('curvatura_suelo_max', 1.0) / (2 * E['semiancho_m']) / E['curvatura_max']
        filas.append([str(n), str(tipo), *y,
                      rc['validez'], rc['valido'], rc['desplazamiento'], rc['angulo'], rc['curvatura'],
                      ro['validez'], ro['valido'], ro['desplazamiento'], ro['angulo'],
                      ro['curvatura'] * k_cv])
    os.makedirs(os.path.join(DIR, 'logs'), exist_ok=True)
    cab = ['imagen', 'tipo', 'v_desp', 'v_ang', 'v_curv', 'v_valido',
           'cnn_validez', 'cnn_valido', 'cnn_desp', 'cnn_ang', 'cnn_curv',
           'cv_validez', 'cv_valido', 'cv_desp', 'cv_ang', 'cv_curv']
    with open(os.path.join(DIR, 'logs', 'cnn_carril_prueba.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cab)
        for r in filas:
            w.writerow([r[0], r[1]] + ['%.4f' % v for v in r[2:]])
    A = np.array([r[2:] for r in filas], float)
    tipos = np.array([r[1] for r in filas])
    umbral_signo = 0.04 / E['semiancho_m'] / E['desplazamiento_max']   # 4 cm
    metricas = {}
    print('\nPrueba (capturas/curvas, verdad del simulador). Errores sobre las imágenes que cada '
          'método da por válidas; desplazamiento y ángulo normalizados (1 = semiancho / 45°).')
    print('{:6s} {:6s} {:>7s} {:>9s} {:>10s} {:>9s} {:>9s} {:>9s}'.format(
        'tramo', 'método', 'válido', 'MAE desp', 'signo ok', 'MAE ang', 'corr ang', 'corr curv'))
    for tramo in ('recta', 'curva'):
        m = tipos == tramo
        for nombre, c in (('cnn', 4), ('opencv', 9)):
            val = A[m, c + 1] > 0.5
            v = A[m][val]
            d, a, k = v[:, c + 2], v[:, c + 3], v[:, c + 4]
            gd, ga, gk = v[:, 0], v[:, 1], v[:, 2]
            fuerte = np.abs(gd) >= umbral_signo
            res = {'valido': float(val.mean()),
                   'mae_desp': float(np.abs(d - gd).mean()) if len(v) else None,
                   'signo_desp': float((np.sign(d[fuerte]) == np.sign(gd[fuerte])).mean())
                   if fuerte.any() else None,
                   'mae_ang': float(np.abs(a - ga).mean()) if len(v) else None,
                   'corr_ang': float(np.corrcoef(a, ga)[0, 1]) if len(v) > 2 else None,
                   'corr_curv': float(np.corrcoef(k, gk)[0, 1]) if len(v) > 2 and k.std() > 0 else None}
            metricas['{}_{}'.format(nombre, tramo)] = res
            print('{:6s} {:6s} {:7.0%} {:9.3f} {:>10s} {:9.3f} {:9.2f} {:9.2f}'.format(
                tramo, nombre, res['valido'], res['mae_desp'] or np.nan,
                '%.0f%%' % (100 * res['signo_desp']) if res['signo_desp'] is not None else '-',
                res['mae_ang'] or np.nan, res['corr_ang'] or np.nan, res['corr_curv'] or np.nan))
    figura_prueba(A, tipos, args)
    metricas['real'] = figura_real(args, p_cnn)
    datos_modelo = {'perfil_carril': {k: p_cnn[k] for k in ('cnn_recorte_y', 'cnn_entrada')},
                    'etiquetas': E, 'umbrales_mascara': meta['umbrales'],
                    'metricas_prueba': metricas}
    ruta_json = os.path.join(DIR, os.path.splitext(args.modelo)[0] + '.json')
    if info_ent is None and os.path.exists(ruta_json):
        with open(ruta_json) as f:
            info_ent = json.load(f).get('entrenamiento')
    datos_modelo['entrenamiento'] = info_ent
    with open(ruta_json, 'w') as f:
        json.dump(datos_modelo, f, indent=2, ensure_ascii=False)
    print('Métricas en', os.path.relpath(ruta_json, DIR))


def figura_prueba(A, tipos, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Tamaño al que sale en la memoria (ancho del texto), para que la letra se lea
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9})
    fig, ejes = plt.subplots(1, 3, figsize=(6.5, 2.9))
    titulos = ['Desplazamiento lateral', 'Ángulo del carril', 'Curvatura']
    unidades = ['semianchos, 0,12 m', '× 45°', '× 2,5 m⁻¹']
    for j, ax in enumerate(ejes):
        for nombre, c, color in (('OpenCV', 9, '#999999'), ('CNN', 4, '#1f5fbf')):
            for tramo, marca in (('recta', 'o'), ('curva', '^')):
                m = (tipos == tramo) & (A[:, c + 1] > 0.5)
                ax.scatter(A[m, j], A[m, c + 2 + j], s=7, marker=marca, color=color, alpha=0.6,
                           label='{}, {}'.format(nombre, tramo))
        ax.plot([-1, 1], [-1, 1], 'k--', lw=0.8, label='ideal')
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
        ax.set_title(titulos[j])
        ax.set_xlabel('verdad ({})'.format(unidades[j]))
        ax.set_ylabel('estimación' if j == 0 else '')
        ax.grid(alpha=0.3)
    fig.legend(*ejes[0].get_legend_handles_labels(), fontsize=8, ncol=5, loc='lower center',
               columnspacing=1.0, handletextpad=0.3)
    fig.suptitle('Carril estimado frente a la verdad del simulador (240 imágenes de prueba)', fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(os.path.join(DIR, 'figuras'), exist_ok=True)
    fig.savefig(os.path.join(DIR, 'figuras', 'cnn_carril_prueba.png'), dpi=300)
    plt.close(fig)


def figura_real(args, p_cnn):
    """Segmentación de la red frente a la máscara semiautomática en una
    muestra de imágenes reales, y hoja con las predicciones."""
    from percepcion_carril import _red_cnn, entrada_cnn
    d = cargar(args.datos, 'real.npz')
    rng = np.random.default_rng(1)
    idx = rng.choice(len(d['X']), min(24, len(d['X'])), replace=False)
    net = _red_cnn(p_cnn['cnn_modelo'])
    tp = fp = fn = 0.0
    hoja = []
    for i in idx:
        x = d['X'][i].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        net.setInput(x)
        reg, seg = net.forward(['reg', 'seg'])
        pr = seg[0, 0] > 0.5
        gt = d['S'][i] > 127
        w = d['W'][i] > 127
        tp += (pr & gt & w).sum(); fp += (pr & ~gt & w).sum(); fn += (~pr & gt & w).sum()
        rgb = d['X'][i][:, :, ::-1].copy()
        m = cv2.resize(pr.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        rgb[m] = (0, 200, 0)
        rgb = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.putText(rgb, 'v=%.2f d=%+.2f a=%+.2f' % (reg[0, 3], reg[0, 0], reg[0, 1]), (3, 185),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        hoja.append(rgb)
    while len(hoja) % 8:
        hoja.append(np.zeros_like(hoja[0]))
    cv2.imwrite(os.path.join(DIR, 'figuras', 'cnn_carril_real.png'),
                np.vstack([np.hstack(hoja[k:k + 8]) for k in range(0, len(hoja), 8)]))
    res = {'precision_seg': float(tp / max(tp + fp, 1)), 'exhaustividad_seg': float(tp / max(tp + fn, 1)),
           'iou_seg': float(tp / max(tp + fp + fn, 1))}
    print('Reales (muestra de {}): segmentación precisión {:.2f}, exhaustividad {:.2f}, IoU {:.2f} '
          '(frente a la máscara semiautomática)'.format(len(idx), res['precision_seg'],
                                                        res['exhaustividad_seg'], res['iou_seg']))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = ap.add_mutually_exclusive_group(required=True)
    modo.add_argument('--entrenar', action='store_true')
    modo.add_argument('--evaluar', action='store_true')
    modo.add_argument('--figura', action='store_true',
                      help='solo redibuja la figura con logs/cnn_carril_prueba.csv')
    ap.add_argument('--perfil', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--perfil-opencv', default=os.path.join(DIR, 'perfiles', 'perfil_sim.json'),
                    help='perfil con la visión clásica con la que se compara')
    ap.add_argument('--datos', default=os.path.join(DIR, 'datos_cnn'))
    ap.add_argument('--modelo', default='modelos/cnn_carril.onnx', help='relativo a p3/')
    ap.add_argument('--iteraciones', type=int, default=4000)
    ap.add_argument('--lote', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--frac-reg', type=float, default=0.5,
                    help='fracción de cada lote con imágenes de simulación con regresión')
    ap.add_argument('--frac-real', type=float, default=0.25,
                    help='fracción de cada lote con imágenes reales (solo segmentación); '
                         'el resto del lote, simulación sin pose')
    ap.add_argument('--peso-reg', type=float, default=4.0, help='peso de la regresión frente a la segmentación')
    ap.add_argument('--frac-val', type=float, default=0.15)
    ap.add_argument('--cada', type=int, default=250, help='iteraciones entre validaciones')
    ap.add_argument('--semilla', type=int, default=0)
    args = ap.parse_args()
    if args.figura:
        with open(os.path.join(DIR, 'logs', 'cnn_carril_prueba.csv')) as f:
            filas = list(csv.reader(f))[1:]
        figura_prueba(np.array([r[2:] for r in filas], float), np.array([r[1] for r in filas]), args)
        return
    p = cargar_perfil(args.perfil)['carril']
    args.ancho, args.alto = p['cnn_entrada']
    info = entrenar(args) if args.entrenar else None
    evaluar(args, info)


if __name__ == '__main__':
    main()
