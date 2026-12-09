#!/usr/bin/env python3
"""Compara dos ONNX de la CNN del carril sobre las imágenes REALES sin anotar
del robot (eval/*/img_*/crudas). Sin verdad del real, mide:
  - sesgo del ángulo: media del ángulo en tramos rectos (|curv| < 0,2) con
    el robot siguiendo el carril; en promedio debería ser ~0
  - ruido: mediana de |cambio| entre imágenes seguidas (0,15 s; el robot casi
    no se mueve entre ellas): cuanto menos, más estable
  - validez media y fracción válida
  - imagen de calibración (capturas/real_calib/crudas, robot centrado)
Salidas crudas: sin cnn_sesgo_* ni cnn_escala.
Uso: python3 analisis/comparar_cnn_carril.py modelos/cnn_carril_v1.onnx modelos/cnn_carril_v2.onnx
"""
import glob, os, sys
import cv2
import numpy as np
DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DIR)
from percepcion_carril import cargar_perfil, detectar_carril_cnn

p0 = dict(cargar_perfil(os.path.join(DIR, 'perfiles', 'perfil_real.json'))['carril'])
for k in ('cnn_sesgo_desplazamiento', 'cnn_sesgo_angulo', 'cnn_escala'):
    p0.pop(k, None)
carpetas = sorted(glob.glob(os.path.join(DIR, 'eval', '*', 'img_*', 'crudas')))
calib = sorted(glob.glob(os.path.join(DIR, 'capturas', 'real_calib', 'crudas', '*.jpg')))

def correr(modelo, rutas):
    p = dict(p0, cnn_modelo=modelo)
    r = []
    for f in rutas:
        c = detectar_carril_cnn(cv2.imread(f), p)
        r.append([c['validez'], c['desplazamiento'], c['angulo'], c['curvatura']])
    return np.array(r)

for modelo in sys.argv[1:]:
    todos, saltos = [], []
    for d in carpetas:
        rutas = sorted(glob.glob(os.path.join(d, 'paso_*.jpg')))[::2]
        r = correr(modelo, rutas)
        todos.append(r)
        ok = (r[1:, 0] > 0.5) & (r[:-1, 0] > 0.5)
        saltos.append(np.abs(np.diff(r[:, 1:], axis=0))[ok])
    r = np.concatenate(todos); s = np.concatenate(saltos)
    v = r[:, 0] > 0.5
    recta = v & (np.abs(r[:, 3]) < 0.2)
    rc = correr(modelo, calib)
    print('\n' + modelo)
    print('  imágenes {}  válidas {:.0%}  validez media {:.2f}'.format(len(r), v.mean(), r[:, 0].mean()))
    print('  recta ({} img): ángulo medio {:+.3f} (mediana {:+.3f}), desplazamiento medio {:+.3f}'.format(
        recta.sum(), r[recta, 2].mean(), np.median(r[recta, 2]), r[recta, 1].mean()))
    print('  ruido entre imágenes seguidas (mediana |Δ|): desp {:.3f}  áng {:.3f}  curv {:.3f}'.format(*np.median(s, 0)))
    print('  calibración (robot centrado, {} img): desp {:+.3f}  áng {:+.3f}  curv {:+.3f}  validez {:.2f}'.format(
        len(rc), rc[:, 1].mean(), rc[:, 2].mean(), rc[:, 3].mean(), rc[:, 0].mean()))
