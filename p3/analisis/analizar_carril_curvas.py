#!/usr/bin/env python3
"""
Práctica 3 — Evaluación del detector de carril en rectas y curvas con las
imágenes de capturar_curvas.py (no necesita ROS ni el simulador).

Compara la configuración del perfil ("antes") con la misma configuración
más los cambios de --cambios ("después") y guarda:
  - un CSV por imagen y configuración,
  - un resumen por tipo de tramo (recta / curva),
  - una figura con el desplazamiento detectado frente al lateral real,
  - imágenes de depuración de las curvas.

    python3 analisis/analizar_carril_curvas.py
    python3 analisis/analizar_carril_curvas.py --cambios '{"carril_propio": true}'

Convenios: lateral real > 0 = robot a la derecha del centro del carril;
el detector da desplazamiento > 0 en ese mismo caso. Las imágenes ya están
preparadas (preparar_imagen) y no se vuelven a voltear.
"""

import argparse
import csv
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
sys.path.insert(0, DIR)
from percepcion_carril import cargar_perfil, detectar_carril, dibujar  # noqa: E402

LATERAL_MIN_SIGNO = 0.04      # m: a partir de aquí se exige el signo correcto
DESP_SALTO = 0.95             # |desplazamiento| que indica el carril contrario


def evaluar(filas, carpeta, p, depuracion=None):
    res = []
    if depuracion:
        os.makedirs(depuracion, exist_ok=True)
    for f in filas:
        img = cv2.imread(os.path.join(carpeta, f['imagen']))
        r = detectar_carril(img, p)
        res.append(r)
        if depuracion and f['tipo'] == 'curva':
            cv2.imwrite(os.path.join(depuracion, f['imagen']), dibujar(img, r, p))
    return res


def resumen(filas, res):
    out = {}
    for tipo in ('recta', 'curva'):
        idx = [i for i, f in enumerate(filas) if f['tipo'] == tipo]
        val = [i for i in idx if res[i]['valido']]
        lat = np.array([float(filas[i]['dc_m']) for i in val])
        des = np.array([res[i]['desplazamiento'] for i in val])
        con_signo = np.abs(lat) >= LATERAL_MIN_SIGNO
        mal_signo = int(np.sum(np.sign(des[con_signo]) != np.sign(lat[con_signo])))
        saltos = int(np.sum((np.abs(lat) <= 0.04) & (np.abs(des) >= DESP_SALTO)))
        r = float(np.corrcoef(lat, des)[0, 1]) if len(val) > 2 else float('nan')
        out[tipo] = {
            'imagenes': len(idx),
            'validas_pct': 100.0 * len(val) / max(len(idx), 1),
            'signo_mal_pct': 100.0 * mal_signo / max(int(con_signo.sum()), 1),
            'salto_carril_pct': 100.0 * saltos / max(len(val), 1),
            'correlacion': r,
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--carpeta', default=os.path.join(DIR, 'capturas', 'curvas'))
    # "antes": el detector clásico de c4_s1 (perfil guardado con ese modelo)
    ap.add_argument('--perfil', default=os.path.join(DIR, 'modelos', 'p3_sac_c4_s1.json'))
    ap.add_argument('--cambios', default=None,
                    help='JSON con claves del bloque carril para la configuración "después"')
    ap.add_argument('--figura', default=os.path.join(DIR, 'figuras', 'carril_curvas.png'))
    args = ap.parse_args()

    with open(os.path.join(args.carpeta, 'verdad.csv')) as f:
        filas = [r for r in csv.DictReader(f) if r['colocado'] == '1']
    p0 = dict(cargar_perfil(args.perfil)['carril'], metodo='opencv')   # siempre la visión clásica
    configs = [('antes', p0)]
    if args.cambios:
        configs.append(('despues', dict(p0, **json.loads(args.cambios))))

    resultados = {}
    for nombre, p in configs:
        res = evaluar(filas, args.carpeta, p,
                      depuracion=os.path.join(args.carpeta, 'depuracion_' + nombre))
        resultados[nombre] = res
        with open(os.path.join(args.carpeta, 'deteccion_' + nombre + '.csv'), 'w',
                  newline='') as f:
            w = csv.writer(f)
            w.writerow(['imagen', 'tipo', 's_m', 'lateral_m', 'giro_grados', 'dc_m',
                        'valido', 'validez', 'desplazamiento', 'angulo', 'curvatura', 'filas'])
            for fi, r in zip(filas, res):
                w.writerow([fi['imagen'], fi['tipo'], fi['s_m'], fi['lateral_m'],
                            fi['giro_grados'], fi['dc_m'], int(r['valido']),
                            '%.3f' % r['validez'], '%.3f' % r['desplazamiento'],
                            '%.3f' % r['angulo'], '%.3f' % r['curvatura'], len(r['puntos'])])
        print('\n==', nombre)
        pans = sorted({float(f.get('pan_grados', 0) or 0) for f in filas})
        for pan in pans:
            idx = [i for i, f in enumerate(filas) if float(f.get('pan_grados', 0) or 0) == pan]
            for tipo, m in resumen([filas[i] for i in idx], [res[i] for i in idx]).items():
                print('pan {:+4.0f}  {:6s} n={imagenes:3d}  válidas {validas_pct:5.1f} %  signo mal '
                      '{signo_mal_pct:5.1f} %  carril contrario {salto_carril_pct:5.1f} %  '
                      'r={correlacion:+.2f}'.format(pan, tipo, **m))

    # Figura: desplazamiento detectado frente al lateral real
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    marcas = {'antes': ('o', 'tab:gray'), 'despues': ('^', 'tab:blue')}
    for ax, tipo in zip(ejes, ('recta', 'curva')):
        for nombre, res in resultados.items():
            idx = [i for i, f in enumerate(filas) if f['tipo'] == tipo and res[i]['valido']
                   and float(f.get('pan_grados', 0) or 0) == 0]
            lat = [float(filas[i]['dc_m']) * 100 for i in idx]
            des = [res[i]['desplazamiento'] for i in idx]
            n = sum(f['tipo'] == tipo and float(f.get('pan_grados', 0) or 0) == 0 for f in filas)
            m, c = marcas[nombre]
            ax.scatter(lat, des, marker=m, color=c, alpha=0.6, s=28,
                       label='{} ({} de {} válidas)'.format(nombre, len(idx), n))
        ax.axhline(0, color='0.8', lw=1)
        ax.axvline(0, color='0.8', lw=1)
        ax.set_title('Tramos en ' + tipo)
        ax.set_xlabel('Distancia real al centro del carril (cm, > 0 derecha)')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(alpha=0.3)
    ejes[0].set_ylabel('Desplazamiento detectado (adimensional)')
    fig.suptitle('Detector de carril: desplazamiento detectado frente al real')
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.figura), exist_ok=True)
    fig.savefig(args.figura, dpi=130)
    print('\nFigura:', args.figura)


if __name__ == '__main__':
    main()
