#!/usr/bin/env python3
"""
Práctica 3 — Figuras de la evaluación del detector de carril (CSV de
evaluar_carril.py, ya retirado del repositorio) y resumen numérico.

    python analisis/dibujar_evaluacion_carril.py datos/evaluacion_carril.csv \
        --salida figuras/evaluacion_carril.png

Tres paneles:
  (a) desplazamiento detectado frente al desplazamiento lateral real,
  (b) ángulo detectado frente al giro real respecto al carril,
  (c) porcentaje de detecciones válidas para cada combinación.
En (a) y (b) solo se dibujan las detecciones válidas, con la recta de
mínimos cuadrados.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def leer(ruta):
    with open(ruta) as f:
        filas = [r for r in csv.DictReader(f) if r['colocado'] == '1']
    return {k: np.array([float(r[k]) for r in filas]) for k in filas[0]}


def ajuste(x, y):
    m, b = np.polyfit(x, y, 1)
    rmse = float(np.sqrt(np.mean((y - (m * x + b)) ** 2)))
    r = float(np.corrcoef(x, y)[0, 1])
    return m, b, rmse, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--salida', default=None)
    args = ap.parse_args()

    d = leer(args.csv)
    v = d['valido'] == 1
    lat_cm = d['lateral_m'] * 100.0
    giro = d['giro_grados']
    print('Poses colocadas: {}   válidas: {} ({:.0f} %)'.format(
        v.size, v.sum(), 100.0 * v.mean()))

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))

    # (a) desplazamiento
    sc = ax[0].scatter(lat_cm[v], d['desplazamiento'][v], c=giro[v], cmap='coolwarm',
                       vmin=-20, vmax=20, s=30, edgecolors='k', linewidths=0.3,
                       label='detección válida')
    m, b, rmse, r = ajuste(lat_cm[v], d['desplazamiento'][v])
    xs = np.linspace(lat_cm.min(), lat_cm.max(), 2)
    ax[0].plot(xs, m * xs + b, 'k--',
               label='ajuste: {:+.3f}·x {:+.2f} (r = {:.2f})'.format(m, b, r))
    print('(a) desplazamiento = {:+.3f} · lateral_cm {:+.3f}   r = {:.2f}   '
          'RMSE = {:.3f}'.format(m, b, r, rmse))
    ax[0].set_xlabel('desplazamiento lateral real del robot (cm, > 0 a la derecha)')
    ax[0].set_ylabel('desplazamiento detectado (adimensional, [-1, 1])')
    ax[0].set_title('(a) Desplazamiento detectado frente al real')
    ax[0].legend(loc='upper left', fontsize=8)
    ax[0].grid(alpha=0.3)
    fig.colorbar(sc, ax=ax[0], label='giro real respecto al carril (grados)')

    # (b) ángulo
    sc = ax[1].scatter(giro[v], d['angulo'][v], c=lat_cm[v], cmap='viridis',
                       s=30, edgecolors='k', linewidths=0.3, label='detección válida')
    m, b, rmse, r = ajuste(giro[v], d['angulo'][v])
    xs = np.linspace(giro.min(), giro.max(), 2)
    ax[1].plot(xs, m * xs + b, 'k--',
               label='ajuste: {:+.4f}·x {:+.2f} (r = {:.2f})'.format(m, b, r))
    print('(b) angulo = {:+.4f} · giro_grados {:+.3f}   r = {:.2f}   RMSE = {:.3f}'
          .format(m, b, r, rmse))
    ax[1].set_xlabel('giro real del robot respecto al carril (grados, > 0 a la derecha)')
    ax[1].set_ylabel('ángulo detectado (adimensional, [-1, 1])')
    ax[1].set_title('(b) Ángulo detectado frente al giro real')
    ax[1].legend(loc='upper right', fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.colorbar(sc, ax=ax[1], label='desplazamiento lateral real (cm)')

    # (c) porcentaje de válidas
    lats, giros = np.unique(lat_cm), np.unique(giro)
    tabla = np.full((giros.size, lats.size), np.nan)
    for i, g in enumerate(giros):
        for j, l in enumerate(lats):
            sel = (giro == g) & (lat_cm == l)
            if sel.any():
                tabla[i, j] = 100.0 * v[sel].mean()
    im = ax[2].imshow(tabla, origin='lower', cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')
    for i in range(giros.size):
        for j in range(lats.size):
            if not np.isnan(tabla[i, j]):
                ax[2].text(j, i, '{:.0f}'.format(tabla[i, j]), ha='center', va='center')
    ax[2].set_xticks(range(lats.size), ['{:+.0f}'.format(l) for l in lats])
    ax[2].set_yticks(range(giros.size), ['{:+.0f}'.format(g) for g in giros])
    ax[2].set_xlabel('desplazamiento lateral real (cm)')
    ax[2].set_ylabel('giro real respecto al carril (grados)')
    ax[2].set_title('(c) Detecciones válidas (% de las rectas)')
    fig.colorbar(im, ax=ax[2], label='detecciones válidas (%)')

    fig.suptitle('Detector de carril frente a la verdad del simulador (rectas del anillo, '
                 'tilt 105)')
    fig.tight_layout()
    salida = args.salida or os.path.splitext(args.csv)[0] + '.png'
    os.makedirs(os.path.dirname(os.path.abspath(salida)), exist_ok=True)
    fig.savefig(salida, dpi=120)
    print('figura en', salida)


if __name__ == '__main__':
    main()
