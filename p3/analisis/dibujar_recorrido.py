#!/usr/bin/env python3
"""
Práctica 3 — Figura del recorrido del guía (línea central del carril) a
partir del CSV de grabar_recorrido_guia.py.

    python3 analisis/dibujar_recorrido.py datos/recorrido_guia.csv \
        --salida figuras/recorrido_guia.png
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
        filas = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in filas]) for k in filas[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--salida', default=None)
    args = ap.parse_args()

    d = leer(args.csv)
    x, z = d['x_mm'] / 1000.0, d['z_mm'] / 1000.0
    # Velocidad de giro del guía (grados/s) para marcar las curvas
    rot = np.unwrap(np.radians(d['rot_y_grados']))
    w = np.degrees(np.gradient(rot, d['t_s']))

    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(x, z, c=np.abs(w), s=6, cmap='viridis',
                    label='recorrido del guía')
    ax.plot(x[0], z[0], 'o', color='tab:red', ms=9, label='inicio')
    ax.plot(x[-1], z[-1], 's', color='black', ms=7, label='fin')
    ax.set_aspect('equal')
    ax.set_xlabel('x del simulador (m)')
    ax.set_ylabel('z del simulador (m)')
    ax.set_title('Recorrido del guía en la RoboboCity (línea central del carril)')
    ax.grid(alpha=0.3)
    ax.legend(loc='best')
    fig.colorbar(sc, ax=ax, shrink=0.8,
                 label='velocidad de giro del guía |dθ/dt| (grados/s)')
    fig.tight_layout()

    salida = args.salida or os.path.splitext(args.csv)[0] + '.png'
    os.makedirs(os.path.dirname(os.path.abspath(salida)), exist_ok=True)
    fig.savefig(salida, dpi=130)
    print('{} muestras, {:.1f} s, figura en {}'.format(len(x), d['t_s'][-1], salida))


if __name__ == '__main__':
    main()
