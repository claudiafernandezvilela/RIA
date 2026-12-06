#!/usr/bin/env python3
"""
Práctica 3 — Figura de la calibración de la detección del guía (CSV de
evaluar_guia.py, ya retirado del repositorio) y ajuste de la normalización.

    python analisis/dibujar_evaluacion_guia.py datos/evaluacion_guia.csv \
        --salida figuras/evaluacion_guia.png

Paneles:
  (a) x normalizada (tras deshacer el volteo) frente al rumbo real hacia el
      guía: la x mide el rumbo, independientemente de la distancia;
  (b) ancho de la caja frente a la distancia real, con el ajuste a/d + b;
  (c) altura de la caja frente a la distancia: depende del rumbo del guía
      y no sirve como tamaño.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ANCHO_IMAGEN = 480.0


def leer(ruta):
    with open(ruta) as f:
        filas = [r for r in csv.DictReader(f) if r['detectado'] == '1']
    claves = ['distancia_m', 'rumbo_grados', 'x_px', 'ancho_px', 'alto_px',
              'guia_rot_grados', 'confianza']
    return {k: np.array([float(r[k]) for r in filas]) for k in claves}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--salida', default=None)
    ap.add_argument('--ancho-ref', type=float, default=260.0)
    args = ap.parse_args()

    d = leer(args.csv)
    rot = np.mod(d['guia_rot_grados'], 360.0)
    # Guía en una recta (rumbo múltiplo de 90°) o girando en una curva
    recta = np.min(np.abs(((rot + 45) % 90) - 45)[:, None], axis=1) < 3.0
    x_norm = ((ANCHO_IMAGEN - d['x_px']) - ANCHO_IMAGEN / 2) / (ANCHO_IMAGEN / 2)

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))

    # (a) x frente al rumbo
    m, b = np.polyfit(d['rumbo_grados'], x_norm, 1)
    sc = ax[0].scatter(d['rumbo_grados'], x_norm, c=d['distancia_m'], cmap='viridis',
                       s=30, edgecolors='k', linewidths=0.3, label='detección')
    xs = np.array([-25, 25])
    ax[0].plot(xs, m * xs + b, 'k--', label='ajuste: {:.4f}·rumbo {:+.3f}'.format(m, b))
    print('(a) x_norm = {:.4f} · rumbo_grados {:+.3f}  ->  ±1 a ±{:.0f}°'.format(
        m, b, 1 / m))
    ax[0].set_xlabel('rumbo real hacia el guía (grados, > 0 a la derecha)')
    ax[0].set_ylabel('x normalizada de la detección (adimensional, [-1, 1])')
    ax[0].set_title('(a) Posición horizontal frente al rumbo')
    ax[0].legend(loc='upper left', fontsize=8)
    ax[0].grid(alpha=0.3)
    fig.colorbar(sc, ax=ax[0], label='distancia real entre centros (m)')

    # (b) ancho frente a la distancia (solo guía en recta para el ajuste)
    A = np.stack([1.0 / d['distancia_m'][recta], np.ones(recta.sum())], axis=1)
    (a, c), *_ = np.linalg.lstsq(A, d['ancho_px'][recta], rcond=None)
    ds = np.linspace(0.3, 1.0, 50)
    ax[1].scatter(d['distancia_m'][recta], d['ancho_px'][recta], s=30, c='tab:blue',
                  edgecolors='k', linewidths=0.3, label='guía en una recta')
    ax[1].scatter(d['distancia_m'][~recta], d['ancho_px'][~recta], s=30, c='tab:orange',
                  marker='^', edgecolors='k', linewidths=0.3, label='guía girando (curva)')
    ax[1].plot(ds, a / ds + c, 'k--', label='ajuste: {:.0f}/d {:+.0f} px'.format(a, c))
    ax[1].axhline(args.ancho_ref, color='tab:red', ls=':',
                  label='ancho_ref_px = {:.0f} (tamaño = 1)'.format(args.ancho_ref))
    print('(b) ancho_px = {:.1f}/d {:+.1f}  (rectas, {} detecciones)'.format(
        a, c, recta.sum()))
    for dc in (0.25, 0.35, 0.50, 0.70):
        print('    a {:.2f} m entre centros: ancho {:.0f} px, tamaño {:.2f}'.format(
            dc, a / dc + c, (a / dc + c) / args.ancho_ref))
    ax[1].set_xlabel('distancia real entre los centros de los robots (m)')
    ax[1].set_ylabel('ancho de la caja detectada (px)')
    ax[1].set_title('(b) Ancho de la caja frente a la distancia')
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)

    # (c) altura frente a la distancia
    ax[2].scatter(d['distancia_m'][recta], d['alto_px'][recta], s=30,
                  c=rot[recta], cmap='twilight', vmin=0, vmax=360,
                  edgecolors='k', linewidths=0.3, label='guía en una recta')
    ax[2].scatter(d['distancia_m'][~recta], d['alto_px'][~recta], s=30, marker='^',
                  c='tab:orange', edgecolors='k', linewidths=0.3, label='guía girando (curva)')
    for r0 in np.unique(np.round(rot[recta])):
        sel = recta & (np.round(rot) == r0)
        ax[2].annotate('rumbo del guía {:.0f}°'.format(r0),
                       (d['distancia_m'][sel].max(), d['alto_px'][sel].mean()),
                       fontsize=8, ha='right', va='bottom')
    ax[2].set_xlabel('distancia real entre los centros de los robots (m)')
    ax[2].set_ylabel('altura de la caja detectada (px)')
    ax[2].set_title('(c) Altura de la caja: depende del rumbo del guía')
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)

    fig.suptitle('Calibración de la detección del guía (detected_object) en simulación, tilt 105')
    fig.tight_layout()
    salida = args.salida or os.path.splitext(args.csv)[0] + '.png'
    os.makedirs(os.path.dirname(os.path.abspath(salida)), exist_ok=True)
    fig.savefig(salida, dpi=120)
    print('figura en', salida)


if __name__ == '__main__':
    main()
