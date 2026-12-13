#!/usr/bin/env python3
"""
Práctica 3 — Figura del entrenamiento de la política final (c4_ruido).

Lee los monitores de entrenamiento (una fila por episodio) de las dos fases:
  logs/monitor_c4_cnn3.monitor.csv   fase 1: SAC desde cero, perfil_sim.json
  logs/monitor_c4_ruido.monitor.csv  fase 2: afinado con aleatorización de dominio
y las encadena sobre el eje de pasos acumulados.

Paneles:
  (a) recompensa por episodio y media móvil de 10 episodios;
  (b) cómo terminan los episodios, agrupados por tramos de TRAMO pasos
      (cada episodio cuenta en el tramo en el que acaba): completo (llega
      a 500 pasos), contacto con el guía, guía perdido, fuera del carril,
      atascado o parada operativa.

    python3 analisis/dibujar_entrenamiento.py
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
FASES = [('Fase 1: c4_cnn3 (desde cero)', 'monitor_c4_cnn3.monitor.csv'),
         ('Fase 2: c4_ruido (afinado con ruido)', 'monitor_c4_ruido.monitor.csv')]
CAUSAS = [('completo', 'completo (500 pasos)', 'tab:green'),
          ('choque', 'contacto con el guía', 'tab:red'),
          ('perdido', 'guía perdido', 'tab:orange'),
          ('fuera_max', 'fuera del carril', 'tab:purple'),
          ('atascado', 'atascado', 'tab:brown'),
          ('parada_operativa', 'parada operativa', 'tab:gray')]
VENTANA = 10
TRAMO = 2500


def leer(ruta):
    with open(ruta) as f:
        f.readline()                     # cabecera JSON del Monitor
        filas = list(csv.DictReader(f))
    for r in filas:
        r['r'], r['l'] = float(r['r']), int(r['l'])
        fallos = [k for k, _, _ in CAUSAS[1:] if r[k] == 'True']
        r['causa'] = fallos[0] if fallos else 'completo'
    return filas


def media_movil(x, n=VENTANA):
    x = np.asarray(x, float)
    return np.array([x[max(0, i - n + 1):i + 1].mean() for i in range(len(x))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--salida', default=os.path.join(DIR, 'figuras', 'entrenamiento.png'))
    args = ap.parse_args()

    # Tamaño al que sale en la memoria (ancho del texto), para que la letra se lea
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9})
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.5, 4.3), sharex=True)
    inicio = 0
    fin_ep, causas, fines = [], [], []
    for i, (nombre, fichero) in enumerate(FASES):
        filas = leer(os.path.join(DIR, 'logs', fichero))
        x = inicio + np.cumsum([r['l'] for r in filas])
        rec = [r['r'] for r in filas]
        a.scatter(x, rec, s=7, alpha=0.4, color=f'C{i}', label=f'{nombre}: episodio')
        a.plot(x, media_movil(rec), color=f'C{i}', lw=2, label=f'{nombre}: media de {VENTANA}')
        if i > 0:
            for eje in (a, b):
                eje.axvline(inicio, color='k', ls=':', lw=1)
            a.annotate('  inicio del afinado', (inicio, 1), xycoords=('data', 'axes fraction'), va='top', fontsize=8)
        fin_ep += list(x)
        causas += [r['causa'] for r in filas]
        inicio = x[-1]
        fines.append(float(inicio))

    fin_ep, causas = np.array(fin_ep), np.array(causas)
    # Bordes de los tramos: cada fase empieza los suyos, para no mezclar
    # episodios de las dos en una misma barra (el último de cada fase es corto)
    bordes = [0.0]
    for fin in fines:
        bordes += list(np.arange(bordes[-1] + TRAMO, fin, TRAMO)) + [fin]
    bordes = np.array(bordes)
    tramo = np.searchsorted(bordes, fin_ep, side='left') - 1
    centros = (bordes[:-1] + bordes[1:]) / 2
    anchos = np.diff(bordes) * 0.9
    base = np.zeros(len(centros))
    for causa, etiqueta, color in CAUSAS:
        n = np.array([np.sum((tramo == k) & (causas == causa)) for k in range(len(centros))])
        b.bar(centros, n, width=anchos, bottom=base, color=color, label=etiqueta)
        base += n

    a.set_ylabel('recompensa (adimensional)')
    a.set_title('(a) Recompensa por episodio durante el entrenamiento')
    a.grid(alpha=0.3)
    a.set_ylim(-470, 720)
    a.legend(fontsize=7.5, loc='lower center', ncol=2, columnspacing=1.0)
    b.set_ylabel(f'episodios por {TRAMO} pasos')
    b.set_xlabel('pasos de entrenamiento acumulados (1 paso = 1 orden cmd_vel)')
    b.set_title('(b) Cómo terminan los episodios')
    b.grid(alpha=0.3)
    b.set_ylim(0, 68)                  # hueco para la leyenda
    b.legend(fontsize=7.5, ncol=3, loc='upper center')
    fig.suptitle('Entrenamiento SAC de la política final en simulación (configuración C4)', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(args.salida, dpi=300)
    print('figura:', args.salida)


if __name__ == '__main__':
    main()
