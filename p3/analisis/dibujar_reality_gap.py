#!/usr/bin/env python3
"""
Práctica 3 — Figura del reality gap: política final (c4_ruido) en el robot
real antes y después de los ajustes.

Lee:
  eval/c4_ruido/episodios.csv                  simulación
  datos/vueltas_real.csv                       todas las vueltas reales
  datos/calibracion_real/guia.csv              tamaño del guía según la CNN (7/12)
  datos/calibracion_real/guia_suelo_yolo.csv   base de la caja de YOLO (10/12)
  datos/calibracion_real/medidas_10dic.csv     medidas a mano (metro), 10/12

Etapas de las vueltas, por la fecha en que cambió el sistema:
  A  hasta el 9/12 por la tarde: CNN del guía y CNN del carril v1
  B  desde el 9/12 18:00: YOLO para el guía y CNN del carril v2
  C  desde el 10/12 13:30: además, calibración completa (incluye también las
     pruebas de ajuste posteriores, algunas de las cuales empeoraron)

En (a) se comparan antes (A) y después (B y C juntas) de los ajustes: B y C no
son comparables entre sí, porque en C se siguieron probando cambios. El desglose
por etapas se imprime por pantalla y está en la tabla 4 de la memoria.

Métrica de (a): vueltas que llegan a PASOS_META pasos. No depende del
--pasos-max de cada día (250, 400 o 600) y cuenta igual las cortadas a mano.
Solo se descartan las pruebas cortas (--pasos-max 80/100) que terminaron bien:
no podían llegar a la meta. Los fallos tempranos sí cuentan.

    python3 analisis/dibujar_reality_gap.py
"""

import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/
PASOS_META = 250
ETAPAS = [('A', '2026-12-07'), ('B', '2026-12-09 18:00'), ('C', '2026-12-10 13:30')]
SUELO_A, SUELO_F0 = 156.5, 119.6   # perfil_real.json: yolo_suelo_a, yolo_suelo_f0
TAM_POR_DIST = 0.29                # en simulación, tamaño = 0,29 / distancia


def leer(*ruta):
    with open(os.path.join(DIR, *ruta)) as f:
        return list(csv.DictReader(f))


def main():
    # Tamaño al que sale en la memoria (ancho del texto), para que la letra se lea
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(6.5, 5.1))

    # (a) vueltas que llegan a la meta
    sim = [r for r in leer('eval', 'c4_ruido', 'episodios.csv') if r['modelo'] == 'p3_sac_c4_ruido']
    vueltas = [r for r in leer('datos', 'vueltas_real.csv')
               if not (r['desenlace'] == 'completo' and int(r['pasos']) <= 100)]
    fines = [e[1] for e in ETAPAS[1:]] + ['9999']
    etapa = {}
    for (nombre, ini), fin in zip(ETAPAS, fines):
        etapa[nombre] = [r for r in vueltas if ini <= r['fecha_hora'] < fin]
        print('etapa', nombre, f"{sum(int(r['pasos']) >= PASOS_META for r in etapa[nombre])}/{len(etapa[nombre])}")
    grupos = [('simulación', sim, 'tab:blue'),
              ('real, antes\n(etapa A)', etapa['A'], 'tab:red'),
              ('real, después\n(etapas B y C)', etapa['B'] + etapa['C'], 'tab:green')]
    for i, (nombre, filas, color) in enumerate(grupos):
        k = sum(int(r['pasos']) >= PASOS_META for r in filas)
        a.bar(i, 100 * k / len(filas), color=color, alpha=0.85)
        a.text(i, 100 * k / len(filas) + 2, f'{k}/{len(filas)}', ha='center')
        print(nombre.replace('\n', ' '), f'{k}/{len(filas)}')
    a.set_xticks(range(len(grupos)))
    a.set_xticklabels([g[0] for g in grupos], fontsize=7.5)
    a.set_ylim(0, 112)
    a.set_ylabel('vueltas (%)')
    a.set_title(f'(a) Vueltas que llegan a {PASOS_META} pasos')

    # (b) distancia al guía percibida frente a la real
    ini = [(float(r['dist_m']), TAM_POR_DIST / float(r['tam_bruto']))
           for r in leer('datos', 'calibracion_real', 'guia.csv')
           if r['sello'] in ('131744', '131819', '131904')]
    fin = [(float(r['dist_m']), SUELO_A / (float(r['fila']) - SUELO_F0))
           for r in leer('datos', 'calibracion_real', 'guia_suelo_yolo.csv')
           if r['sello'] in ('132713', '132807', '132842')]
    b.plot([0.25, 0.7], [0.25, 0.7], 'k--', lw=1, label='ideal')
    b.plot(*zip(*ini), 'o-', color='tab:red', label='antes: ancho de la CNN (7/12)')
    b.plot(*zip(*fin), 's-', color='tab:green', label='después: base de YOLO (10/12)')
    for nombre, pts in (('antes', ini), ('después', fin)):
        print('distancia', nombre, [(x, round(y, 2)) for x, y in pts])
    b.set_xlabel('distancia real entre centros (m)')
    b.set_ylabel('distancia percibida (m)')
    b.set_title('(b) Distancia al guía')
    b.set_ylim(0.2, 0.72)
    b.legend(fontsize=7, loc='lower right')

    # (c) actuadores y (d) separación, misma sesión del 10/12
    med = {r['medida']: r for r in leer('datos', 'calibracion_real', 'medidas_10dic.csv')}
    for i, clave in enumerate(('giro', 'avance')):
        r = med[clave]
        uni = '°' if clave == 'giro' else ' cm'
        for dx, col, color in ((-0.2, 'antes', 'tab:red'), (0.2, 'despues', 'tab:green')):
            pct = 100 * float(r[col]) / float(r['objetivo'])
            c.bar(i + dx, pct, width=0.38, color=color, alpha=0.85,
                  label=('antes' if dx < 0 else 'después') if i == 0 else None)
            c.text(i + dx, max(pct, 100 if pct > 80 else 0) + 4, ('> ' if clave == 'giro' and dx > 0 else '') + r[col] + uni, ha='center')
    c.axhline(100, color='k', ls='--', lw=1, label='lo ordenado')
    c.set_xticks([0, 1])
    c.set_xticklabels(['giro\n(ordenado 34°)', 'avance\n(ordenado 30 cm)'])
    c.set_ylim(0, 215)
    c.set_ylabel('medido / ordenado (%)')
    c.set_title('(c) Respuesta de los motores (10/12)')
    c.legend(fontsize=7)

    antes = [float(med[k]['antes']) for k in ('separacion_1', 'separacion_2')]
    d.scatter([0, 0], antes, color='tab:red', s=35, zorder=3, label='antes (2 medidas)')
    d.scatter([1], [float(med['separacion_1']['despues'])], color='tab:green', marker='s', s=35,
              zorder=3, label='después (1 medida)')
    d.axhline(0.41, color='k', ls='--', lw=1, label='objetivo (0,41 m)')
    d.axhline(0.22, color='tab:red', ls=':', lw=1.5, label='contacto (0,22 m)')
    d.set_xlim(-0.6, 1.6)
    d.set_xticks([0, 1])
    d.set_xticklabels(['antes', 'después'])
    d.set_ylim(0.15, 0.55)
    d.set_ylabel('entre centros (m)')
    d.set_title('(d) Separación con el guía parado (10/12)')
    d.legend(fontsize=7, ncol=2, loc='upper center', columnspacing=0.8)

    for eje in (a, b, c, d):
        eje.grid(alpha=0.3, axis='both' if eje is b else 'y')
    fig.suptitle('Reality gap de la política c4_ruido (C4): antes y después de los ajustes', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR, 'figuras', 'reality_gap.png'), dpi=300)


if __name__ == '__main__':
    main()
