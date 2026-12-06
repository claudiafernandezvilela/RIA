#!/usr/bin/env python3
"""
Práctica 3 — Tablas de las evaluaciones en simulación (C4) para la memoria.
Lee eval/<carpeta>/episodios.csv (resumen por episodio) y los CSV por paso
(separación al guía) y escribe:
  evaluacion/tabla_sim.md / .csv        evolución de los modelos
  evaluacion/tabla_robustez.md / .csv   c4_cnn3 y c4_ruido evaluados sin
                                        ruido y con cada perfil perfil_eval_*
                                        (eval/<etiqueta>_<sufijo>/); solo las
                                        evaluaciones que existan

    python3 analisis/tabla_resultados.py
"""

import csv
import glob
import os

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # p3/

# (nombre en la tabla, carpeta, modelo en episodios.csv, prefijo de los CSV por paso)
FILAS = [
    ('c4_s1 (carril clásico, guía detected_object)', 'c4_s1', 'p3_sac_c4_s1', 'p3_sac_c4_s1_c4'),
    ('c4_cnn (CNN carril, guía detected_object)', 'c4_cnn', 'p3_sac_c4_cnn', 'p3_sac_c4_cnn_c4'),
    ('c4_cnn + CNN guía v1 (sin reentrenar)', 'c4_cnn_guia', 'p3_sac_c4_cnn', 'p3_sac_c4_cnn_c4'),
    ('c4_cnn2_cero (CNN guía v1, k_buscar)', 'c4_cnn2_cero', 'p3_sac_c4_cnn2_cero', 'p3_sac_c4_cnn2_cero_c4'),
    ('c4_cnn3 (CNN guía v2, k_buscar)', 'c4_cnn3', 'p3_sac_c4_cnn3', 'p3_sac_c4_cnn3_c4'),
]
N_EP = 5   # últimos N episodios de cada modelo


def cuantil(s, p):
    return s[int(round(p * (len(s) - 1)))]


# Tabla de robustez: modelos (filas) y condiciones de evaluación (columnas)
MODELOS_ROBUSTEZ = ['c4_cnn3', 'c4_ruido']
CONDICIONES = [('sin ruido', ''), ('tamaño ×0,8', 'tam080'), ('tamaño ×1,25', 'tam125'),
               ('motores 80 % + retraso', 'actuadores'), ('ruido por paso', 'ruido')]


def resumen(carpeta, modelo, prefijo):
    ruta = os.path.join(DIR, 'eval', carpeta, 'episodios.csv')
    if not os.path.exists(ruta):
        return None
    with open(ruta) as f:
        eps = [r for r in csv.DictReader(f) if r['modelo'] == modelo][-N_EP:]
    n = len(eps)
    if n == 0:
        return None
    suma = lambda k: sum(int(float(r[k])) for r in eps)
    media = lambda k: sum(float(r[k]) for r in eps) / n
    desenlaces = [r['desenlace'] for r in eps]
    sep = []
    pasos = sorted(glob.glob(os.path.join(DIR, 'eval', carpeta, prefijo + '_ep*.csv')))
    for ruta in pasos:
        with open(ruta) as f:
            sep += [float(r['separacion_m']) for r in csv.DictReader(f)
                    if r['separacion_m'].strip() not in ('', 'nan')]
    sep.sort()
    if not sep:
        sep = [float('nan')]
    return {
        'episodios': n,
        'completos': desenlaces.count('completo'),
        'contacto': desenlaces.count('contacto'),
        'guia_perdido': desenlaces.count('guia_perdido'),
        'fuera_de_carril': desenlaces.count('fuera_de_carril'),
        'atasco': desenlaces.count('atasco'),
        'fuera_carril_pct': media('pasos_fuera_carril_pct'),
        'salidas_carril': suma('salidas_carril'),
        'paradas': '{}/{}'.format(suma('paradas_superadas'), suma('paradas_guia')),
        'guia_visible_pct': media('guia_visible_pct'),
        'sep_mediana_m': cuantil(sep, 0.5),
        'sep_p10_m': cuantil(sep, 0.1),
        'sep_p90_m': cuantil(sep, 0.9),
        'sep_min_m': sep[0],
        'sep_menor_035_pct': 100.0 * sum(x < 0.35 for x in sep) / len(sep),
        'sep_mayor_065_pct': 100.0 * sum(x > 0.65 for x in sep) / len(sep),
        'episodios_por_paso': len(pasos),
    }


def main():
    res = [(nombre, resumen(c, m, p)) for nombre, c, m, p in FILAS]
    os.makedirs(os.path.join(DIR, 'evaluacion'), exist_ok=True)
    with open(os.path.join(DIR, 'evaluacion', 'tabla_sim.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        claves = list(res[0][1])
        w.writerow(['modelo'] + claves)
        for nombre, r in res:
            w.writerow([nombre] + [('%.3f' % v if isinstance(v, float) else v) for v in (r[k] for k in claves)])

    lineas = [
        '| Modelo | Completos | Contacto | Guía perdido | Fuera carril (desenlace) | % pasos fuera carril | Salidas carril | Paradas superadas | Guía visible | Separación mediana [p10–p90] | Sep. < 0,35 m | Sep. > 0,65 m |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for nombre, r in res:
        lineas.append('| {} | {}/{} | {} | {} | {} | {:.1f} % | {} | {} | {:.1f} % | {:.2f} m [{:.2f}–{:.2f}] | {:.1f} % | {:.1f} % |'.format(
            nombre, r['completos'], r['episodios'], r['contacto'], r['guia_perdido'],
            r['fuera_de_carril'], r['fuera_carril_pct'], r['salidas_carril'], r['paradas'],
            r['guia_visible_pct'], r['sep_mediana_m'], r['sep_p10_m'], r['sep_p90_m'],
            r['sep_menor_035_pct'], r['sep_mayor_065_pct']))
    nota = ('\nEpisodios de 500 pasos (≈ 115 s, una vuelta al circuito), configuración C4. '
            'Separación calculada con los CSV por paso ({}).\n'.format(
                ', '.join('{}: {} ep.'.format(c, r['episodios_por_paso'])
                          for (_, c, _, _), (_, r) in zip(FILAS, res))))
    texto = '\n'.join(lineas) + '\n' + nota
    with open(os.path.join(DIR, 'evaluacion', 'tabla_sim.md'), 'w') as f:
        f.write(texto)
    print(texto)
    robustez()


def robustez():
    filas, celdas = [], {}
    for et in MODELOS_ROBUSTEZ:
        for nombre, suf in CONDICIONES:
            carpeta = et + ('_' + suf if suf else '')
            r = resumen(carpeta, 'p3_sac_' + et, 'p3_sac_{}_c4'.format(et))
            if r is not None:
                celdas[et, suf] = r
                filas.append([et, nombre] + ['%.3f' % v if isinstance(v, float) else v
                                             for v in r.values()])
    if not celdas:
        print('(tabla de robustez: aún no hay evaluaciones)')
        return
    with open(os.path.join(DIR, 'evaluacion', 'tabla_robustez.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['modelo', 'condicion'] + list(next(iter(celdas.values()))))
        w.writerows(filas)
    cab = '| Modelo | ' + ' | '.join(n for n, _ in CONDICIONES) + ' |'
    lineas = [cab, '|---' * (len(CONDICIONES) + 1) + '|']
    for et in MODELOS_ROBUSTEZ:
        c = []
        for _, suf in CONDICIONES:
            r = celdas.get((et, suf))
            if r is None:
                c.append('—')
                continue
            fallos = ', '.join('{} {}'.format(r[k], k.replace('_', ' ')) for k in
                               ('contacto', 'guia_perdido', 'fuera_de_carril', 'atasco') if r[k])
            c.append('{}/{} completos{}; sep {:.2f} m [{:.2f}–{:.2f}], < 0,35 m {:.0f} %'.format(
                r['completos'], r['episodios'], ' (' + fallos + ')' if fallos else '',
                r['sep_mediana_m'], r['sep_p10_m'], r['sep_p90_m'], r['sep_menor_035_pct']))
        lineas.append('| {} | {} |'.format(et, ' | '.join(c)))
    texto = '\n'.join(lineas) + ('\n\nCada condición es un perfil perfiles/perfil_eval_*.json con '
                                 'valores fijos (ruido.py); sep = separación mediana [p10–p90].\n')
    with open(os.path.join(DIR, 'evaluacion', 'tabla_robustez.md'), 'w') as f:
        f.write(texto)
    print(texto)


if __name__ == '__main__':
    main()
