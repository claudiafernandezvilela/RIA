#!/usr/bin/env python3
"""
Práctica 3 — Entrenamiento (SAC) y evaluación del seguidor con percepción
del guía y del carril. Basado en p1/train.py.

El guía se configura a mano en RoboboSim (C4: Variable 10-40, Stop times
2-5 s, Stop chances 60, sin pelota verde); --config solo lo anota en los
registros. Puente con los módulos camera, object_recognition y sim.

Uso (desde p3/, dentro del contenedor):
    python3 train_p3.py --comprobar
    python3 train_p3.py --aleatorio --episodios 3 --config c4
    python3 train_p3.py --entrenar --pasos 30000 --semilla 1 --etiqueta c4_s1
    python3 train_p3.py --entrenar --continuar --pasos 10000 --etiqueta c4_s1
    python3 train_p3.py --entrenar --continuar --desde c4_cnn3 --etiqueta c4_ruido \
        --perfil perfiles/perfil_sim_ruido.json --pasos 15000
    python3 train_p3.py --entrenar --continuar --desde c4_ruido --sin-buffer --etiqueta c4_curva_a \
        --perfil perfiles/perfil_sim_curva_a.json --pasos 25000
    python3 train_p3.py --evaluar --etiqueta c4_cnn3 --perfil perfiles/perfil_eval_tam080.json \
        --sufijo tam080 --episodios 3
    python3 train_p3.py --evaluar --etiqueta c4_s1 --episodios 3 --config c4
    python3 train_p3.py --evaluar --etiqueta c4_s1 --paso 24000 --episodios 3
    python3 train_p3.py --evaluar --etiqueta c4_cnn3 --perfil perfiles/perfil_real.json
        (robot real: resultados en eval/<etiqueta>_real/, Intro antes de cada episodio)

Salidas:
    modelos/p3_sac_<etiqueta>.zip        modelo
    modelos/p3_sac_<etiqueta>.json       copia del perfil con el que se entrenó
    modelos/p3_sac_<etiqueta>_buffer.pkl replay buffer (para --continuar)
    modelos/chk_<etiqueta>/              puntos de control cada --cada pasos
    logs/monitor_<etiqueta>.monitor.csv  una fila por episodio de entrenamiento
    eval/<etiqueta>/<config>_ep<n>.csv   registro por paso de la evaluación
    eval/<etiqueta>/episodios.csv        una fila por episodio evaluado

Al evaluar se usa el perfil guardado con el modelo, salvo que se pase
--perfil (p. ej. el del robot real): el cambio de entorno es solo el perfil.
"""

import argparse
import csv
import json
import os
import time

import numpy as np

from env_p3 import RoboboSeguirP3Env
from percepcion_carril import cargar_perfil

DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELOS = os.path.join(DIR, 'modelos')
RUTA_LOGS = os.path.join(DIR, 'logs')
RUTA_EVAL = os.path.join(DIR, 'eval')

# Los de la P1 (justificados en su memoria)
HIPER_SAC = dict(
    learning_rate=3e-4,
    buffer_size=50_000,
    learning_starts=500,
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
)


def ruta_modelo(etiqueta):
    return os.path.join(RUTA_MODELOS, 'p3_sac_' + etiqueta)


# ====================================================================== modos
def modo_comprobar(args):
    from stable_baselines3.common.env_checker import check_env
    env = RoboboSeguirP3Env(cargar_perfil(args.perfil), pasos_max=args.pasos_max)
    try:
        check_env(env, warn=True)
        print('El entorno cumple la interfaz de Gymnasium.')
    finally:
        env.close()


def modo_entrenar(args):
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.monitor import Monitor

    # Se lee una vez: la copia guardada es el perfil con el que se entrena
    # de verdad, aunque el JSON se edite mientras tanto
    perfil = cargar_perfil(args.perfil)
    os.makedirs(RUTA_LOGS, exist_ok=True)
    os.makedirs(RUTA_MODELOS, exist_ok=True)
    ruta = ruta_modelo(args.etiqueta)

    env = RoboboSeguirP3Env(perfil, pasos_max=args.pasos_max)
    env = Monitor(env, filename=os.path.join(RUTA_LOGS, 'monitor_' + args.etiqueta),
                  info_keywords=('choque', 'perdido', 'fuera_max', 'atascado',
                                 'parada_operativa'),
                  override_existing=not args.continuar or bool(args.desde))
    try:
        if args.continuar:
            # --desde: se parte de otro modelo y se guarda con la etiqueta nueva
            origen = ruta_modelo(args.desde) if args.desde else ruta
            modelo = SAC.load(origen, env=env)
            if os.path.exists(origen + '_buffer.pkl') and not args.sin_buffer:
                modelo.load_replay_buffer(origen + '_buffer.pkl')
            else:
                # Sin buffer (p. ej. al afinar con otra recompensa): se recogen
                # learning_starts pasos nuevos antes de volver a actualizar la red,
                # para no entrenar con un buffer casi vacío
                modelo.learning_starts = modelo.num_timesteps + HIPER_SAC['learning_starts']
                print('Sin buffer: se recogen {} pasos antes de entrenar'.format(
                    HIPER_SAC['learning_starts']))
            print('Continuando {} desde {} pasos -> {}'.format(origen, modelo.num_timesteps, ruta))
        else:
            modelo = SAC('MlpPolicy', env, verbose=1, seed=args.semilla, **HIPER_SAC)
        chk = CheckpointCallback(save_freq=args.cada,
                                 save_path=os.path.join(RUTA_MODELOS, 'chk_' + args.etiqueta),
                                 name_prefix='p3_sac')
        print('\nEntrenando SAC {} pasos (Ctrl-C para parar: el modelo se guarda).\n'
              .format(args.pasos))
        t0 = time.time()
        try:
            modelo.learn(total_timesteps=args.pasos, callback=chk,
                         reset_num_timesteps=not args.continuar, progress_bar=False)
        except KeyboardInterrupt:
            print('\nInterrumpido por el usuario.')
        modelo.save(ruta)
        modelo.save_replay_buffer(ruta + '_buffer.pkl')
        with open(ruta + '.json', 'w') as f:
            json.dump(perfil, f, indent=2, ensure_ascii=False)
        dt = time.time() - t0
        print('Modelo en {}.zip  ({:.1f} min, {} pasos en total)'.format(
            ruta, dt / 60.0, modelo.num_timesteps))
    finally:
        env.close()


# ================================================================ evaluación
CAMPOS_PASO = ['t_s', 'paso', 'config', 'v_ms', 'w_rads', 'accion_v', 'accion_w',
               'obs_guia_visible', 'obs_guia_x', 'obs_guia_tamano', 'obs_guia_dtamano',
               'obs_carril_validez', 'obs_carril_desplazamiento', 'obs_carril_angulo',
               'obs_carril_curvatura', 'obs_v_ant', 'obs_w_ant',
               'carril_valido', 'guia_confianza', 'parada_operativa', 'recompensa',
               'separacion_m', 'dist_carril_m', 'fuera_de_carril',
               'seguidor_x_mm', 'seguidor_z_mm', 'seguidor_rot_grados',
               'guia_x_mm', 'guia_z_mm']


def _f(v, fmt='{:.4f}'):
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return fmt.format(v)


def paradas_del_guia(t, gx, gz, t_fin, fin_malo, quieto_mm=5.0, min_s=1.0, margen_s=3.0):
    """(paradas, superadas) a partir de la pose del guía (solo simulación).
    Parada: tramo de al menos min_s s en el que el guía avanza menos de
    quieto_mm por paso. Superada (detención segura y reanudación sin
    intervención): el episodio sigue al menos margen_s s después de que el
    guía reanude la marcha. Si el episodio termina mal (contacto, pérdida...)
    durante la parada o antes de margen_s, la parada cuenta como no superada;
    si termina bien (tiempo agotado) sin margen, no se cuenta. La espera
    inicial del guía (hasta que el seguidor se le acerca) no cuenta."""
    t, gx, gz = map(np.asarray, (t, gx, gz))
    if t.size < 3:
        return 0, 0
    quieto = np.r_[False, np.hypot(np.diff(gx), np.diff(gz)) < quieto_mm]
    paradas = superadas = 0
    i = 0
    while i < quieto.size:
        if not quieto[i]:
            i += 1
            continue
        j = i
        while j < quieto.size and quieto[j]:
            j += 1
        # El tramo quieto del principio no es una parada: el guía espera a
        # que el seguidor se le acerque para arrancar
        if i <= 1:
            i = j
            continue
        if t[j - 1] - t[i] >= min_s:
            reanuda = t[j] if j < quieto.size else None
            if reanuda is not None and t_fin - reanuda >= margen_s:
                paradas += 1
                superadas += 1
            elif fin_malo:
                paradas += 1
        i = j
    return paradas, superadas


SELLO = time.strftime('%H%M%S')


def guardar_imagen_paso(env, carpeta, ep, accion, obs, carril):
    """Robot real: imagen anotada de un paso (lo que percibe la política)."""
    import cv2
    from percepcion_carril import dibujar
    img = getattr(env, 'ultima_img', None)
    if img is None:
        return
    out = dibujar(img, carril, env.pk)
    h, w = out.shape[:2]
    g = env.guia
    if obs[0] > 0.5:
        cx = int((obs[1] + 1) / 2 * w)
        cv2.line(out, (cx, 0), (cx, h), (0, 0, 255), 2)
    if g.ultima_fila is not None:
        cv2.line(out, (0, g.ultima_fila), (w, g.ultima_fila), (255, 0, 255), 2)
    lineas = ['paso {} v={:+.2f} w={:+.2f}'.format(env.pasos, accion[0], accion[1]),
              'guia vis={:.0f} x={:+.2f} tam={:.2f} conf={:.2f} d={}'.format(
                  obs[0], obs[1], obs[2], g.confianza,
                  '{:.2f}'.format(g.ultima_dist) if g.ultima_dist else '-'),
              'carril val={:.2f} desp={:+.2f} ang={:+.2f}'.format(obs[4], obs[5], obs[6])]
    for i, t in enumerate(lineas):
        y = h - 60 + 20 * i
        cv2.putText(out, t, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, t, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    env.publicar_anotada(out)
    d = os.path.join(carpeta, 'img_{}_ep{}'.format(SELLO, ep))
    os.makedirs(os.path.join(d, 'crudas'), exist_ok=True)
    # sin anotar (480x640 ya preparada): para etiquetar y reentrenar las CNN
    cv2.imwrite(os.path.join(d, 'crudas', 'paso_{:03d}.jpg'.format(env.pasos)), img,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(d, 'paso_{:03d}.jpg'.format(env.pasos)), out,
                [cv2.IMWRITE_JPEG_QUALITY, 70])


def evaluar(env, politica, episodios, config, carpeta, prefijo, esperar=False):
    """esperar: robot real (sin reinicio del simulador): antes de cada
    episodio se espera a que se coloquen los robots y se pulse Intro."""
    os.makedirs(carpeta, exist_ok=True)
    ruta_ep = os.path.join(carpeta, 'episodios.csv')
    nuevo = not os.path.exists(ruta_ep)
    fep = open(ruta_ep, 'a', newline='')
    wep = csv.writer(fep)
    if nuevo:
        wep.writerow(['modelo', 'config', 'episodio', 'pasos', 'duracion_s', 'desenlace',
                      'sin_intervencion', 'recompensa', 'pasos_fuera_carril_pct',
                      'salidas_carril', 'contactos', 'paradas_guia', 'paradas_superadas',
                      'carril_valido_pct', 'guia_visible_pct', 'sep_media_m'])
    for ep in range(1, episodios + 1):
        if esperar:
            env._detener()
            input('\nEpisodio {}/{}: coloca el seguidor detrás del guía (~0,45 m entre '
                  'centros, centrado en el carril) y pulsa Intro (Ctrl+C para parar)... '
                  .format(ep, episodios))
        obs, _ = env.reset()
        ruta = os.path.join(carpeta, '{}_{}_ep{}.csv'.format(prefijo, config, ep))
        t0 = time.time()
        filas, R, fuera_prev, salidas = [], 0.0, False, 0
        with open(ruta, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(CAMPOS_PASO)
            interrumpido = False
            while True:
                try:
                    accion = politica(obs)
                    obs_ant = obs
                    obs, r, term, trunc, info = env.step(accion)
                    R += r
                    fuera = bool(info['fuera_de_carril'])
                    salidas += int(fuera and not fuera_prev)
                    fuera_prev = fuera
                    pose = info['pose_sim'] or (None, None, None)
                    gpos = info['guia_sim'] or (None, None)
                    fila = [_f(info['t'] - t0, '{:.3f}'), env.pasos, config,
                            _f(info['v']), _f(info['w']), _f(float(accion[0])),
                            _f(float(accion[1]))] + [_f(float(o)) for o in obs] + [
                            int(info['carril_valido']), _f(info['guia_confianza'], '{:.3f}'),
                            int(info['parada_operativa']), _f(r), _f(info['separacion_m']),
                            _f(info['dist_carril_m']), _f(info['fuera_de_carril']),
                            _f(pose[0], '{:.1f}'), _f(pose[1], '{:.1f}'), _f(pose[2], '{:.1f}'),
                            _f(gpos[0], '{:.1f}'), _f(gpos[1], '{:.1f}')]
                    w.writerow(fila)
                    filas.append((info['t'] - t0, info, gpos))
                    if esperar:
                        guardar_imagen_paso(env, carpeta, ep, accion, obs,
                                            env.ultimo_carril)
                    if term or trunc:
                        break
                except KeyboardInterrupt:
                    # Robot real: Ctrl+C = intervención humana (se para el robot y
                    # el episodio se guarda como 'intervencion')
                    env._detener()
                    if not esperar or not filas:
                        raise
                    interrumpido = True
                    break
        n = len(filas)
        infos = [q[1] for q in filas]
        if interrumpido:
            desenlace = 'intervencion'
        elif infos[-1]['choque']:
            desenlace = 'contacto'
        elif infos[-1]['perdido']:
            desenlace = 'guia_perdido'
        elif infos[-1]['fuera_max']:
            desenlace = 'fuera_de_carril'
        elif infos[-1]['atascado']:
            desenlace = 'atasco'
        elif infos[-1]['parada_operativa']:
            desenlace = 'parada_operativa'
        else:
            desenlace = 'completo'
        con_g = [q for q in filas if q[2][0] is not None]
        par, sup = paradas_del_guia([q[0] for q in con_g], [q[2][0] for q in con_g],
                                    [q[2][1] for q in con_g], filas[-1][0],
                                    fin_malo=desenlace != 'completo')
        seps = [i['separacion_m'] for i in infos if i['separacion_m'] is not None]
        fuera_pct = 100.0 * np.mean([bool(i['fuera_de_carril']) for i in infos])
        wep.writerow([prefijo, config, ep, n, '%.1f' % filas[-1][0], desenlace,
                      int(desenlace == 'completo'), '%.2f' % R, '%.1f' % fuera_pct, salidas,
                      int(infos[-1]['choque']), par, sup,
                      '%.1f' % (100.0 * np.mean([i['carril_valido'] for i in infos])),
                      '%.1f' % (100.0 * np.mean([i['guia_visible'] for i in infos])),
                      '%.3f' % np.mean(seps) if seps else ''])
        fep.flush()
        print('Episodio {}: {} pasos, {:.0f} s, {}, R={:.1f}, fuera de carril {:.0f} % '
              '({} salidas), paradas superadas {}/{}'.format(
                  ep, n, filas[-1][0], desenlace, R, fuera_pct, salidas, sup, par))
    fep.close()


def modo_evaluar(args):
    from stable_baselines3 import SAC
    ruta = ruta_modelo(args.etiqueta)
    # Perfil: el pasado con --perfil (p. ej. el real) o el guardado con el modelo
    ruta_perfil = args.perfil if args.perfil_explicito else ruta + '.json'
    prefijo = 'p3_sac_' + args.etiqueta
    if args.paso is not None:
        # Punto de control del mismo entrenamiento (mismo perfil)
        ruta = os.path.join(RUTA_MODELOS, 'chk_' + args.etiqueta,
                            'p3_sac_{}_steps'.format(args.paso))
        prefijo += '_{}'.format(args.paso)
    if not os.path.exists(ruta + '.zip'):
        raise SystemExit('No existe {}.zip'.format(ruta))
    print('Modelo: {}.zip'.format(ruta))
    perfil = cargar_perfil(ruta_perfil)
    print('Perfil: {}'.format(ruta_perfil))
    real = 'entrenamiento' not in perfil         # robot real: sin información privilegiada
    nombre = args.etiqueta + ('_real' if real else '') + ('_' + args.sufijo if args.sufijo else '')
    carpeta = os.path.join(RUTA_EVAL, nombre)
    print('Resultados en {}'.format(carpeta))
    if real:
        print('Robot real: resultados en {} (sin reinicio: se espera Intro antes de '
              'cada episodio)'.format(carpeta))
    env = RoboboSeguirP3Env(perfil, pasos_max=args.pasos_max)
    try:
        modelo = SAC.load(ruta)
        evaluar(env, lambda o: modelo.predict(o, deterministic=True)[0], args.episodios,
                args.config, carpeta, prefijo, esperar=real)
    finally:
        env.close()


def modo_aleatorio(args):
    env = RoboboSeguirP3Env(cargar_perfil(args.perfil), pasos_max=args.pasos_max)
    try:
        evaluar(env, lambda o: env.action_space.sample(), args.episodios, args.config,
                os.path.join(RUTA_EVAL, 'aleatoria'), 'aleatoria')
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = ap.add_mutually_exclusive_group(required=True)
    modo.add_argument('--comprobar', action='store_true')
    modo.add_argument('--aleatorio', action='store_true')
    modo.add_argument('--entrenar', action='store_true')
    modo.add_argument('--evaluar', action='store_true')
    ap.add_argument('--perfil', default=None,
                    help='perfil JSON (por defecto perfiles/perfil_sim.json; al evaluar, '
                         'el guardado con el modelo)')
    ap.add_argument('--etiqueta', default='c4_s1')
    ap.add_argument('--config', default='c4', choices=['c1', 'c2', 'c3', 'c4'],
                    help='configuración del guía puesta en el simulador (solo se anota)')
    ap.add_argument('--pasos', type=int, default=30_000)
    ap.add_argument('--pasos-max', type=int, default=500,
                    help='pasos por episodio (500 x 0,24 s ≈ 2 min)')
    ap.add_argument('--semilla', type=int, default=1)
    ap.add_argument('--continuar', action='store_true')
    ap.add_argument('--desde', default=None,
                    help='con --continuar: etiqueta del modelo de partida (se guarda con --etiqueta)')
    ap.add_argument('--sin-buffer', action='store_true',
                    help='con --continuar: no cargar el replay buffer del origen (al cambiar la '
                         'recompensa, sus recompensas guardadas ya no valen)')
    ap.add_argument('--sufijo', default=None,
                    help='al evaluar: resultados en eval/<etiqueta>_<sufijo>/ (otro perfil, '
                         'p. ej. con ruido, sin mezclar con la evaluación normal)')
    ap.add_argument('--cada', type=int, default=2000, help='pasos entre puntos de control')
    ap.add_argument('--episodios', type=int, default=3)
    ap.add_argument('--paso', type=int, default=None,
                    help='al evaluar: punto de control de modelos/chk_<etiqueta>/ (p. ej. 24000)')
    args = ap.parse_args()
    args.perfil_explicito = args.perfil is not None
    if args.perfil is None:
        args.perfil = os.path.join(DIR, 'perfiles', 'perfil_sim.json')

    if args.comprobar:
        modo_comprobar(args)
    elif args.aleatorio:
        modo_aleatorio(args)
    elif args.entrenar:
        modo_entrenar(args)
    else:
        modo_evaluar(args)


if __name__ == '__main__':
    main()
