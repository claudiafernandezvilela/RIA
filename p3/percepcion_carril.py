#!/usr/bin/env python3
"""
Práctica 3 — Detección del carril con OpenCV (visión clásica).

Entrada: una imagen BGR de camera/image_raw, ya pasada por preparar_imagen()
(el simulador la entrega volteada en horizontal; el perfil dice si hay que
voltearla), y el bloque "carril" del perfil.
Salida (diccionario):
    valido          1.0 / 0.0 según validez >= validez_min
    validez         en [0, 1]: fracción ponderada de filas en las que se
                    encuentran las líneas (1 por fila con las dos,
                    peso_una_linea con una)
    desplazamiento  posición del robot respecto al centro del carril, en
                    semianchos de carril, dividida por desplazamiento_max y
                    recortada a [-1, 1]. 0 = centrado; > 0 = el robot está a
                    la derecha del centro (el centro se ve a la izquierda).
    angulo          ángulo hacia el punto adelantado del centro del carril
                    (fila y_adelantado), dividido por angulo_max y recortado
                    a [-1, 1]. > 0 = el carril gira a la derecha.
    curvatura       d²x/dy² del centro del carril, dividida por curvatura_max
                    y recortada a [-1, 1] (> 0 = curva a la derecha); 0 si
                    hay pocas filas y se ajusta una recta.
    puntos          [(x, y, n_lineas, x_izq, x_der)] por fila (depuración)

Método
    1. Máscara de blanco en HSV (saturación baja y brillo alto): líneas del
       carril. El cielo (azul) y la tierra (marrón) quedan fuera.
    2. Se recorren n_filas filas, de abajo arriba, entre roi_y_max y
       roi_y_min. En cada fila se buscan tramos blancos de grosor
       compatible con una línea (k_ancho_linea) que tengan asfalto al lado
       (descarta los postes blancos de las señales, rodeados de tierra o
       cielo).
    3. Con la perspectiva de un suelo plano, el ancho del carril en píxeles
       crece linealmente con la distancia al horizonte:
       ancho(y) = k_ancho_carril * (y - y_horizonte). En cada fila se busca
       el par de líneas separado ese ancho cuyo centro quede más cerca del
       centro de la fila anterior (ref). Con una sola línea, el centro está
       medio ancho a su derecha o a su izquierda; el lado se decide por
       dónde tiene asfalto (la línea exterior solo lo tiene hacia dentro) y
       por la cercanía a ref (ver _centro_de_fila). El centro no puede
       saltar más de salto_max anchos entre filas consecutivas, de modo que
       el cuerpo blanco del guía no arrastra la detección.
    4. Cada fila aporta su centro, con peso 2 si se ven las dos líneas y 1
       si solo una.
    5. Se ajusta a los centros (ponderados por el número de líneas
       encontradas) una recta o, con filas_parabola filas o más, una
       parábola x = a·y² + b·y + c. De ella salen el desplazamiento (en la
       fila de abajo), el ángulo (hacia la fila y_adelantado) y la
       curvatura (2a).

Uso para depurar sobre imágenes guardadas (genera una figura por imagen):
    python3 percepcion_carril.py --perfil perfiles/perfil_sim.json \
        capturas/tilts/tilt_105.png --salida capturas/carril
"""

import argparse
import json
import math
import os

import cv2
import numpy as np


def cargar_perfil(ruta):
    """Lee un perfil JSON quitando las claves que empiezan por '_'
    (comentarios y unidades), también dentro de cada bloque."""
    with open(ruta) as f:
        datos = json.load(f)

    def limpiar(d):
        if isinstance(d, dict):
            return {k: limpiar(v) for k, v in d.items() if not k.startswith('_')}
        return d
    return limpiar(datos)


def preparar_imagen(img_bgr, camara):
    """Deja la imagen como la vería una persona detrás del robot: el
    simulador la entrega volteada en horizontal (FlipPhoneCamera), y se
    vuelve a voltear si el perfil lo indica."""
    if camara.get('espejo_horizontal', False):
        return cv2.flip(img_bgr, 1)
    return img_bgr


def mascaras(img_bgr, p):
    """(blanco, asfalto) como matrices 0/1.
    Blanco: líneas (saturación baja, brillo alto).
    Asfalto: gris oscuro (saturación baja, brillo bajo)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    blanco = ((s <= p['blanco_s_max']) & (v >= p['blanco_v_min'])).astype(np.uint8)
    asfalto = ((s <= p['asfalto_s_max']) & (v <= p['asfalto_v_max'])).astype(np.uint8)
    return blanco, asfalto


def mascara_blanco(img_bgr, p):
    return mascaras(img_bgr, p)[0]


def _tramos(fila):
    """Tramos consecutivos de 1 en una fila de la máscara: [(x0, x1)]."""
    xs = np.flatnonzero(fila)
    if xs.size == 0:
        return []
    cortes = np.flatnonzero(np.diff(xs) > 1) + 1
    return [(int(t[0]), int(t[-1])) for t in np.split(xs, cortes)]


def _asfalto_a_los_lados(asfalto_fila, x0, x1, margen):
    """(hay asfalto a la izquierda, hay asfalto a la derecha) del tramo.
    Las líneas del carril están pintadas sobre el asfalto: la discontinua
    central lo tiene a los dos lados y la continua exterior solo a un lado.
    Los postes blancos de las señales no lo tienen a ninguno."""
    n = asfalto_fila.size
    izq = asfalto_fila[max(0, x0 - margen):x0]
    der = asfalto_fila[x1 + 1:min(n, x1 + 1 + margen)]
    return (izq.size > 0 and izq.mean() > 0.5), (der.size > 0 and der.mean() > 0.5)


def _centro_de_fila(lineas, ancho_carril, ref, tol, salto_max):
    """Centro del carril en una fila a partir de sus líneas candidatas
    [(x, asfalto_izq, asfalto_der)]. Devuelve (centro, n_lineas, x_izq,
    x_der) o None.

    1. Pares de líneas separados el ancho esperado (± tol): se elige el de
       centro más próximo a ref (centro de la fila anterior).
    2. Si no hay par, hipótesis con una sola línea: puede ser el borde
       izquierdo (centro = x + ancho/2) o el derecho (centro = x - ancho/2).
       Una línea con asfalto solo a su izquierda es un borde derecho (la
       exterior, con tierra a la derecha) y una con asfalto solo a su
       derecha, un borde izquierdo. Con asfalto a los dos lados valen las
       dos hipótesis. Se elige la de centro más próximo a ref.
    Se descarta lo que se aleje de ref más de salto_max."""
    mejor = None
    for i, (xi, _, _) in enumerate(lineas):
        for xd, _, _ in lineas[i + 1:]:
            if abs((xd - xi) - ancho_carril) <= tol:
                c = (xi + xd) / 2.0
                if mejor is None or abs(c - ref) < abs(mejor[0] - ref):
                    mejor = (c, 2, xi, xd)
    if mejor is None:
        for x, a_izq, a_der in lineas:
            hipotesis = []
            if a_der:                     # puede ser el borde izquierdo
                hipotesis.append((x + ancho_carril / 2.0, 1, x, None))
            if a_izq:                     # puede ser el borde derecho
                hipotesis.append((x - ancho_carril / 2.0, 1, None, x))
            for h in hipotesis:
                if mejor is None or abs(h[0] - ref) < abs(mejor[0] - ref):
                    mejor = h
    if mejor is None or abs(mejor[0] - ref) > salto_max:
        return None
    return mejor


def detectar_carril(img_bgr, p):
    alto, ancho = img_bgr.shape[:2]
    mascara, asfalto = mascaras(img_bgr, p)
    yh = p['y_horizonte']
    filas = np.linspace(p['roi_y_max'], p['roi_y_min'], p['n_filas']).astype(int)

    ref = ancho / 2.0
    primera = True
    puntos = []          # (x_centro, y, n_lineas, x_izq, x_der)
    peso_total = 0.0
    for y in filas:
        ancho_carril = p['k_ancho_carril'] * (y - yh)
        grosor = p['k_ancho_linea'] * (y - yh)
        if ancho_carril <= 0:
            continue
        # Tramos con grosor de línea (entre la mitad y grosor_max veces el
        # esperado: en diagonal la línea corta la fila en un tramo más ancho)
        # y con asfalto al menos a un lado
        lineas = []
        for x0, x1 in _tramos(mascara[y]):
            if not 0.5 * grosor <= (x1 - x0 + 1) <= p['grosor_max'] * grosor:
                continue
            a_izq, a_der = _asfalto_a_los_lados(asfalto[y], x0, x1, p['asfalto_margen'])
            if a_izq or a_der:
                lineas.append(((x0 + x1) / 2.0, a_izq, a_der))
        # En la primera fila con líneas el centro puede estar en cualquier
        # sitio (robot girado o desplazado); después, cerca del anterior
        salto = ancho if primera else p['salto_max'] * ancho_carril
        r = _centro_de_fila(lineas, ancho_carril, ref,
                            p['tolerancia_linea'] * ancho_carril, salto)
        if r is None:
            continue
        xc, n, izq, der = r
        puntos.append((xc, int(y), n, izq, der))
        peso_total += 1.0 if n == 2 else p['peso_una_linea']
        ref = xc
        primera = False

    validez = peso_total / len(filas)
    res = {'valido': 0.0, 'validez': float(validez), 'desplazamiento': 0.0,
           'angulo': 0.0, 'curvatura': 0.0, 'puntos': puntos, 'ajuste': None}
    if len(puntos) < p['filas_min']:
        res['validez'] = 0.0
        return res

    xs = np.array([q[0] for q in puntos])
    ys = np.array([q[1] for q in puntos])
    w = np.array([q[2] for q in puntos], dtype=float)
    # Recta con pocas filas; parábola con suficientes (curvas)
    grado = 2 if len(puntos) >= p['filas_parabola'] else 1
    coef = np.polyfit(ys, xs, grado, w=w)
    res['ajuste'] = [float(c) for c in coef]
    centro = np.poly1d(coef)

    # Desplazamiento en la fila de abajo, en semianchos de carril.
    # > 0: el robot está a la derecha del centro del carril.
    y0 = p['roi_y_max']
    semiancho = p['k_ancho_carril'] * (y0 - yh) / 2.0
    d = (ancho / 2.0 - centro(y0)) / semiancho
    res['desplazamiento'] = float(np.clip(d / p['desplazamiento_max'], -1, 1))

    # Ángulo hacia el punto adelantado del centro del carril (> 0: derecha)
    ya = p['y_adelantado']
    a = math.degrees(math.atan2(centro(ya) - ancho / 2.0, y0 - ya))
    res['angulo'] = float(np.clip(a / p['angulo_max'], -1, 1))

    # Curvatura: d²x/dy² del ajuste (> 0: el carril se curva a la derecha)
    if grado == 2:
        res['curvatura'] = float(np.clip(2.0 * coef[0] / p['curvatura_max'], -1, 1))

    res['valido'] = 1.0 if validez >= p['validez_min'] else 0.0
    return res


def dibujar(img_bgr, res, p):
    """Imagen de depuración: máscara en verde, filas, líneas encontradas,
    centro del carril, recta ajustada y valores de salida."""
    out = img_bgr.copy()
    alto, ancho = out.shape[:2]
    out[mascara_blanco(img_bgr, p) > 0] = (0, 200, 0)
    cv2.line(out, (0, p['y_horizonte']), (ancho, p['y_horizonte']), (255, 0, 255), 1)
    cv2.rectangle(out, (0, p['roi_y_min']), (ancho - 1, p['roi_y_max']), (255, 255, 0), 1)
    for xc, y, n, izq, der in res['puntos']:
        cv2.line(out, (0, y), (ancho, y), (120, 120, 120), 1)
        for x in (izq, der):
            if x is not None:
                cv2.circle(out, (int(x), y), 6, (0, 0, 255), 2)
        cv2.circle(out, (int(xc), y), 5, (0, 255, 255) if n == 2 else (0, 140, 255), -1)
    if res['ajuste'] is not None:
        centro = np.poly1d(res['ajuste'])
        y0, ya = p['roi_y_max'], p['y_adelantado']
        ys = np.arange(p['roi_y_min'], y0 + 1, 5)
        pts = np.stack([centro(ys), ys], axis=1).astype(np.int32)
        cv2.polylines(out, [pts], False, (255, 0, 0), 2)
        cv2.arrowedLine(out, (ancho // 2, y0), (int(centro(ya)), ya), (0, 0, 255), 3)
    txt = ['valido %.0f  validez %.2f' % (res['valido'], res['validez']),
           'desplazamiento %+.2f' % res['desplazamiento'],
           'angulo %+.2f  curv %+.2f' % (res['angulo'], res['curvatura'])]
    for i, t in enumerate(txt):
        cv2.putText(out, t, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 4)
        cv2.putText(out, t, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('imagenes', nargs='+')
    ap.add_argument('--perfil', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'perfiles', 'perfil_sim.json'))
    ap.add_argument('--salida', default=None,
                    help='carpeta donde guardar las imágenes de depuración')
    args = ap.parse_args()

    perfil = cargar_perfil(args.perfil)
    p = perfil['carril']
    if args.salida:
        os.makedirs(args.salida, exist_ok=True)
    for ruta in args.imagenes:
        # Las imágenes guardadas están tal como llegan de la cámara
        img = preparar_imagen(cv2.imread(ruta), perfil['camara'])
        res = detectar_carril(img, p)
        print('{}: valido={:.0f} validez={:.2f} desplazamiento={:+.2f} '
              'angulo={:+.2f} curvatura={:+.2f} filas={}'.format(
                  os.path.basename(ruta), res['valido'], res['validez'],
                  res['desplazamiento'], res['angulo'], res['curvatura'],
                  len(res['puntos'])))
        if args.salida:
            nombre = os.path.splitext(os.path.basename(ruta))[0] + '_carril.png'
            cv2.imwrite(os.path.join(args.salida, nombre), dibujar(img, res, p))


if __name__ == '__main__':
    main()
