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
    vuelve a voltear si el perfil lo indica.

    Si la imagen no llega con el tamaño del perfil (ancho x alto, 480x640
    en el simulador; en el real depende de la app), se lleva a ese tamaño
    igual que las fotos reales del entrenamiento de las CNN
    (dataset_carril.a_480x640): se recorta a la proporción y se escala. En
    el simulador no cambia nada."""
    ancho, alto = int(camara.get('ancho', 480)), int(camara.get('alto', 640))
    h, w = img_bgr.shape[:2]
    if (w, h) != (ancho, alto):
        prop = alto / float(ancho)
        if abs(h / float(w) - prop) > 0.02:
            if h / float(w) > prop:          # más alta: se quita lo de arriba (el suelo cercano importa)
                img_bgr = img_bgr[h - int(round(w * prop)):]
            else:                            # más ancha: se recorta centrada
                nw = int(round(h / prop))
                img_bgr = img_bgr[:, (w - nw) // 2:(w - nw) // 2 + nw]
        img_bgr = cv2.resize(img_bgr, (ancho, alto), interpolation=cv2.INTER_AREA)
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


def _a_suelo(u, v, p, cx):
    """Píxel -> suelo plano, en anchos de carril (X a la derecha, Z hacia
    delante). Con la perspectiva del perfil, ancho(v) = k * (v - y_horizonte)
    px corresponde a un ancho de carril, y la focal da la profundidad."""
    dv = p['k_ancho_carril'] * (np.asarray(v, float) - p['y_horizonte'])
    return (np.asarray(u, float) - cx) / dv, p['focal_px'] / dv


def _a_imagen(X, Z, p, cx):
    """Suelo (anchos de carril) -> píxel (u, v). Inversa de _a_suelo."""
    dv = p['focal_px'] / np.asarray(Z, float)
    return cx + np.asarray(X, float) * dv, p['y_horizonte'] + dv / p['k_ancho_carril']


def _centros_desde_borde(mascara, asfalto, p, ancho):
    """Modo borde exterior (curvas). Al entrar en una curva a la izquierda la
    cámara solo ve la línea continua exterior, que cruza la imagen en
    diagonal: cortada en horizontal mide más que una línea y no tiene pareja.

    1. Se sigue la línea de abajo arriba: en la primera fila, el tramo blanco
       más a la derecha con asfalto al lado (fuera de la línea exterior hay
       un arcén de asfalto, así que no se exige tierra; el asfalto se mira
       dejando 3 px de borde difuminado); en las siguientes, el tramo más
       cercano a la posición prevista por las filas anteriores. Así no se
       confunde con la base y el poste blancos de las señales.
    2. Se ajusta x = f(y) en la imagen y se quitan los puntos que se alejan
       del ajuste (borde_resid_max_px).
    3. Si la línea seguida tiene huecos es la discontinua central y no el
       borde (pasa con el robot girado hacia dentro): el carril queda a su
       derecha en vez de a su izquierda (borde_continua_min).
    4. Se pasan puntos del ajuste al suelo y el centro del carril se pone
       medio ancho de carril hacia dentro, en perpendicular a la línea (no en
       horizontal, que es lo que falla con la línea en diagonal).
    Devuelve los centros como píxeles [(u, v)] y el número de filas con borde."""
    cx = ancho / 2.0
    us, vs = [], []
    filas = list(range(p['roi_y_max'], p['roi_y_min'] - 1, -p['borde_paso_px']))
    for y in filas:
        grosor = p['k_ancho_linea'] * (y - p['y_horizonte'])
        cand = []
        for x0, x1 in _tramos(mascara[y]):
            if not 0.5 * grosor <= (x1 - x0 + 1) <= p['borde_grosor_max'] * grosor:
                continue
            a_izq, a_der = _asfalto_a_los_lados(asfalto[y], x0 - 3, x1 + 3,
                                                p['asfalto_margen'])
            if a_izq or a_der:
                cand.append((x0 + x1) / 2.0)
        if not cand:
            continue
        if not us:
            x = max(cand)
        else:
            prev = us[-1]
            if len(us) >= 2:            # extrapolar con la pendiente de las dos últimas
                prev += (us[-1] - us[-2]) / (vs[-1] - vs[-2]) * (y - vs[-1])
            x = min(cand, key=lambda c: abs(c - prev))
            if abs(x - prev) > p['borde_salto_px']:
                continue
        us.append(x)
        vs.append(y)
    if len(us) < p['borde_filas_min']:
        return [], len(us)
    # Continua (borde exterior, el carril queda a su izquierda) o discontinua
    # (línea central, el carril queda a su derecha): la continua aparece en
    # casi todas las filas entre la primera y la última en que se ve; la
    # discontinua deja huecos
    span = filas.index(vs[-1]) - filas.index(vs[0]) + 1
    lado = -1.0 if len(us) / span >= p['borde_continua_min'] else 1.0
    us, vs = np.array(us), np.array(vs, float)
    grado = 2 if len(us) >= 2 * p['borde_filas_min'] else 1
    for _ in range(2):                  # ajuste y una pasada quitando atípicos
        c = np.polyfit(vs, us, grado)
        resid = np.abs(np.polyval(c, vs) - us)
        ok = resid <= p['borde_resid_max_px']
        if ok.all() or ok.sum() < p['borde_filas_min']:
            break
        us, vs = us[ok], vs[ok]
    if ok.sum() < p['borde_filas_min']:
        return [], int(ok.sum())
    v = np.linspace(vs.max(), vs.min(), 12)       # de cerca a lejos
    X, Z = _a_suelo(np.polyval(c, v), v, p, cx)
    tX, tZ = np.gradient(X), np.gradient(Z)
    n = np.hypot(tX, tZ)
    n[n == 0] = 1.0
    tX, tZ = tX / n, tZ / n
    # normal hacia la izquierda de la dirección (tX, tZ): (-tZ, tX); con la
    # línea discontinua el centro va hacia la derecha (lado = +1)
    xc, zc = X + lado * 0.5 * tZ, Z - lado * 0.5 * tX
    bien = zc > 0.05
    u, vv = _a_imagen(xc[bien], zc[bien], p, cx)
    return [(float(a), float(b)) for a, b in zip(u, vv)], len(us)


# ===================================================================== CNN
# Alternativa a la visión clásica (carril.metodo = "cnn" en el perfil): una
# red multitarea (cnn_carril.py) que, a partir de la imagen, da directamente
# desplazamiento, ángulo, curvatura y validez (con la misma semántica y signos
# que la salida_suelo de arriba) y, como tarea auxiliar, una máscara de las
# líneas. Se ejecuta con cv2.dnn desde un fichero ONNX: no necesita torch.

ANCHO_REF, ALTO_REF = 480, 640      # px: imagen de referencia (la del simulador)
_REDES = {}


def entrada_cnn(img_bgr, p):
    """Imagen -> tensor de entrada de la red (1, 3, alto, ancho), RGB en
    [0, 1]. Es la MISMA función en el entrenamiento y en la ejecución.
    1. Si la imagen no es de 480x640 se escala a ese tamaño.
    2. Se recortan las filas cnn_recorte_y (px sobre la imagen 480x640): el
       cielo y lo que queda por encima del horizonte no aportan.
    3. Se escala a cnn_entrada = [ancho, alto] px."""
    if img_bgr.shape[:2] != (ALTO_REF, ANCHO_REF):
        img_bgr = cv2.resize(img_bgr, (ANCHO_REF, ALTO_REF), interpolation=cv2.INTER_AREA)
    y0, y1 = p['cnn_recorte_y']
    an, al = p['cnn_entrada']
    rec = cv2.resize(img_bgr[y0:y1], (an, al), interpolation=cv2.INTER_AREA)
    rgb = rec[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def _red_cnn(ruta):
    """Carga (una sola vez) la red ONNX; ruta relativa a p3/."""
    if not os.path.isabs(ruta):
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), ruta)
    if ruta not in _REDES:
        _REDES[ruta] = cv2.dnn.readNetFromONNX(ruta)
    return _REDES[ruta]


def detectar_carril_cnn(img_bgr, p):
    """Mismo diccionario que detectar_carril, calculado por la red.
    cnn_escala (opcional, perfil) multiplica desplazamiento, ángulo y
    curvatura: sirve para corregir en el perfil real un sesgo de escala medido
    en la calibración sin tocar la red.
    cnn_sesgo_desplazamiento (opcional, perfil) se resta al desplazamiento
    antes de la escala: corrige una cámara descentrada en el móvil (con el
    robot centrado en el carril, la red da ese valor en vez de 0)."""
    red = _red_cnn(p['cnn_modelo'])
    red.setInput(entrada_cnn(img_bgr, p))
    reg, seg = red.forward(['reg', 'seg'])
    desp, ang, curv, validez = (float(v) for v in np.asarray(reg).reshape(-1)[:4])
    desp -= p.get('cnn_sesgo_desplazamiento', 0.0)
    # cnn_sesgo_angulo (opcional, perfil): ángulo que da la red con el robot
    # recto en una recta (en el real salía sesgado: cámara girada en el soporte)
    ang -= p.get('cnn_sesgo_angulo', 0.0)
    ed, ea, ec = p.get('cnn_escala', [1.0, 1.0, 1.0])
    # cnn_angulo_max_curva (opcional, real, 10/12): en las curvas a la
    # izquierda el real daba ángulo +0,2/+0,33 (robot girado hacia dentro) y en
    # simulación nunca pasaba de +0,3 (media -0,1/-0,25). Con ángulo positivo la
    # política gira a la derecha y pierde al guía, que se va por la izquierda.
    # En curva (|curvatura| > cnn_curva_umbral) el ángulo no puede pasar de
    # este valor hacia el lado de dentro de la curva. Sin la clave, nada.
    # cnn_curva_sesgo (opcional, real, 10/12): [k_desp, k_ang]. Con el robot
    # centrado y tangente en una curva a la izquierda la red daba desplazamiento
    # +0,08/+0,26/+0,40 y ángulo +0,04/+0,41/+0,37 (solo ve la línea exterior).
    # Se resta k·(|curvatura| - 0,1) con el signo de la curva (curva a la
    # derecha: al revés). Sin la clave, nada.
    kc = p.get('cnn_curva_sesgo')
    if kc and validez >= p['validez_min']:
        c = curv * ec
        f = max(0.0, abs(c) - p.get('cnn_curva_sesgo_desde', 0.1))
        sg = -1.0 if c < 0 else 1.0     # curva a la izquierda: curvatura < 0
        desp += sg * kc[0] * f / max(1e-6, ed)
        ang += sg * kc[1] * f / max(1e-6, ea)
    amax = p.get('cnn_angulo_max_curva')
    if amax is not None and validez >= p['validez_min']:
        c = curv * ec
        if c < -p.get('cnn_curva_umbral', 0.2):
            ang = min(ang, amax / max(1e-6, ea))
        elif c > p.get('cnn_curva_umbral', 0.2):
            ang = max(ang, -amax / max(1e-6, ea))
    return {'valido': 1.0 if validez >= p['validez_min'] else 0.0,
            'validez': validez,
            'desplazamiento': float(np.clip(desp * ed, -1, 1)),
            'angulo': float(np.clip(ang * ea, -1, 1)),
            'curvatura': float(np.clip(curv * ec, -1, 1)),
            'puntos': [], 'ajuste': None,
            'mascara_cnn': np.asarray(seg).reshape(np.asarray(seg).shape[-2:])}


def detectar_carril(img_bgr, p):
    """Detección del carril. Con carril.metodo = "cnn" la hace la red
    (detectar_carril_cnn); sin la clave o con "opencv", la visión clásica."""
    if p.get('metodo', 'opencv') == 'cnn':
        return detectar_carril_cnn(img_bgr, p)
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
    # Pocas filas con pareja de líneas: probar con el borde exterior solo
    # (opcional; sin la clave en el perfil, el detector es el de antes)
    if p.get('borde_exterior', False) and sum(q[2] == 2 for q in puntos) < p['filas_min']:
        centros, n_borde = _centros_desde_borde(mascara, asfalto, p, ancho)
        n_filas_borde = len(range(p['roi_y_max'], p['roi_y_min'] - 1, -p['borde_paso_px']))
        validez_borde = p['peso_una_linea'] * n_borde / n_filas_borde
        if centros and validez_borde > validez:
            puntos = [(u, int(round(v)), 1, None, None) for u, v in centros
                      if p['y_horizonte'] < v <= alto]
            validez = validez_borde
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

    if p.get('salida_suelo', False):
        # Opcional: las tres salidas medidas sobre el suelo (en anchos de
        # carril), sin la perspectiva. En la imagen el desplazamiento de la
        # fila de abajo depende también de lo girado que esté el robot; en el
        # suelo, el desplazamiento es la distancia lateral al centro del
        # carril a la altura de la cámara (Z = 0) y el ángulo, el del carril
        # respecto al robot, por separado.
        X, Z = _a_suelo(xs, ys, p, ancho / 2.0)
        gs = 2 if len(puntos) >= p['filas_parabola'] else 1
        cs = np.polyfit(Z, X, gs, w=w)              # X = f(Z), anchos de carril
        # Se evalúa en z_ref (anchos de carril por delante de la cámara): en
        # las curvas cerradas extrapolar hasta Z = 0 con una parábola se va
        # demasiado lejos de los puntos vistos
        z_ref = max(min(p.get('z_ref_suelo', 0.0), Z.max()), 0.0)
        a0 = np.polyval(cs, z_ref)                  # centro del carril en z_ref
        b0 = np.polyval(np.polyder(cs), z_ref)      # dX/dZ en z_ref
        # > 0: robot a la derecha del centro (el centro queda a su izquierda);
        # en semianchos, como el de la imagen
        res['desplazamiento'] = float(np.clip(-a0 * np.sqrt(1 + b0 ** 2) / 0.5
                                              / p['desplazamiento_max'], -1, 1))
        res['angulo'] = float(np.clip(math.degrees(math.atan(b0)) / p['angulo_max'], -1, 1))
        res['curvatura'] = (float(np.clip(2.0 * cs[0] / p['curvatura_suelo_max'], -1, 1))
                            if gs == 2 else 0.0)

    res['valido'] = 1.0 if validez >= p['validez_min'] else 0.0
    return res


class FiltroCarril:
    """Suaviza en el tiempo la salida de detectar_carril (solo sensores, vale
    igual en el simulador y en el robot real). Se activa si el bloque carril
    tiene filtro_alfa; si no, devuelve la medida tal cual.

      - medida válida y coherente con la anterior: media exponencial
        f = alfa·nueva + (1 - alfa)·f;
      - medida válida pero con un salto de desplazamiento > filtro_salto_max
        respecto a lo filtrado: se trata como un fallo (en la curva el detector
        salta a veces de un lado a otro entre pasos), salvo que coincida con la
        medida anterior: entonces el cambio es real y se reinicia con ella;
      - fallo (inválida o salto): se mantiene el último valor filtrado durante
        filtro_mantener_pasos pasos con la validez multiplicada por
        filtro_decaimiento en cada uno; después se olvida (validez 0, valores 0)
        y la siguiente medida válida se acepta tal cual, aunque salte.

    actualizar(carril) -> (validez, desplazamiento, angulo, curvatura)."""

    def __init__(self, p):
        self.p = p
        self.activo = p.get('filtro_alfa') is not None
        self.reiniciar()

    def reiniciar(self):
        self.f = None           # [desplazamiento, angulo, curvatura] filtrados
        self.validez = 0.0
        self.fallos = 0
        self.previa = None      # última medida sin filtrar (None si inválida)

    def actualizar(self, carril):
        if carril['valido']:
            nueva = np.array([carril['desplazamiento'], carril['angulo'],
                              carril['curvatura']], dtype=float)
        if not self.activo:
            if carril['valido']:
                return (carril['validez'],) + tuple(nueva)
            return carril['validez'], 0.0, 0.0, 0.0
        p = self.p
        previa, self.previa = self.previa, (nueva if carril['valido'] else None)
        # dos medidas seguidas que coinciden entre sí pero no con lo filtrado:
        # el cambio es real (no un salto suelto) y se reinicia con la nueva
        confirmada = (previa is not None and carril['valido']
                      and abs(nueva[0] - previa[0]) <= p['filtro_salto_max'])
        if carril['valido'] and self.f is None:
            self.f, self.validez, self.fallos = nueva, carril['validez'], 0
        elif carril['valido'] and abs(nueva[0] - self.f[0]) <= p['filtro_salto_max']:
            a = p['filtro_alfa']
            self.f = a * nueva + (1.0 - a) * self.f
            self.validez, self.fallos = carril['validez'], 0
        elif confirmada:
            self.f, self.validez, self.fallos = nueva, carril['validez'], 0
        else:
            self.fallos += 1
            if self.f is not None and self.fallos <= p['filtro_mantener_pasos']:
                self.validez *= p['filtro_decaimiento']
            else:
                self.reiniciar()
        if self.f is None:
            return 0.0, 0.0, 0.0, 0.0
        return (float(self.validez),) + tuple(float(v) for v in self.f)


def dibujar(img_bgr, res, p):
    """Imagen de depuración: máscara en verde, filas, líneas encontradas,
    centro del carril, recta ajustada y valores de salida."""
    out = img_bgr.copy()
    alto, ancho = out.shape[:2]
    if 'mascara_cnn' in res:
        # Máscara de líneas de la red, devuelta a su sitio en la imagen
        y0, y1 = p['cnn_recorte_y']
        fy = alto / float(ALTO_REF)
        y0, y1 = int(y0 * fy), int(y1 * fy)
        m = cv2.resize(res['mascara_cnn'], (ancho, y1 - y0)) > 0.5
        out[y0:y1][m] = (0, 200, 0)
    else:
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
