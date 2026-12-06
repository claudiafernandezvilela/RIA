| Modelo | Completos | Contacto | Guía perdido | Fuera carril (desenlace) | % pasos fuera carril | Salidas carril | Paradas superadas | Guía visible | Separación mediana [p10–p90] | Sep. < 0,35 m | Sep. > 0,65 m |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c4_s1 (carril clásico, guía detected_object) | 2/5 | 3 | 0 | 0 | 8.7 % | 7 | 18/18 | 100.0 % | 0.45 m [0.38–0.63] | 5.3 % | 8.1 % |
| c4_cnn (CNN carril, guía detected_object) | 3/5 | 1 | 1 | 0 | 0.1 % | 1 | 20/20 | 98.5 % | 0.51 m [0.36–0.63] | 8.7 % | 7.3 % |
| c4_cnn + CNN guía v1 (sin reentrenar) | 3/5 | 0 | 2 | 0 | 0.0 % | 0 | 29/29 | 98.2 % | 0.48 m [0.32–0.58] | 15.1 % | 2.2 % |
| c4_cnn2_cero (CNN guía v1, k_buscar) | 4/5 | 1 | 0 | 0 | 0.2 % | 3 | 21/22 | 98.5 % | 0.47 m [0.32–0.61] | 14.7 % | 5.8 % |
| c4_cnn3 (CNN guía v2, k_buscar) | 5/5 | 0 | 0 | 0 | 0.0 % | 0 | 20/20 | 99.9 % | 0.46 m [0.39–0.51] | 2.9 % | 0.4 % |

Episodios de 500 pasos (≈ 115 s, una vuelta al circuito), configuración C4. Separación calculada con los CSV por paso (c4_s1: 5 ep., c4_cnn: 5 ep., c4_cnn_guia: 5 ep., c4_cnn2_cero: 5 ep., c4_cnn3: 3 ep.).
