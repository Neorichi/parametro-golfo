# moe128g-ns5-memoria: moe128g-ns5 con la memoria de conteos de n-gramas de moe128-memoria

## Qué es

Junta dos cambios ya publicados, cada uno con su envío, sobre moe128-sobre-alberti-v4 (PR #212):

- **La red** es moe128g-ns5 (PR #251, carpeta `experimentos/moe128g-ns5`). Es moe128 con los expertos ortogonalizados con 5 iteraciones de Newton-Schulz en lugar de 3, y da 0,9462 sin memoria. Sus pesos no se tocan.
- **La memoria** es la de moe128-memoria, de **pablosanchezcontento-afk** (PR #246, que la añadió a los pesos de moe128 y dio 0,9456). Es una capa fija a la salida: cuenta n-gramas exactos (órdenes 3 a 7) en las filas de entreno que ya ha visto cada corte, y una compuerta de 4.744 parámetros la mezcla con la red. La idea, el código y la receta son suyos. Aquí se usan **sin cambiar nada**: los mismos scripts (copias exactas, commit `470b76d5`), las mismas filas para las tablas y para el ajuste, los mismos órdenes, la misma compuerta con estado, 250 iteraciones y semilla 0.

La única diferencia con la PR #246 es la red de debajo. Este envío mide si las dos mejoras se suman. El examen no se usa para nada: ni para elegir la variante (no se ha probado ninguna otra) ni para ajustar la compuerta.

La mezcla, descrita en la PR #246:

    p(v) = p_red(v) · (w0 + Σ_c w_c · (1 − S_c/B_c)) + Σ_c w_c · A_c(v)/B_c

B es cuántas veces se vio el contexto de c tokens. A(v) es cuántas veces lo siguió v, contando solo los pares vistos al menos 2 veces. S es la suma de esas A. La distribución suma 1 por construcción y es estrictamente causal.

## Resultado (examen v1.2, ventana de 1.000 tokens)

| Corte | moe128g-ns5 (sin memoria) | Con memoria | Cambio |
|---|---:|---:|---:|
| ck_010 | 1,1797 | 1,1768 | −3,0 mBPB |
| ck_025 | 1,0521 | 1,0488 | −3,3 mBPB |
| ck_050 | 0,9944 | 0,9899 | −4,4 mBPB |
| ck_075 | 0,9641 | 0,9602 | −3,9 mBPB |
| **ck_100** | **0,9462** | **0,9434** | **−2,8 mBPB** |

Por lengua en ck_100: ES 0,8619 · CA 0,9345 · GL 0,9916 · EU 1,0672, frente a 0,8644 / 0,9363 / 0,9948 / 1,0709 sin memoria. Mejora en las cuatro.

Mejora en los cinco cortes, entre −2,8 y −4,4 mBPB. En ck_100, la memoria da lo mismo sobre las dos redes: −2,84 mBPB sobre moe128 (PR #246: 0,94848 → 0,94564) y −2,8 sobre moe128g-ns5 (0,9462 → 0,9434). La mejora del optimizador (−2,3 mBPB) y la de la memoria se suman.

## Datos de cada corte

Los mismos rangos que la PR #246. moe128g-ns5 tiene los mismos pasos, lote y orden de datos que moe128, así que cada corte ha visto exactamente las mismas filas:

| Corte | Filas vistas por la red | Tablas (filas) | Ajuste de la compuerta (filas) |
|---|---|---|---|
| ck_010 | 0–76.479 | 0–62.399 | 76.230–76.479 (250) |
| ck_025 | 0–191.231 | 0–187.199 | 190.932–191.231 (300) |
| ck_050 | 0–382.463 | 0–374.399 | 382.164–382.463 (300) |
| ck_075 | todas (0–499.999) | 0–499.199 | 499.600–499.999 (400) |
| ck_100 | todas (0–499.999) | 0–499.199 | 499.200–499.999 (800) |

Las tablas solo dependen de las filas, no de la red, así que son las mismas que las de la PR #246. Comprobado: los 25 búferes `ng_*` de cada uno de los cinco cortes son idénticos byte a byte a los de sus pesos publicados (`Pablosc528/minigolfo-moe128-memoria-s101`, revisión `e735b77`). `compara_tablas_246.py` lo comprueba bajando solo esos bytes, por rangos HTTP. Además, se generaron dos veces, en la máquina de la GPU y en otra máquina: los 25 ficheros del juego S1 salen idénticos byte a byte. La caché de tokens sale de la revisión `afaac33` del dataset; su SHA-256 empieza por `ce1e58499758f00c` (`tokens.npy`, 500.000 × 1.001, uint16).

## Cómputo

Se declara lo mismo que en la PR #246, sobre la base de moe128g-ns5 (2,99101e17), que tiene los mismos N_act y D que moe128. Total: **2,99411e17 ≤ 3e17**.

- Pasadas hacia delante sin gradiente de la red de cada corte sobre sus filas de ajuste: 2.050 filas × (2·65.164.310·1000 + 4·18·384·500.500) = 2,95541e14.
- Ajuste de la compuerta: 6 × 4.744 parámetros × 2,05e6 tokens × 250 iteraciones = 1,45878e13.
- Tablas: hash, ordenación y recuento con enteros, sin operaciones de coma flotante.

No hubo pruebas previas para elegir la variante: se aplicó tal cual la receta elegida en la PR #246. En el campo `tokens`, las 2.050 filas de ajuste cuentan como filas repetidas: 767.042.000 tokens y 267.042 filas repetidas. No se lee ninguna fila más allá de la 500.000.

## Comandos

En la instancia, `memoria_n5.sh` hace todo en orden. Lo que sigue es lo mismo, con rutas genéricas. Los pesos de moe128g-ns5 van en `PESOS/ck_XXX`, que es la revisión `699d9dd` de `neorichi/minigolfo-moe128g-ns5-s101`. La caché de tokens va en `tokens.npy`.

```bash
# 1) tablas (CPU, unos 4 minutos en total en paralelo)
python ngram_tablas.py --rangos 0:62400  --cmin 3 --cmax 7 --salida NGRAM/S1 --tokens tokens.npy
python ngram_tablas.py --rangos 0:187200 --cmin 3 --cmax 7 --salida NGRAM/S3 --tokens tokens.npy
python ngram_tablas.py --rangos 0:374400 --cmin 3 --cmax 7 --salida NGRAM/S6 --tokens tokens.npy
python ngram_tablas.py --rangos 0:499200 --cmin 3 --cmax 7 --salida NGRAM/R499200 --tokens tokens.npy
# 2) salidas y estado de la red en las filas de ajuste (GPU, sin gradiente)
export GOLFO_TOKENS=tokens.npy
python ng_red_w7h.py PESOS/ck_010 76230 250 red_ck_010.npz
python ng_red_w7h.py PESOS/ck_025 190932 300 red_ck_025.npz
python ng_red_w7h.py PESOS/ck_050 382164 300 red_ck_050.npz
python ng_red_w7h.py PESOS/ck_075 499600 400 red_ck_075.npz
python ng_red_w7h.py PESOS/ck_100 499200 800 red_ck_100.npz
# 3) ajuste de la compuerta y empaquetado (semilla 0)
python ngram_empaqueta_w7.py --ck PESOS/ck_010 --tablas NGRAM/S1 --red red_ck_010.npz --salida OUT/ck_010 --estado --iters 250 --tokens tokens.npy
python ngram_empaqueta_w7.py --ck PESOS/ck_025 --tablas NGRAM/S3 --red red_ck_025.npz --salida OUT/ck_025 --estado --iters 250 --tokens tokens.npy
python ngram_empaqueta_w7.py --ck PESOS/ck_050 --tablas NGRAM/S6 --red red_ck_050.npz --salida OUT/ck_050 --estado --iters 250 --tokens tokens.npy
python ngram_empaqueta_w7.py --ck PESOS/ck_075 --tablas NGRAM/R499200 --red red_ck_075.npz --salida OUT/ck_075 --estado --iters 250 --tokens tokens.npy
python ngram_empaqueta_w7.py --ck PESOS/ck_100 --tablas NGRAM/R499200 --red red_ck_100.npz --salida OUT/ck_100 --estado --iters 250 --tokens tokens.npy
```

`modeling_w7ng.py` de cada corte es el `modeling_w7.py` de moe128g-ns5, que es el de moe128 byte a byte, seguido de `ng_addon_w7.py`. Lo escribe `ngram_empaqueta_w7.py`.

## Ficheros

- De la PR #246, sin cambios: `ngram_tablas.py`, `ng_red_w7.py`, `ng_red_w7h.py`, `ngram_empaqueta_w7.py`, `ngram_empaqueta.py`, `modeling_paola_golfo.py`, `ng_addon_w7.py` y `comprueba_w7ng.py`. Su aviso original está en `NOTICE-moe128-memoria`. SHA-256 (commit `470b76d5`):
  - `ngram_tablas.py`: `eb11755c3573492dab919b2fdcba4c9b35d7876834adc2b72472ff7cbffcf03b`
  - `ng_red_w7.py`: `b11dabcee5636613810aead28c053b2a466d48c7167d4def797f3889036290dc`
  - `ng_red_w7h.py`: `c19d1bc4890584562080c7180b663bb5e75618ea51e3023a3129235c18bb2909`
  - `ngram_empaqueta_w7.py`: `4eb76fdd1c5edd0116d6642ff7a67c811f8424f88c66d8f12d2f4023ac1dde37`
  - `ngram_empaqueta.py`: `469e0e996e0c526bef2a6f6263f7baadde52f791913b328a7750cac78ade35fb`
  - `modeling_paola_golfo.py`: `42fa9762863440a685fdaa3953c6e283353a0d1223aa98dca980fb874c18a27a`
  - `ng_addon_w7.py`: `1659006d78d144e43499faa99daf6092c9a829b08c86fa3fecc9c277f475d8d3`
  - `comprueba_w7ng.py`: `84a9337eda1443dab87c219df101946cf090c64256546a6ca6205733e75691b0`
- Nuevos: `memoria_n5.sh` (todo el proceso en la instancia), `armar_memoria.py` (rehace un corte a partir de la red, las tablas y la compuerta, para comprobar que sale idéntico) y `lm_eval_cap.py` (lm-eval con la memoria de la GPU acotada; no cambia el resultado)) y `pr149.py` (la prueba de la PR #149 en FP32, como en alberti-v4; `memoria_n5.sh` la espera en `/root/pr149.py`).

## Comprobaciones

En ck_100, con `comprueba_w7ng.py` sobre filas de entreno y con la prueba de la PR #149:

- Causalidad: cambiar el token 250 no cambia nada antes de él (diferencia máxima 0). PR #149: `future_diff=0`.
- Invariancia al lote: dos filas juntas o por separado dan lo mismo (diferencia máxima 0). PR #149: `batch_diff=2,0e-5`.
- La distribución suma 1: error máximo de logsumexp 2,4e-7.
- Con la compuerta toda en la red, la salida es la de moe128g-ns5: diferencia máxima 4,8e-7.
- Los `model.safetensors` publicados se armaron en otra máquina, a partir de los pesos de moe128g-ns5, las tablas y la compuerta. Tienen el mismo SHA-256 que los que se evaluaron.

SHA-256 de los `model.safetensors` (pesos en `neorichi/minigolfo-moe128g-ns5-memoria-s101`):

  - `ck_010`: `0ed9a2601d1c6e76e3852de6aa6893aa951641b8f1efdd88f228accb7aa33a7e`
  - `ck_025`: `5a372625304c28c30b439004689a54c038e6ab6c21c09a628059a759cbf4dfcf`
  - `ck_050`: `7db7c47ebb1ad139bc2619890ff364af5d4927c3f9ac7971af522f92429e0c44`
  - `ck_075`: `45bf74d8ab8c790eecafe3b6c60ddb7a0b21348e29b8674756e51e236b444efb`
  - `ck_100`: `7323cc6acd740d8066d4589e7ddb544ace6907188aa1b3f83577ba3e2e421bd2`
