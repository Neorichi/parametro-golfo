# paola-ns5-afinidad-m: Afinidad léxica (#371) mezclada con ck_075

Este envío no entrena nada. Toma el ck_100 de **paola-ns5-afinidad** (#376: los pesos de paola-ns5 con la lectura
Afinidad léxica de FranciscoAndreo, #371/#372) y mezcla su salida con la del `ck_075` de la misma ejecución, con la
constante de la #329 (Greg3001; idea de CalvoSeko, #288/#289):

log p = log(0,95 · p_afin + 0,05 · p_075), renormalizada.

- p_afin es la salida del ck_100 de la #376, sin cambios (ya resta ln 256 a `<bos>`/`<eos>`).
- p_075 es la del `ck_075` publicado de paola-ns5. Se le resta ln 256 en los ids 0 y 1 (#325) y se renormaliza antes
  de mezclar.
- α = 0,05 no se ajustó. No hubo piloto ni barrido: una configuración y un examen (PRERREGISTRO.md).

| Corte | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| `ck_010` (paola-ns5) | 1,065282 | 1,201120 | 1,251844 | 1,360238 | 1,188753 |
| `ck_025` (paola-ns5) | 0,941120 | 1,038904 | 1,095344 | 1,189897 | 1,041277 |
| `ck_050` (paola-ns5) | 0,887293 | 0,971897 | 1,027852 | 1,112037 | 0,977274 |
| `ck_075` (paola-ns5) | 0,861124 | 0,937762 | 0,992388 | 1,070595 | 0,944599 |
| `ck_100` Afinidad léxica (#376) | 0,842823 | 0,913786 | 0,969145 | 1,042098 | 0,922135 |
| `ck_100` Afinidad léxica + mezcla con `ck_075` | 0,842631 | 0,913520 | 0,968721 | 1,041824 | **0,921866** |

La mezcla baja 0,27 milésimas frente a la #376, y baja en las cuatro lenguas. La previsión registrada era de −0,1 a
−0,4.

Pesos: [neorichi/minigolfo-paola-ns5, rama `afinidad-m`](https://huggingface.co/neorichi/minigolfo-paola-ns5/tree/6ef160ad31aa7829cd0f7269a62a31a447f14be6)
(revisión `6ef160ad31aa7829cd0f7269a62a31a447f14be6`; los ficheros de `ck_100` son los del commit `ed997c14…`, y el siguiente solo cambia la ficha). Sale de la rama `afinidad` (#376, `6c8f78cc…`) y en `ck_100`
solo añade:

- `prev__model.safetensors`: el `ck_075/model.safetensors` de paola-ns5, byte a byte (`2976c008…`; copiado en el
  servidor de Hugging Face).
- `modeling_golfo_ultra_base.py`: el `modeling_golfo_ultra.py` original de UltraGolfo-v9 (`ad9a287f…`), con el que se
  lee el `ck_075`.
- `modeling_afin_mezcla.py` (de esta carpeta) y un `config.json` que apunta a él, con `afm_mezcla_prev: 0.05` y la
  configuración del `ck_075` en `afm_prev_config`.

Las huellas de todos los ficheros del paquete examinado están en `sha256_afm.txt`. La mezcla necesita la carpeta local
completa (como en la #364): descárguese `ck_100` con `snapshot_download` y pásese la ruta a lm-eval.

## Comprobaciones (`comprobar_afm.py`, `comprobaciones.json`)

- **Identidad.** Con `afm_mezcla_prev = 0`, la salida coincide con la de la #376: diferencia máxima 0,0.
- **Efecto.** Con 0,05, la salida cambia (diferencia máxima 1,41 frente a la #376), así que el ck_075 se carga y se usa.
- **Causalidad.** `check()` de `comprobar_tol2e5.py` de la #376 sobre el modelo mezclado: future 0 exacto;
  lote ≤ 7,6e-6, truncado ≤ 5,7e-6, etiquetas 0, normalización ≤ 4,8e-7. Pasa con la tolerancia de 2e-5.
- **Cordura.** En las filas de entreno 499.000 a 499.063, 0,15682 con la mezcla y 0,15652 con la #376. Solo es un
  control de errores.

## Examen

lm-eval 0.4.13, FP32, `prefix_token_id=1`, `max_length=1000`, lote 1, `HF_HUB_OFFLINE=1`, en una A100 80GB PCIe de
Vast (1.720 s). Se examinó una sola vez.

## Cómo se reproduce (`vast/job_afinmix.sh`)

En una máquina con GPU, copie en `/root/afm/`: `modeling_afin_mezcla.py`, `comprobar_afm.py` y, en `src/`, el
contenido de `experimentos/paola-ns5-afinidad` (el código de la #371). Copie también `vast/sha256_afin.txt` en
`/root/sha256_afin.txt`. Luego ejecute `bash vast/job_afinmix.sh`. El script descarga de Hugging Face, sin token, el
ck_100 de la #376 y el ck_075 de paola-ns5, y comprueba sus huellas. Después monta el paquete, hace las comprobaciones
y el examen.

## Cómputo y parámetros

- FLOPs: los de la #376, sin cambios: 298.537.745.510.173.069. La mezcla es inferencia, y `ck_075` es un corte de la
  misma ejecución.
- Parámetros totales: los de la #376 (3.940.581.979) más los de `ck_075` contados igual que en la #364 (3.656.862.183:
  3.156.362.183 elementos del safetensors y 500.500.000 del prefijo que recupera). Total: 7.597.444.162.
- Activos: los de la red por token en el entreno, 51.074.248.

## Material de terceros

- FranciscoAndreo: Afinidad léxica (#371/#372) y la penalización de separadores (#325).
- Greg3001: la mezcla con `ck_075` (#329). CalvoSeko: la idea (#288/#289).
- pablosanchezcontento-afk: Paola Conjunta (#363/#364). ikergarcia1996: UltraGolfo-v9 (#347/#348) y
  `modeling_golfo_ultra_base.py`.
- Neorichi: paola-ns5, `modeling_afin_mezcla.py`, `comprobar_afm.py`, `vast/` y este README.

Licencia: Apache-2.0. Véase NOTICE.md.
