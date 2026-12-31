# moe128g-ns5: moe128g-sobre-alberti-v4 con Newton-Schulz de 5 iteraciones en los expertos

## Qué es

Este experimento parte de **moe128g-sobre-alberti-v4** ([PR #212](https://github.com/cervanteslabs/parametro-golfo/pull/212), 0,9485, carpeta [`../moe128g-sobre-alberti-v4`](../moe128g-sobre-alberti-v4)). Ese envío es alberti-v4 de Iznardo (PR #193) con expertos MoE de grano fino: 128 × 160 con top-6.

Hace **un solo cambio** en el optimizador: los expertos se ortogonalizan con 5 iteraciones de Newton-Schulz en lugar de 3.

NorMuon ortogonaliza la actualización de cada matriz con Newton-Schulz (`_ortho` en [`optim_w7.py`](optim_w7.py)). En alberti-v4 conviven dos ajustes:

| | iteraciones | coeficientes |
|---|---|---|
| matrices densas 2D del tronco (`ns_iters`) | 5 | 4 de Muon (3,4445, −4,775, 2,0315) y 1 de pulido (1,875, −1,25, 0,375) |
| tensores 3D de los expertos (`expert_ns_iters`), en alberti-v4 | 3 | 3 de Muon, sin pulido |
| tensores 3D de los expertos, **en este experimento** | **5** | **4 de Muon y 1 de pulido, como el tronco** |

Cada iteración de Muon multiplica los valores singulares pequeños por unos 3,4. Con 3 iteraciones sin pulido, los que parten pequeños se quedan lejos de 1. Así, las direcciones débiles de la actualización reciben pasos mucho menores que las demás, justo lo que la ortogonalización intenta evitar. Con 5 iteraciones, los expertos se ortogonalizan como el resto del modelo.

El cambio no toca el modelo, los datos, los pasos, el lote ni los calendarios. Solo cuesta algo más de cómputo en el optimizador, ya contado en la auditoría (ver abajo).

En código, es la opción `--expert-ns-iters` de [`train_w7.py`](train_w7.py), que pasa ese número a `NorMuonW7Optim(expert_ns_iters=…)`. El optimizador de alberti-v4 ya aceptaba ese parámetro, pero `train_w7.py` lo fijaba a 3. Los otros cuatro ficheros son copias exactas de moe128g-sobre-alberti-v4 (ver [NOTICE](NOTICE)).

## Comando exacto

Desde esta carpeta, en Linux con una GPU NVIDIA (usó 70,9 GB en una H200 NVL):

```bash
python test_integrity_w7.py   # tests de alberti-v4 sin cambios; acaba en "ALL WAVE 7 INTEGRITY ... PASSED"
python train_w7.py --out RUN --cache-dir CACHE \
  --preset alberti_v4_b_moe128g --seed 101 --max-rows 765000 --wrap-rows 500000 --batch 64 --micro 32 \
  --cuts 10,25,50,75,100 --ademamix --save-raw-ck100 --ema-rate 0.0020 --expert-ns-iters 5
```

Es el comando de moe128g-sobre-alberti-v4 con `--expert-ns-iters 5` añadido. `train_w7.py` descarga el tokenizador oficial (verificado por SHA-256) y el primer fichero del dataset en la revisión `afaac33`. Lee solo las primeras 500.000 filas, en orden, y vuelve a empezar por la primera al llegar a la 500.000.

Cada `ck_XXX` se evaluó con el examen oficial:

```bash
lm_eval --model hf --model_args pretrained=RUN/ck_XXX,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 8 --output_path EVAL/ck_XXX
```

## Presupuesto

Lo calcula la auditoría de alberti-v4 (`flops_audit_w7.py`, sin cambios) antes del paso 1. El Newton-Schulz de los expertos ya entraba en la parte del optimizador con el número de iteraciones configurado (`ns_cost(m, n, expert_ns_iters)`).

| | moe128g-sobre-alberti-v4 | este experimento |
|---|---:|---:|
| pasos × lote | 11.953 × 64 | 11.953 × 64 |
| tokens | 764.992.000 | 764.992.000 |
| filas distintas / repetidas | 500.000 / 264.992 | 500.000 / 264.992 |
| parámetros totales / activos | 714.224.790 / 65.164.310 | 714.224.790 / 65.164.310 |
| 6·N_act·D | **2,99101e17** | **2,99101e17** (margen 0,30 %) |
| optimizador (auditoría extendida) | 1,262e16 | 1,929e16 |
| auditoría extendida | 2,82380e17 | 2,89058e17 |
| FLOPs declarados = máx(6ND, ext) | 2,99101e17 | **2,99101e17** |

Las dos iteraciones extra de los expertos suben el optimizador en 6,68e15 FLOPs. Aun así, la auditoría extendida sigue por debajo de 6ND, así que los FLOPs declarados no cambian.

## Resultados

BPB del examen v1.2 (lm-eval 0.4.13, FP32, `prefix_token_id=1`, `trust_remote_code=True`), checkpoint EMA de cada corte. Semilla 101, la misma que la del envío de partida.

| Corte | moe128g-sobre-alberti-v4, s101 | moe128g-sobre-alberti-v4, s102 | **este experimento, s101** | Δ frente a s101 |
|---|---:|---:|---:|---:|
| ck_010 | 1,1797 | 1,1811 | 1,1797 | 0,0 mBPB |
| ck_025 | 1,0541 | 1,0551 | 1,0521 | −2,0 mBPB |
| ck_050 | 0,9970 | 0,9965 | 0,9944 | −2,6 mBPB |
| ck_075 | 0,9665 | 0,9657 | 0,9641 | −2,4 mBPB |
| **ck_100** | **0,9485** | **0,9475** | **0,9462** | **−2,3 mBPB** |

En ck_100, por lengua:

| | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| moe128g-sobre-alberti-v4, s101 | 0,8666 | 0,9381 | 0,9975 | 1,0737 | 0,9485 |
| moe128g-sobre-alberti-v4, s102 | 0,8658 | 0,9371 | 0,9963 | 1,0722 | 0,9475 |
| este experimento, s101 | **0,8644** | **0,9363** | **0,9948** | **1,0709** | **0,9462** |

Mejora en las cuatro lenguas y en los cuatro últimos cortes. La pérdida de entrenamiento lo confirma sin mirar el examen. Comparada paso a paso con la del envío de partida (misma semilla, mismos datos en el mismo orden), `unw_nll` queda por debajo en las tres ventanas: −0,0034 nats en los pasos 1.300–3.000, −0,0037 en 3.100–6.000 y −0,0034 en 6.100–7.800. Entre las semillas 101 y 102 del envío de partida, esas ventanas difieren en +0,0016, −0,0005 y −0,0005 nats.

<!-- SEMILLA_102 -->

Comprobaciones en la GPU:
- `test_integrity_w7.py` de alberti-v4 pasa;
- la auditoría de FLOPs del entrenador da 2,99101e17 antes del paso 1;
- la comprobación de causalidad de la PR #149, en FP32, pasa sobre ck_010 (future_diff 0, batch_diff 9,5e-6, error de logsumexp 2,4e-7) y sobre ck_100 (future_diff 0, batch_diff 2,0e-5, error de logsumexp 4,8e-7).

Sin EMA, ck_100 da 0,9466 (`ck_100_raw`, solo diagnóstico). El envío usa ck_100, con EMA, como alberti-v4.

## Notas

- **Coste.** 1,59 horas de una H200 NVL, a 133.727 tokens/s de media con las evaluaciones simultáneas, y 70,9 GB de VRAM máxima, igual que el envío de partida.
- **Lo que no funcionó.** Con el mismo presupuesto se probó también una tabla de entrada factorizada (16.384 × 280 seguida de una proyección 280 → 512). Ahorra 3,7 M de parámetros activos y permite un 6 % más de tokens (12.678 pasos), pero pierde ~+0,007 nats por paso frente al envío de partida, y se paró a mitad de entrenamiento por la regla de parada fijada de antemano. También se descartó doblar las tablas léxicas (lex_buckets 131.072): según `verificar.py`, los búferes pasarían del 0,1 % de los parámetros totales.
- **Crédito.** Todo el modelo y el entrenador son de Iznardo (alberti-v4, Apache-2.0). El MoE de grano fino viene de moe128g-sobre-alberti-v4. Aquí solo cambia el número de iteraciones de Newton-Schulz de los expertos.
