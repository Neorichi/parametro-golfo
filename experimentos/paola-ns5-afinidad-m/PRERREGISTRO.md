# Prerregistro: paola-ns5-afinidad-m (2-ene-2027, 20:20 UTC)

Se escribe antes de montar el paquete, sin ninguna pasada ni examen de esta configuración. No se cambia después.

## Hipótesis

Mezclar la salida de la lectura Afinidad léxica de la #371 (nuestro ck_100 de la #376) con la del ck_075 de la misma
ejecución, 0,95/0,05 como en la #329, baja el BPB ponderado de ck_100 frente a la #376 (0,922135).

Previsión: entre −0,1 y −0,4 mBPB. En la #364, la mezcla con ck_075 y el −ln 256 juntos bajaron 0,42 frente al
control. En la #359, la mezcla sola bajó 0,16. Puede salir peor, porque la lectura ya calibra con el prefijo.

## Un solo cambio, sin elegir nada

- log p = log(0,95·p_afin + 0,05·p_075), renormalizada.
  - p_afin es la salida de `ck_100` de la #376, sin cambios (ya lleva −ln 256 en `<bos>`/`<eos>`).
  - p_075 es la salida del `ck_075` publicado de paola-ns5, a la que se resta ln 256 en los ids 0 y 1 antes de mezclar, y se renormaliza.
- α = 0,05 es la constante de la #329 y no se ajusta. No hay piloto, ni barrido, ni otra configuración.
- `ck_075` se carga con el `modeling_golfo_ultra.py` original (SHA-256 `ad9a287f…`), copiado como
  `modeling_golfo_ultra_base.py`. Los pesos van como `prev__model.safetensors`, byte a byte.
- ck_010 a ck_075 son los de paola-ns5, sin cambios.

## Comprobaciones antes del examen

- Causalidad: la `check()` de `comprobar_tol2e5.py` de la #376, con tolerancia de 2e-5 (enmienda 1 de
  prerregistro_ns5_afinidad.md) sobre el modelo mezclado.
- Con α = 0: la salida debe coincidir con la de la #376 con un error ≤ 2e-5.
- Cordura: pérdida en las mismas 64 filas de entreno (499.000 a 499.063) no peor que la de la #376 en más de 0,05 nats.

## Examen y publicación

- Un solo examen de ck_100: lm-eval 0.4.13, FP32, `prefix_token_id=1`, `max_length=1000`, lote 1.
- Se publica sea cual sea el resultado, como envío aparte con Base #376. Si sale peor, es un resultado negativo.
- FLOPs: los de la #376, sin cambios. Parámetros totales: los de la #376 más los elementos del ck_075.

## Paradas (solo técnicas)

- Alguna comprobación falla y no es por un error del montaje.
- El gasto de este paso pasa de 3 USD.

## Créditos

FranciscoAndreo (Afinidad léxica #371/#372, −ln 256 #325), Greg3001 (mezcla #329), CalvoSeko (idea, #288/#289),
pablosanchezcontento-afk (#363/#364) e ikergarcia1996 (#347/#348).
