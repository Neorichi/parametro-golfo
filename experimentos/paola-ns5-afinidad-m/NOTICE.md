# paola-ns5-afinidad-m

Copyright 2027 Neorichi. Apache-2.0.

Esta carpeta mezcla, 0,95/0,05, la salida del ck_100 de paola-ns5-afinidad (#376: la lectura Afinidad léxica de FranciscoAndreo, #371, commit 95fb29514f2391ca69b131332a78bbf9258ff51e, Apache-2.0, sobre los pesos de paola-ns5) con la del ck_075 de la misma ejecución, como en la #329 (Greg3001; idea de CalvoSeko, #288/#289). La penalización de `<bos>`/`<eos>` es la de la #325 (FranciscoAndreo). paola-ns5 es un reentreno de Paola Conjunta (pablosanchezcontento-afk, #363/#364) sobre UltraGolfo-v9 (ikergarcia1996, #347/#348, Apache-2.0).

`modeling_afin_mezcla.py`, `comprobar_afm.py`, `vast/job_afinmix.sh` y README.md son de Neorichi. `comprobar_afm.py` usa `comprobar_tol2e5.py` y el resto del código de `experimentos/paola-ns5-afinidad`, cuyo NOTICE.md se aplica. El `modeling_golfo_ultra_base.py` del paquete de pesos es el `modeling_golfo_ultra.py` original de UltraGolfo-v9, sin cambios.
