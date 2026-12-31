#!/bin/bash
# Aplica la memoria de conteos de n-gramas de moe128-memoria (PR #246, pablosanchezcontento-afk, Apache-2.0,
# commit 470b76d5) a los cinco checkpoints de N5 (moe128g-ns5 s101), con la misma receta y los mismos rangos de
# filas que esa PR (tablas, filas de ajuste, órdenes 3-7, compuerta con estado, 250 iteraciones, semilla 0).
# Corre en la instancia de N5 a la vez que las colas. Idempotente: cada paso se salta si su salida ya existe.
# Necesita en /root/mem los scripts de la PR (ngram_tablas.py, ng_red_w7.py, ng_red_w7h.py, ngram_empaqueta_w7.py,
# ngram_empaqueta.py, modeling_paola_golfo.py, ng_addon_w7.py, comprueba_w7ng.py).
set -uo pipefail
cd /root/mem || exit 1
. /root/venv/bin/activate
exec >> /root/mem/memoria.log 2>&1
echo "MEM_INICIO $(date -u +%FT%TZ)"
CK=/vol/runs/n5_b2_s101
T=/root/mem/tokens.npy
export GOLFO_TOKENS=$T
EVAL=/root/parametro-golfo
EVAL_BATCH=${EVAL_BATCH:-2}   # la GPU la comparten el entreno de las colas (79 GB) y su examen (35 GB)
export MEM_FRAC=${MEM_FRAC:-0.15}
mkdir -p NGRAM OUT logs eval_bpb
if [ ! -f $T ]; then
  python -c "
import numpy as np
a = np.memmap('/vol/cache/shard_0_tokens.uint16', dtype=np.uint16, mode='r').reshape(-1, 1001)
assert a.shape == (500000, 1001)
m = np.lib.format.open_memmap('$T.tmp', mode='w+', dtype=np.uint16, shape=a.shape); m[:] = a; m.flush()
print('tokens', a.shape)" && mv $T.tmp $T || { echo FALLO_TOKENS; exit 1; }
fi
echo "TOKENS $(sha256sum $T | cut -c1-16)"
# 1) tablas (CPU), las cuatro a la vez, en segundo plano
pids=()
for spec in "R499200 0:499200" "S6 0:374400" "S3 0:187200" "S1 0:62400"; do
  set -- $spec
  [ -f NGRAM/$1/info.json ] && continue
  ( nice -n 10 python ngram_tablas.py --rangos $2 --cmin 3 --cmax 7 --salida NGRAM/$1 --tokens $T > logs/tablas_$1.log 2>&1 \
      && echo "TABLAS_OK $1 $(date -u +%FT%TZ)" || echo "FALLO_TABLAS $1" ) &
  pids+=($!)
done
# 2) salidas y estado de la red en las filas de ajuste (GPU, sin gradiente), mientras se hacen las tablas
for spec in "ck_100 499200 800" "ck_075 499600 400" "ck_050 382164 300" "ck_025 190932 300" "ck_010 76230 250"; do
  set -- $spec
  [ -f red_$1.npz ] && continue
  python ng_red_w7h.py $CK/$1 $2 $3 red_$1.tmp.npz > logs/red_$1.log 2>&1 && mv red_$1.tmp.npz red_$1.npz \
    && echo "RED_OK $1 $(grep -E 'nll red|dif con' logs/red_$1.log | tr '\n' ' ')" || echo "FALLO_RED $1"
done
[ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
for n in R499200 S6 S3 S1; do ( cd NGRAM/$n && sha256sum *.npy > ../sha256_$n.txt ); done
# 3) por corte: compuerta y empaquetado -> examen -> comprobaciones -> compuerta aparte y SHA-256
for spec in "ck_100 R499200" "ck_075 R499200" "ck_050 S6" "ck_025 S3" "ck_010 S1"; do
  set -- $spec; c=$1; o=OUT/$c; dst=/root/mem/eval_bpb/$c
  if [ ! -f $o/ajuste_compuerta.json ]; then
    [ -f red_$c.npz ] || { echo "FALTA_RED $c"; continue; }
    nice -n 5 python ngram_empaqueta_w7.py --ck $CK/$c --tablas NGRAM/$2 --red red_$c.npz --salida $o --estado --iters 250 \
        --tokens $T > logs/empaqueta_$c.log 2>&1 \
      && echo "EMPAQUETA_OK $c $(grep -E 'ajuste final|peso medio' logs/empaqueta_$c.log | tr '\n' ' ' | cut -c1-220)" \
      || { echo "FALLO_EMPAQUETA $c"; continue; }
  fi
  if [ ! -f $o/compuerta.safetensors ]; then
    python -c "
import sys
from safetensors import safe_open
from safetensors.torch import save_file
d = {}
with safe_open(sys.argv[1] + '/model.safetensors', framework='pt') as f:
    for k in f.keys():
        if k.startswith(('ng_g1.', 'ng_g2.', 'ng_gh.')):
            d[k] = f.get_tensor(k)
save_file(d, sys.argv[1] + '/compuerta.safetensors', metadata={'format': 'pt'})
print('compuerta', sorted(d), sum(v.numel() for v in d.values()))" $o && ( cd $o && sha256sum model.safetensors > sha256.txt )
  fi
  if [ ! -f $dst/BPB.txt ]; then
    rm -rf $dst; mkdir -p $dst
    ( cd $EVAL && python /root/mem/lm_eval_cap.py --model hf \
        --model_args pretrained=/root/mem/$o,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
        --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
        --batch_size $EVAL_BATCH --output_path $dst > $dst/lm_eval.log 2>&1 ) || { echo "EVAL_FALLO $c"; continue; }
    res=$(find $dst -name 'results_*.json' | head -1)
    ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
      && echo "MEM_EVAL_OK $c $(tr '\n' ' ' < $dst/BPB.txt) $(date -u +%FT%TZ)"
  fi
  if [ $c = ck_100 ] || [ $c = ck_010 ]; then
    [ -f pr149_$c.json ] || { python /root/pr149.py /root/mem/$o pr149_$c.json > logs/pr149_$c.log 2>&1; echo "PR149 $c $(tr -d '\n' < pr149_$c.json 2>/dev/null | cut -c1-300)"; }
  fi
  if [ $c = ck_100 ] && [ ! -f logs/comprueba_ck_100.log ]; then
    nice -n 5 python comprueba_w7ng.py $o $CK/ck_100 > logs/comprueba_ck_100.log 2>&1
    echo "COMPRUEBA $(grep -E 'suma 1|lote|causalidad|apagada|nll fila' logs/comprueba_ck_100.log | tr '\n' ' ' | cut -c1-500)"
  fi
  echo "DISCO $(df -h /vol | tail -1 | awk '{print $3, $4}')"
done
echo "MEM_FIN $(date -u +%FT%TZ)"
