#!/bin/bash
# E7-R (golfo-ultra-fin-texto) sobre GolfoUltra v8 (Iker/golfo-ultra-v8-posthoc-s101@0605821d): ln 256 a <bos>/<eos>
# al final de ck_100. Sigue preregistro_e7.md. Máquina con 2 GPU iguales:
#   GPU 0: x0, el ck_100 publicado tal cual (no depende de nuestro código);
#   GPU 1: sonda de memoria (fija el lote de los dos exámenes), FLOPs, identidad, PR #149 y el único examen de e7.
# Si falla una puerta, e7 no se examina. Nada se sube desde aquí. Idempotente: se salta lo ya hecho.
# HASTA=preparar se para antes de la primera pasada de red (entorno, descarga y variantes).
set -uo pipefail
source /root/job.env
exec >> /root/job.log 2>&1
echo "INICIO $(date -u +%FT%TZ) $NAME ${HASTA:-todo}"
export DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 HF_HUB_DISABLE_TELEMETRY=1
R=/root; V=$R/venv; EVAL=$R/parametro-golfo; C=$R/code; W=${W:-/root/w}
EVAL_REF=f44b1cd
OFICIAL=0.931370787652329
mkdir -p $W/eval $W/var $W/mod
export HF_HOME=$W/hf
if [ ! -f $R/ENTORNO_OK ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv python3-dev git build-essential >/dev/null || { echo FALLO_APT; exit 1; }
  rm -rf $EVAL
  git clone -q https://github.com/cervanteslabs/parametro-golfo.git $EVAL && git -C $EVAL checkout -q $EVAL_REF || { echo FALLO_GIT_EVAL; exit 1; }
  python3 -m venv $V && . $V/bin/activate && pip install -q --upgrade pip
  pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 || { echo FALLO_TORCH; exit 1; }
  pip install -q transformers==4.57.6 'lm_eval[hf]==0.4.13' datasets==4.4.2 'safetensors>=0.4.5' pyarrow \
    'huggingface_hub>=0.28.0' 'accelerate>=1.2.0' 'numpy>=1.26.0' || { echo FALLO_PIP; exit 1; }
  pip freeze > $R/pip_freeze.txt; nvidia-smi > $R/nvidia_smi.txt; free -g > $R/free.txt
  touch $R/ENTORNO_OK
fi
rm -rf $C; mkdir -p $C && tar -xzf $R/code.tgz -C $C || { echo FALLO_TGZ; exit 1; }
echo "CODIGO $(cd $C && sha256sum *.py *.sh | awk '{print $2":"substr($1,1,12)}' | tr '\n' ' ')"
. $V/bin/activate
python -c "import torch;print('TORCH',torch.__version__,torch.version.cuda,[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

# 1) Descarga de ck_100 y del shard de entreno que lee restore_prefix, con tamaños y SHA-256.
if [ ! -f $W/DESCARGA_OK ]; then
  python $C/descarga_gu.py $W/base ck_100 > $W/descarga.log 2>&1 && touch $W/DESCARGA_OK \
    || { echo "FALLO_DESCARGA $(tail -3 $W/descarga.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
echo "DESCARGA_OK $(tail -1 $W/descarga.log) $(date -u +%FT%TZ)"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# 2) Variantes: enlace a los pesos; solo cambian config.json y el módulo nuevo.
python $C/empaqueta_e7.py $W/base/ck_100 $W/var/e7/ck_100 $C/modeling_fin_texto.py e7 || { echo FALLO_EMPAQUETA; exit 1; }
python $C/empaqueta_e7.py $W/base/ck_100 $W/var/apagado/ck_100 $C/modeling_fin_texto.py apagado || { echo FALLO_EMPAQUETA; exit 1; }
( cd $W/var/e7/ck_100 && sha256sum config.json modeling_fin_texto.py modeling_golfo_ultra.py configuration_golfo_ultra.py > $W/sha256_e7_ck100.txt )
echo "VARIANTES_OK $(tr '\n' ' ' < $W/sha256_e7_ck100.txt | cut -c1-300)"
[ "${HASTA:-todo}" = preparar ] && { echo "PREPARADO $(date -u +%FT%TZ)"; exit 0; }

en1() { CUDA_VISIBLE_DEVICES=1 HF_MODULES_CACHE=$W/mod/$1 "${@:2}"; }

# 3) Sonda de memoria en la GPU 1: fija el lote de x0 y de e7.
if [ ! -f $W/sonda_e7.json ]; then
  en1 sonda python $C/sonda_e7.py $W/var/e7/ck_100 $W/sonda_e7.json > $W/sonda.log 2>&1 \
    || { echo "FALLO_SONDA $(tail -3 $W/sonda.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
LOTE=$(python -c "import json;print(json.load(open('$W/sonda_e7.json'))['lote'])")
echo "SONDA_OK lote=$LOTE $(cut -c1-400 $W/sonda_e7.json | tr '\n' ' ')"

examen() {  # $1 = nombre, $2 = directorio del corte, $3 = GPU
  local dst=$W/eval/$1
  [ -f $dst/BPB.txt ] && return 0
  rm -rf $dst; mkdir -p $dst
  ( cd $EVAL && CUDA_VISIBLE_DEVICES=$3 HF_MODULES_CACHE=$W/mod/ex_$1 python -m lm_eval --model hf \
      --model_args pretrained=$2,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32 \
      --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
      --batch_size $LOTE --output_path $dst > $dst/lm_eval.log 2>&1 ) \
    || { echo "EXAMEN_FALLO $1 $(grep -m1 -E 'Error|error' $dst/lm_eval.log | cut -c1-200)"; return 1; }
  local res; res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    && echo "EXAMEN_OK $1 $(date -u +%FT%TZ)"
}

# 4) x0 en la GPU 0, en paralelo con las puertas.
( examen x0 $W/base/ck_100 0 ) &
PX0=$!

# 5) FLOPs y cuentas (parada si C > 1e14).
if [ ! -f $W/cuentas.json ]; then
  [ -f $W/flops_publicado.json ] || en1 fl_pub python $C/flops_e7.py $W/base/ck_100 $W/flops_publicado.json > $W/flops.log 2>&1
  [ -f $W/flops_e7.json ] || en1 fl_e7 python $C/flops_e7.py $W/var/e7/ck_100 $W/flops_e7.json >> $W/flops.log 2>&1
  python $C/cuentas_e7.py $W/flops_publicado.json $W/flops_e7.json > $W/cuentas.tmp 2>&1 && mv $W/cuentas.tmp $W/cuentas.json \
    || { echo "FALLO_CUENTAS $(tail -3 $W/flops.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/cuentas.tmp 2>/dev/null)"; wait $PX0; exit 1; }
fi
echo "CUENTAS_OK $(cut -c1-700 $W/cuentas.json)"

# 6) Identidad del apagado y rama encendida frente a float64 (puertas 2 y 3).
if [ ! -f $W/identidad.txt ]; then
  { [ -f $W/id_pub.pt ] || en1 id_pub python $C/identidad_e7.py $W/base/ck_100 $W/id_pub.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_pub_bis.pt ] || en1 id_pub python $C/identidad_e7.py $W/base/ck_100 $W/id_pub_bis.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_apagado.pt ] || en1 id_apagado python $C/identidad_e7.py $W/var/apagado/ck_100 $W/id_apagado.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_e7.pt ] || en1 id_e7 python $C/identidad_e7.py $W/var/e7/ck_100 $W/id_e7.pt; } >> $W/identidad.log 2>&1 \
  && python $C/compara_identidad_e7.py $W/id_pub.pt $W/id_pub_bis.pt $W/id_apagado.pt $W/id_e7.pt > $W/identidad.tmp 2>&1 \
  && mv $W/identidad.tmp $W/identidad.txt \
  || { echo "FALLO_IDENTIDAD $(tail -3 $W/identidad.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-600 $W/identidad.tmp 2>/dev/null)"; wait $PX0; exit 1; }
fi
echo "IDENTIDAD_OK $(cat $W/identidad.txt)"

# 7) PR #149 sobre e7 y sobre el publicado, en la misma prueba.
[ -f $W/pr149_e7.json ] || en1 pr149_e7 python $C/pr149.py $W/var/e7/ck_100 $W/pr149_e7.json > $W/pr149.log 2>&1
[ -f $W/pr149_pub.json ] || en1 pr149_pub python $C/pr149.py $W/base/ck_100 $W/pr149_pub.json >> $W/pr149.log 2>&1
python $C/compara_pr149_e7.py $W/pr149_e7.json $W/pr149_pub.json > $W/pr149_criterio.json 2>&1 \
  || { echo "FALLO_PR149 $(tail -3 $W/pr149.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/pr149_criterio.json)"; wait $PX0; exit 1; }
echo "PR149_OK $(cut -c1-600 $W/pr149_criterio.json)"

# 8) El único examen de e7, en la GPU 1.
examen e7 $W/var/e7/ck_100 1 || { wait $PX0; exit 1; }
wait $PX0 || { echo "EXAMEN_FALLO x0"; exit 1; }
[ -f $W/eval/x0/BPB.txt ] || { echo "EXAMEN_FALLO x0 (sin BPB)"; exit 1; }
pond() { python -c "import json,glob;r=json.load(open(glob.glob('$W/eval/$1/**/results_*.json',recursive=True)[0]))['results'];b={l:r[f'spanislm_bpb_{l}']['bits_per_byte,none'] for l in ('es','ca','gl','eu')};print(repr(0.4*b['es']+0.2*(b['ca']+b['gl']+b['eu'])))"; }
X0=$(pond x0); E7=$(pond e7)
python -c "import sys;sys.exit(0 if abs($X0-$OFICIAL)<=1e-5 else 1)" && echo "X0_EN_TOLERANCIA $X0" \
  || echo "X0_FUERA_DE_TOLERANCIA $X0 (prerregistro: corregir el entorno y repetir x0 una vez)"
python -c "import sys;sys.exit(0 if $E7 < min($OFICIAL, $X0) else 1)" && echo "REGLA_CUMPLIDA e7=$E7 x0=$X0" \
  || echo "REGLA_NO_CUMPLIDA e7=$E7 x0=$X0"
echo "FIN $(date -u +%FT%TZ)"
touch $R/TERMINADO
