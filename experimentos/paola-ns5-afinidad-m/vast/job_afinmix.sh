#!/bin/bash
# paola-ns5-afinidad-m (notas/prerregistro_afinmix.md): el ck_100 de la #376 mezclado 0,95/0,05 con el ck_075 de
# paola-ns5. Todo se baja de neorichi/minigolfo-paola-ns5 (público), en revisiones fijadas. Idempotente; marcas en
# /root/job.log. No sube nada: los resultados se descargan desde el Mac.
set -uo pipefail
exec >> /root/job.log 2>&1
echo "AFM_INICIO $(date -u +%FT%TZ)"
export DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 PYTHONUNBUFFERED=1 HF_HOME=/root/hf HF_HUB_DISABLE_TELEMETRY=1
export TRITON_DEFAULT_FP_FUSION=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_ENABLE_HF_TRANSFER=1
R=/root; V=$R/venv; G=$R/pg; A=$R/afm; W=$R/w; PAQ=$W/afm/ck_100
REPO=neorichi/minigolfo-paola-ns5; REV_AF=6c8f78ccd6b8f65ba71ffc665fbd2c570821308f; REV_MAIN=38fd82de849700ab39675bf9a6799e172c290a14
BASE_SHA=ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772
mkdir -p $W $HF_HOME

# 0) Entorno (el de paola-ns5) y repo oficial en el commit de main con el que se examinó la #376
if [ ! -f $R/ENTORNO_OK ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv python3-dev git >/dev/null || { echo AFM_FALLO apt; exit 1; }
  python3 -m venv $V && . $V/bin/activate && pip install -q --upgrade pip
  pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132 || { echo AFM_FALLO torch; exit 1; }
  pip install -q transformers==4.57.6 'lm_eval[hf]==0.4.13' datasets==4.4.2 pyarrow==27.0.0 'safetensors>=0.4.5' \
    huggingface_hub==0.36.2 hf_transfer 'accelerate>=1.2.0' numpy==2.3.5 || { echo AFM_FALLO pip; exit 1; }
  rm -rf $G && git clone -q https://github.com/cervanteslabs/parametro-golfo.git $G && git -C $G checkout -q 665638d \
    || { echo AFM_FALLO repo; exit 1; }
  touch $R/ENTORNO_OK
fi
. $V/bin/activate
cd $G || exit 1
echo "AFM_ENTORNO_OK $(python -c 'import torch;print(torch.__version__,torch.cuda.get_device_name(0))') $(date -u +%FT%TZ)"

# 1) Descargas: ck_100 de la #376 (rama afinidad), ck_075 de paola-ns5 (main) y el shard oficial (solo para la cordura)
if [ ! -f $W/DESCARGA_OK ]; then
  python - "$W" <<'EOF' || { echo AFM_FALLO descarga; exit 1; }
import hashlib, os, sys
from huggingface_hub import hf_hub_download, snapshot_download
w = sys.argv[1]
snapshot_download("neorichi/minigolfo-paola-ns5", revision="6c8f78ccd6b8f65ba71ffc665fbd2c570821308f",
                  allow_patterns=["ck_100/*"], local_dir=f"{w}/af", token=False)
snapshot_download("neorichi/minigolfo-paola-ns5", revision="38fd82de849700ab39675bf9a6799e172c290a14",
                  allow_patterns=["ck_075/*"], local_dir=f"{w}/main", token=False)
p = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet", repo_type="dataset",
                    revision="afaac338583a34e7437504a26f2bfb12f7424285", token=False)
h = hashlib.sha256()
with open(p, "rb") as f:
    for c in iter(lambda: f.read(1 << 24), b""):
        h.update(c)
assert h.hexdigest() == "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
os.symlink(os.path.realpath(p), f"{w}/shard.parquet")
print("DESCARGA", flush=True)
EOF
  touch $W/DESCARGA_OK
fi
( cd $W/af/ck_100 && sha256sum model.safetensors soporte.safetensors modeling_golfo_ultra.py config.json ) > $A/sha_descargado.txt
python - $A/sha_descargado.txt $R/sha256_afin.txt <<'EOF' || { echo AFM_FALLO huellas_af; exit 1; }
import sys
got = dict(l.split()[::-1] for l in open(sys.argv[1]))
ref = dict(l.split()[::-1] for l in open(sys.argv[2]))
for n, h in got.items():
    assert ref[n] == h, (n, h, ref[n])
print("HUELLAS_AF_OK")
EOF
S75=$(sha256sum $W/main/ck_075/model.safetensors | cut -d' ' -f1)
[ "$S75" = "2976c008edc4dc9d842cb242236c2a6225e904ff94871f114ab5a10dbac32ae0" ] || { echo "AFM_FALLO huella ck_075 $S75"; exit 1; }
echo "AFM_DESCARGA_OK ck_075 $S75 $(date -u +%FT%TZ)"

# 2) Paquete: el ck_100 de la #376 + modeling_afin_mezcla.py + el ck_075 como prev__model.safetensors
if [ ! -f $PAQ/.listo ]; then
  rm -rf $PAQ; mkdir -p $PAQ
  python - "$W/af/ck_100" "$W/main/ck_075" "$PAQ" "$A" "$BASE_SHA" <<'EOF' || { echo AFM_FALLO paquete; exit 1; }
import hashlib, json, os, shutil, sys
from pathlib import Path
af, c75, dst, a = map(Path, sys.argv[1:5]); base_sha = sys.argv[5]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(c75 / "modeling_golfo_ultra.py") == base_sha
for f in sorted(af.iterdir()):
    if f.name == "config.json" or not f.is_file():
        continue
    os.link(f, dst / f.name) if f.suffix == ".safetensors" else shutil.copyfile(f, dst / f.name)
os.link(c75 / "model.safetensors", dst / "prev__model.safetensors")
shutil.copyfile(c75 / "modeling_golfo_ultra.py", dst / "modeling_golfo_ultra_base.py")
shutil.copyfile(a / "modeling_afin_mezcla.py", dst / "modeling_afin_mezcla.py")
cfg = json.loads((af / "config.json").read_text())
assert cfg["auto_map"]["AutoModelForCausalLM"] == "modeling_golfo_ultra.GolfoUltraAfinidadLexica"
cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_afin_mezcla.GolfoUltraAfinidadMezcla"
cfg["architectures"] = ["GolfoUltraAfinidadMezcla"]
cfg["afm_mezcla_prev"] = 0.05
cfg["afm_prev_config"] = json.loads((c75 / "config.json").read_text())
(dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
print("PAQUETE", sorted(p.name for p in dst.iterdir()), flush=True)
EOF
  touch $PAQ/.listo
fi
echo "AFM_PAQUETE_OK $(date -u +%FT%TZ)"

# 3) Identidad (α = 0 frente a la #376), causalidad (check() de comprobar_tol2e5.py) y cordura (64 filas de entreno)
if [ ! -f $A/comprobaciones.json ]; then
  ( cd $A/src && PYTHONPATH=$A/src python $A/comprobar_afm.py "$PAQ" "$W/af/ck_100" "$W/shard.parquet" "$A/comprobaciones.json" ) \
    > $A/comprobaciones.log 2>&1 || { echo "AFM_FALLO comprobaciones $(tail -6 $A/comprobaciones.log | tr '\n' ' ' | cut -c1-700)"; exit 1; }
fi
echo "AFM_COMPROBACIONES_OK $(tr -d '\n' < $A/comprobaciones.json | cut -c1-600)"

# 4) Examen único de ck_100, lote 1 como la #376
nom=afm_ck_100; dst=$W/eval/$nom; mkdir -p $W/eval
if [ ! -f $W/eval/$nom.bpb ]; then
  rm -rf $dst; t0=$(date +%s)
  ( export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    lm_eval --model hf --model_args "pretrained=$PAQ,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32" \
      --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
      --batch_size 1 --output_path $dst --seed 0,1234,1234,1234 ) > $W/eval/$nom.log 2>&1 \
    || { echo "AFM_FALLO examen $(tail -5 $W/eval/$nom.log | tr '\n' ' ' | cut -c1-600)"; exit 1; }
  python evals/bpb_heldout/tools/bpb_ponderado.py $dst | tail -4 > $W/eval/$nom.bpb
  echo "AFM_EXAMEN_OK $(( $(date +%s) - t0 )) s"
fi
( cd $PAQ && sha256sum $(ls -A | grep -v '^\.') ) > $A/sha256_afm.txt
echo "AFM_FIN $(tr '\n' ' ' < $W/eval/$nom.bpb) $(date -u +%FT%TZ)"
touch $R/AFM_TERMINADO
