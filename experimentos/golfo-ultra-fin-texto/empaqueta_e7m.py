"""Monta una variante de E7+M: el ck_100 de GolfoUltra v8 como en E7 (enlace a los pesos y al tokenizador, copia de
los dos .py del autor con su SHA-256), el módulo con mezcla y, en ck_100/prev/, el ck_075 publicado tal cual: enlaces
a sus ficheros, copia de sus dos .py (mismo SHA-256) y su config.json sin tocar.
- e7m: e7_pen_especiales = ln 256, e7_mezcla_prev = 0,05, e7_prev_dir = "prev" y e7_receta;
- e7m0: igual, con e7_mezcla_prev = 0 (debe dar E7 exacto).

Uso: python empaqueta_e7m.py ORIGEN_CK100 ORIGEN_CK075 DESTINO MODULO {e7m|e7m0}
"""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

o100, o075, dst, mod, modo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
assert modo in ("e7m", "e7m0"), modo
PY = {"modeling_golfo_ultra.py": "ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772",
      "configuration_golfo_ultra.py": "e784cec49dc24ecbed9b210ba2bdbf37c84c16975465b6ffbe2805c15ce41dbe"}


def copia(orig, d, tocar_config):
    d.mkdir(parents=True)
    for f in sorted(orig.iterdir()):
        if f.name.startswith(".") or (f.name == "config.json" and tocar_config):
            continue
        if f.name in PY or f.name == "config.json":
            shutil.copyfile(f, d / f.name)
            if f.name in PY:
                assert hashlib.sha256((d / f.name).read_bytes()).hexdigest() == PY[f.name], f.name
        else:
            (d / f.name).symlink_to(f.resolve())


if dst.exists():
    shutil.rmtree(dst)
copia(o100, dst, True)
copia(o075, dst / "prev", False)
c075 = json.loads((dst / "prev" / "config.json").read_text(encoding="utf-8"))
assert c075["posthoc_rutas_mode"] == "none" and c075["auto_map"]["AutoModelForCausalLM"].startswith("modeling_golfo_ultra.")
shutil.copyfile(mod, dst / "modeling_fin_texto_mezcla.py")
cfg = json.loads((o100 / "config.json").read_text(encoding="utf-8"))
assert cfg["auto_map"]["AutoModelForCausalLM"] == "modeling_golfo_ultra.GolfoUltraForCausalLM", cfg["auto_map"]
assert cfg["posthoc_rutas_mode"] == "rutas6" and cfg["bos_token_id"] == 0 and cfg["eos_token_id"] == 1
cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_fin_texto_mezcla.GolfoUltraFinTextoMezcla"
cfg["architectures"] = ["GolfoUltraFinTextoMezcla"]
cfg["e7_pen_especiales"] = math.log(256)
cfg["e7_mezcla_prev"] = 0.05 if modo == "e7m" else 0.0
cfg["e7_prev_dir"] = "prev"
cfg["e7_receta"] = ("E7+M (Neorichi): 0,95·p100 + 0,05·p075 en probabilidad, con p100 la salida publicada de "
                    "GolfoUltra v8 (6 rutas) y p075 la del ck_075 publicado tal cual (prev/, ruta única), como la "
                    "mezcla de llull-v6 (Greg3001, #329); después ln 256 a <bos> (id 0) y <eos> (id 1) y "
                    "renormalización, la penalización de la #325 (FranciscoAndreo). Con e7_mezcla_prev = 0 es E7")
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("EMPAQUETADO", dst, modo, sorted(p.name for p in dst.iterdir()), sorted(p.name for p in (dst / "prev").iterdir()))
