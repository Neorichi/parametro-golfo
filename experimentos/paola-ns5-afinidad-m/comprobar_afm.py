# Copyright 2027 Neorichi. Licencia: Apache-2.0.
"""Comprobaciones de paola-ns5-afinidad-m antes del examen (notas/prerregistro_afinmix.md).

1. Identidad: con afm_mezcla_prev = 0, la salida es la de la #376 (error <= 2e-5).
2. Causalidad: check() de comprobar_tol2e5.py (la #371 con la tolerancia de la enmienda 1) sobre el modelo mezclado.
3. Cordura: pérdida en las filas 499.000 a 499.063 no peor que la de la #376 en más de 0,05 nats.

Uso (desde la carpeta src de la #371): python comprobar_afm.py PAQ PAQ_376 SHARD SALIDA
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM

import comprobar_tol2e5 as C


def carga(p, **kw):
    torch.manual_seed(20270101)
    torch.set_float32_matmul_precision("highest")
    m, info = AutoModelForCausalLM.from_pretrained(p, local_files_only=True, trust_remote_code=True, dtype=torch.float32,
                                                   use_safetensors=True, output_loading_info=True, **kw)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), info
    return m.requires_grad_(False).eval().to("cuda")


paq, base, shard, salida = map(Path, sys.argv[1:5])
res = {}
x = C.inputs()["full"][0].cuda()

# 1) identidad: el modelo mezclado con afm_mezcla_prev = 0 frente a la #376 cargada aparte
cfg = json.loads((paq / "config.json").read_text())
m = carga(paq)
assert type(m).__name__ == "GolfoUltraAfinidadMezcla" and hasattr(m, "prev075") and cfg["afm_mezcla_prev"] == 0.05
m.config.afm_mezcla_prev = 0.0
y0 = m(x).logits
m.config.afm_mezcla_prev = 0.05
y1 = m(x).logits
mb = carga(base)
assert type(mb).__name__ == "GolfoUltraAfinidadLexica"
yb = mb(x).logits
res["identidad"] = C.diff(y0, yb)
res["efecto_mezcla"] = C.diff(y1, yb)
assert res["identidad"] <= 2e-5 and res["efecto_mezcla"] > 1e-4, res

# cordura, base (#376)
t = pq.read_table(shard, columns=["tokens"]).slice(499000, 64)
rows = torch.tensor(t.column("tokens").to_pylist(), dtype=torch.long)[:, :1000].cuda()


def perdida(m):
    tot = 0.0
    for i in range(0, 64, 4):
        tot += float(m(input_ids=rows[i:i + 4], labels=rows[i:i + 4]).loss) * 4
    return tot / 64


res["cordura_base"] = perdida(mb)
del mb, y0, y1, yb; torch.cuda.empty_cache()

# 2) causalidad sobre el modelo mezclado
res["causalidad"] = C.check(m, "cuda")
# 3) cordura
res["cordura_afm"] = perdida(m)
res["cordura_ok"] = res["cordura_afm"] <= res["cordura_base"] + 0.05
res["parametros"] = sum(p.numel() for p in m.parameters())
res["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
salida.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res), flush=True)
assert res["cordura_ok"], res
