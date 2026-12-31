"""Compara, tensor a tensor, las tablas ng_* de nuestros model.safetensors con las de los pesos de la PR #246 en HF.

Solo baja (por rangos HTTP) los bytes de las tablas; la red y la compuerta no se comparan.
  python compara_tablas_246.py PESOS_LOCALES corte [corte...]
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import requests

REPO, REV = "Pablosc528/minigolfo-moe128-memoria-s101", "e735b776d6123bafcce1345a527b55a61cc06d40"
PUERTA = ("ng_g1.", "ng_g2.", "ng_gh.")


def url(c):
    return f"https://huggingface.co/{REPO}/resolve/{REV}/{c}/model.safetensors"


def rango(u, a, b):
    r = requests.get(u, headers={"Range": f"bytes={a}-{b - 1}"}, stream=True, timeout=60)
    assert r.status_code == 206, r.status_code
    return r


def cabecera_remota(u):
    n = struct.unpack("<Q", rango(u, 0, 8).content)[0]
    return 8 + n, json.loads(rango(u, 8, 8 + n).content)


def cabecera_local(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


for c in sys.argv[2:]:
    loc = Path(sys.argv[1]) / c / "model.safetensors"
    b0l, hl = cabecera_local(loc)
    b0r, hr = cabecera_remota(url(c))
    kl = sorted(k for k in hl if k.startswith("ng_") and not k.startswith(PUERTA))
    kr = sorted(k for k in hr if k.startswith("ng_") and not k.startswith(PUERTA))
    assert kl == kr, (c, set(kl) ^ set(kr))
    dif, total = [], 0
    with open(loc, "rb") as f:
        for k in kl:
            assert (hl[k]["dtype"], hl[k]["shape"]) == (hr[k]["dtype"], hr[k]["shape"]), k
            a, b = hl[k]["data_offsets"]
            f.seek(b0l + a)
            hloc, rest = hashlib.sha256(), b - a
            while rest:
                x = f.read(min(rest, 1 << 24)); hloc.update(x); rest -= len(x)
            a2, b2 = hr[k]["data_offsets"]
            hrem = hashlib.sha256()
            for x in rango(url(c), b0r + a2, b0r + b2).iter_content(1 << 22):
                hrem.update(x)
            total += b - a
            if hloc.digest() != hrem.digest():
                dif.append(k)
    print(c, "tensores", len(kl), "bytes", total, "IDENTICAS" if not dif else f"DISTINTAS {dif}", flush=True)
