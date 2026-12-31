"""Rehace el model.safetensors de un corte con memoria sin volver a ajustar la compuerta.

Junta los pesos de la red (sin tocar), las tablas (búferes ng_*, con bufs_de_tablas de la PR #246) y la compuerta ya
ajustada (compuerta.safetensors), igual que ngram_empaqueta_w7.py. Sirve para armar en el Mac los mismos ficheros que
se evaluaron en la instancia sin descargarlos, y comprobar con SHA-256 que salen idénticos.

Uso: python armar_memoria.py CARPETA_PR246 CK_RED TABLAS COMPUERTA SALIDA_SAFETENSORS
"""
import hashlib
import sys
from pathlib import Path

pr246, ck, tablas, compuerta, salida = (Path(a) for a in sys.argv[1:6])
sys.path.insert(0, str(pr246))
from safetensors.torch import load_file, save_file  # noqa: E402

from ngram_empaqueta import bufs_de_tablas  # noqa: E402

bufs, sizes = bufs_de_tablas([tablas], list(range(3, 8)))
sd = load_file(str(ck / "model.safetensors"))
assert not any(k.startswith("ng_") for k in sd)
sd.update(bufs)
g = load_file(str(compuerta))
assert sorted(g) == ["ng_g1.bias", "ng_g1.weight", "ng_g2.bias", "ng_g2.weight", "ng_gh.weight"], sorted(g)
sd.update(g)
save_file({k: v.contiguous() for k, v in sd.items()}, str(salida), metadata={"format": "pt"})
h = hashlib.sha256()
with open(salida, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
print("ARMADO", salida, h.hexdigest(), "tamaños", sizes)
