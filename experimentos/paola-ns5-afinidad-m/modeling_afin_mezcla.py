# Copyright 2027 Neorichi. Licencia: Apache-2.0.
# paola-ns5-afinidad-m: la lectura Afinidad léxica de la #371 (FranciscoAndreo, Apache-2.0; modeling_golfo_ultra.py sin
# cambios, el de la #376) mezclada 0,95/0,05 con el ck_075 de la misma ejecución, como la #329 (Greg3001; idea de
# CalvoSeko, #288/#289). El ck_075 se lee con el modeling original de UltraGolfo-v9 (ikergarcia1996, #347/#348),
# copiado sin cambios como modeling_golfo_ultra_base.py. La penalización de <bos>/<eos> es la de la #325.
"""log p = log(0,95·p_afin + 0,05·p_075), renormalizada.

p_afin es la salida de GolfoUltraAfinidadLexica tal cual (ya resta ln 256 a los ids 0 y 1). p_075 es la del ck_075
publicado, con ln 256 restado a los ids 0 y 1 y renormalizada antes de mezclar. Sin la clave afm_mezcla_prev, o con
0, el modelo es la #376 exacta. El ck_075 va en la misma carpeta como prev__model.safetensors y su config.json dentro
del nuestro, en afm_prev_config.
"""
import json
import math
import os
import tempfile

import torch
import torch.nn.functional as F

from .modeling_golfo_ultra import GolfoUltraAfinidadLexica, GolfoUltraOutput
from .modeling_golfo_ultra_base import GolfoUltraForCausalLM as GolfoUltraBase

PREFIJO = "prev__"
N_ESPECIALES = 2


def _prepara_prev(raiz, cfg_prev):
    origen = os.path.join(raiz, PREFIJO + "model.safetensors")
    if not os.path.isfile(origen):
        raise FileNotFoundError(f"falta {origen}: la mezcla necesita la carpeta local completa de ck_100")
    tmp = tempfile.mkdtemp(prefix="afm_prev_")
    os.symlink(os.path.abspath(origen), os.path.join(tmp, "model.safetensors"))
    with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg_prev, fh)
    return tmp


class GolfoUltraAfinidadMezcla(GolfoUltraAfinidadLexica):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        cargado = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        modelo = cargado[0] if isinstance(cargado, tuple) else cargado
        if float(getattr(modelo.config, "afm_mezcla_prev", 0.0) or 0.0) > 0.0:
            ruta = _prepara_prev(str(pretrained_model_name_or_path), modelo.config.afm_prev_config)
            prev = GolfoUltraBase.from_pretrained(ruta, dtype=torch.float32).eval()
            prev.requires_grad_(False)
            modelo.prev075 = prev
            prev.to(modelo.embed_tokens.weight.device)
        return cargado

    @torch.no_grad()
    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        a = float(getattr(self.config, "afm_mezcla_prev", 0.0) or 0.0)
        if a <= 0.0:
            return super().forward(input_ids, attention_mask, labels, **kwargs)  # la #376 exacta
        lp = super().forward(input_ids, attention_mask, None, **kwargs).logits
        active = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:  # el mismo modo determinista que usa la lectura de la #371
            torch.use_deterministic_algorithms(True, warn_only=True)
            lq = self.prev075(input_ids).logits.to(lp.device, lp.dtype)
        finally:
            torch.use_deterministic_algorithms(active, warn_only=warn)
        d = torch.zeros(lq.size(-1), device=lq.device, dtype=lq.dtype)
        d[:N_ESPECIALES] = math.log(256.0)
        lq = (lq - d).log_softmax(-1)
        lp = torch.logaddexp(lp + math.log1p(-a), lq + math.log(a))
        lp = lp - lp.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(
            lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return GolfoUltraOutput(loss=loss, logits=lp)
