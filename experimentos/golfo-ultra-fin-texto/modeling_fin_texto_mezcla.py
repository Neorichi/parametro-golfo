# Copyright 2027 Neorichi. Licencia: Apache-2.0.
# Envoltorio de GolfoUltraForCausalLM (ikergarcia1996, #334/#335, Apache-2.0). modeling_golfo_ultra.py y
# configuration_golfo_ultra.py se usan sin cambios, byte a byte como en Iker/golfo-ultra-v8-posthoc-s101@0605821d.
# La penalización finita de log(256) a los dos símbolos especiales es la de la #325 (FranciscoAndreo,
# lectura.py:113-116, «We model continuation inside a text»). La mezcla 0,95/0,05 con el corte del 75 % es la de
# llull-v6 (Greg3001, #329).
"""La salida modela la continuación dentro de un texto.

Tras la tubería completa de GolfoUltra (red, n-gramas, frases, BPE y mezcla de 6 rutas):
- si ``config.e7_mezcla_prev`` = α > 0, mezcla en probabilidad (1 − α)·p100 + α·p075, donde p075 es la salida
  publicada del corte del 75 %, cargada tal cual desde la subcarpeta ``config.e7_prev_dir`` (por defecto ``prev``);
- después resta ``config.e7_pen_especiales`` nats a <bos> (id 0) y <eos> (id 1) y renormaliza.
Sin las claves, o con 0, llama al forward publicado tal cual. No añade parámetros entrenables ni lee datos propios.
"""
import math
import os

import torch
import torch.nn.functional as F

from .modeling_golfo_ultra import GolfoUltraForCausalLM, GolfoUltraOutput

N_ESPECIALES = 2  # ids 0 (<bos>) y 1 (<eos>) del tokenizador oficial


class GolfoUltraFinTextoMezcla(GolfoUltraForCausalLM):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        loaded = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        if float(getattr(model.config, "e7_mezcla_prev", 0.0) or 0.0) > 0.0:
            ruta = os.path.join(str(pretrained_model_name_or_path), getattr(model.config, "e7_prev_dir", "prev"))
            kw = {k: kwargs[k] for k in ("dtype", "torch_dtype", "device_map") if k in kwargs}
            prev = GolfoUltraForCausalLM.from_pretrained(ruta, **kw)
            prev = prev[0] if isinstance(prev, tuple) else prev
            model.prev075 = prev.to(next(model.parameters()).device).eval()
        return loaded

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        pen = float(getattr(self.config, "e7_pen_especiales", 0.0) or 0.0)
        alfa = float(getattr(self.config, "e7_mezcla_prev", 0.0) or 0.0)
        if pen <= 0.0 and alfa <= 0.0:
            return super().forward(input_ids, attention_mask, labels, **kwargs)  # salida publicada
        lp = super().forward(input_ids, attention_mask, None, **kwargs).logits
        if alfa > 0.0:
            prev = self.prev075
            if next(prev.parameters()).device != input_ids.device:
                prev.to(input_ids.device)
            lp075 = prev(input_ids).logits  # salida publicada del corte del 75 %
            lp = torch.logaddexp(lp + math.log1p(-alfa), lp075.to(lp.dtype) + math.log(alfa))
            lp = lp - lp.logsumexp(-1, keepdim=True)
        if pen > 0.0:
            d = torch.zeros(lp.size(-1), device=lp.device, dtype=lp.dtype)
            d[:N_ESPECIALES] = pen
            lp = lp - d
            lp = lp - lp.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(
            lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return GolfoUltraOutput(loss=loss, logits=lp)
