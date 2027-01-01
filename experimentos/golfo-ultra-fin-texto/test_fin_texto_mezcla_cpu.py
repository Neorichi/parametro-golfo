"""Prueba en CPU del envoltorio con mezcla (E7+M), con un GolfoUltra de juguete propio (no el código del autor).
Carga real por AutoModelForCausalLM + trust_remote_code, con import relativo, como en lm-eval; el corte del 75 % se
carga desde ck_100/prev. Comprueba: α = 0 da E7 exacto; E7+M frente a la cuenta en float64; futuro 0,0; pérdida.

Uso: python test_fin_texto_mezcla_cpu.py CARPETA_CON_modeling_fin_texto.py
"""
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

MODULO = Path(sys.argv[1]) / "modeling_fin_texto_mezcla.py"
tmp = Path(tempfile.mkdtemp())
ck = tmp / "ck_100"
ck.mkdir()
os.environ["HF_MODULES_CACHE"] = str(tmp / "mods")
CONF = '''
from transformers import PretrainedConfig
class GolfoUltraConfig(PretrainedConfig):
    model_type = "golfo_ultra"
    def __init__(self, vocab_size=64, hidden_size=16, **kwargs):
        self.vocab_size = vocab_size; self.hidden_size = hidden_size
        super().__init__(**kwargs)
'''
MODEL = '''
import torch, torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from .configuration_golfo_ultra import GolfoUltraConfig
class GolfoUltraOutput(CausalLMOutputWithPast):
    pass
class GolfoUltraForCausalLM(PreTrainedModel):
    config_class = GolfoUltraConfig
    base_model_prefix = "golfo_ultra"
    def __init__(self, config):
        super().__init__(config)
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size)
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return super().from_pretrained(*args, **kwargs)
    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        h = self.emb(input_ids).cumsum(1) / torch.arange(1, input_ids.size(1) + 1).unsqueeze(-1)  # causal
        logits = self.head(h).log_softmax(-1)
        logits[..., 1] = logits[..., 1] + 2.0
        logits = logits - logits.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return GolfoUltraOutput(loss=loss, logits=logits)
GolfoUltraForCausalLM.register_for_auto_class("AutoModelForCausalLM")
'''
AUTO = {"AutoConfig": "configuration_golfo_ultra.GolfoUltraConfig",
        "AutoModelForCausalLM": "modeling_golfo_ultra.GolfoUltraForCausalLM"}
for d in (ck, ck / "prev"):
    d.mkdir(exist_ok=True)
    (d / "configuration_golfo_ultra.py").write_text(CONF)
    (d / "modeling_golfo_ultra.py").write_text(MODEL)
shutil.copy(MODULO, ck / "modeling_fin_texto_mezcla.py")
sys.path.insert(0, str(tmp))  # solo para construir los juguetes y guardar sus pesos
cfgmod = importlib.import_module("ck_100.configuration_golfo_ultra")
modmod = importlib.import_module("ck_100.modeling_golfo_ultra")
for d, semilla in ((ck, 0), (ck / "prev", 1)):
    torch.manual_seed(semilla)
    toy = modmod.GolfoUltraForCausalLM(cfgmod.GolfoUltraConfig())
    w = tmp / f"w{semilla}"
    toy.save_pretrained(w)
    shutil.copy(w / "model.safetensors", d / "model.safetensors")
    base_cfg = dict(json.loads((w / "config.json").read_text()), auto_map=AUTO)
    (d / "config.json").write_text(json.dumps(base_cfg))
from transformers import AutoModelForCausalLM

base_cfg = json.loads((ck / "config.json").read_text())


def carga(carpeta, extra, envoltorio):
    c = dict(base_cfg, **extra)
    if envoltorio:
        c["auto_map"] = dict(AUTO, AutoModelForCausalLM="modeling_fin_texto_mezcla.GolfoUltraFinTextoMezcla")
    (carpeta / "config.json").write_text(json.dumps(c))
    return AutoModelForCausalLM.from_pretrained(str(carpeta), trust_remote_code=True, dtype=torch.float32).eval()


L = math.log(256)
pub075 = AutoModelForCausalLM.from_pretrained(str(ck / "prev"), trust_remote_code=True, dtype=torch.float32).eval()
pub = carga(ck, {}, False)
e7 = carga(ck, {"e7_pen_especiales": L}, True)
e7m0 = carga(ck, {"e7_pen_especiales": L, "e7_mezcla_prev": 0.0}, True)
e7m = carga(ck, {"e7_pen_especiales": L, "e7_mezcla_prev": 0.05}, True)
assert type(e7m).__name__ == "GolfoUltraFinTextoMezcla" and hasattr(e7m, "prev075") and not hasattr(e7, "prev075")
g = torch.Generator().manual_seed(123)
x = torch.randint(2, 64, (2, 50), generator=g)
with torch.no_grad():
    lp100, lp075 = pub(x).logits.double(), pub075(x).logits.double()
    a, a0, b = e7(x).logits, e7m0(x).logits, e7m(x).logits
    ref = torch.logaddexp(lp100 + math.log(0.95), lp075 + math.log(0.05))
    ref = ref - ref.logsumexp(-1, keepdim=True)
    ref[..., :2] -= L
    ref = ref - ref.logsumexp(-1, keepdim=True)
    xf = x.clone()
    xf[:, 25:] = torch.randint(2, 64, (2, 25), generator=g)
    fut = (e7m(xf).logits[:, :25] - b[:, :25]).abs().max().item()
    loss = e7m(x, labels=x).loss.item()
y = x[:, 1:, None]
res = {"alfa0_contra_e7": (a0 - a).abs().max().item(),
       "mezcla_vs_float64_p": (b.double().exp() - ref.exp()).abs().max().item(),
       "mezcla_vs_float64_logp": (b.double() - ref).abs().max().item(),
       "logsumexp": b.logsumexp(-1).abs().max().item(), "futuro": fut,
       "loss_coherente": abs(loss + b[:, :-1].gather(-1, y).mean().item()),
       "prev_distinto_de_100": (lp075 - lp100).abs().max().item()}
ok = (res["alfa0_contra_e7"] == 0.0 and res["mezcla_vs_float64_p"] <= 1e-6 and res["mezcla_vs_float64_logp"] <= 1e-5
      and res["logsumexp"] <= 1e-5 and res["futuro"] == 0.0 and res["loss_coherente"] < 1e-5
      and res["prev_distinto_de_100"] > 0.1)
print(json.dumps(res, indent=1))
print("TODO_OK" if ok else "FALLO")
shutil.rmtree(tmp)
sys.exit(0 if ok else 1)
