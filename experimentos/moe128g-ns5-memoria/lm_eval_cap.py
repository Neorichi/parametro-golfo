"""lm_eval con la memoria de la GPU acotada (para no quitar memoria al entreno que comparte la GPU).

Uso: MEM_FRAC=0.15 python lm_eval_cap.py <argumentos de lm_eval>
"""
import os
import runpy
import sys

import torch

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEM_FRAC", "0.15")))
sys.argv = ["lm_eval"] + sys.argv[1:]
runpy.run_module("lm_eval", run_name="__main__", alter_sys=True)
