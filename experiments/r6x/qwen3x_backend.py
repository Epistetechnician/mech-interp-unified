"""R6 Qwen3 backend with the device/dtype of an R6X arm. Measurement code is R6's (experiments/r6/qwen3_backend.py)
unchanged; only the module dtype/device and an unhooked timing pass (protocol section 5) are added."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "r6"))
import qwen3_backend  # noqa: E402


def make_backend_class():
    base = qwen3_backend.make_backend_class()

    class Qwen3XBackend(base):
        def __init__(self, model_dir, split_items, target_layers, device, dtype):
            import torch
            if device == "cpu":
                torch.set_num_threads(int(os.environ.get("R6X_THREADS", "6")))
            else:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            super().__init__(model_dir, split_items, target_layers, device=device)
            if dtype == "float16":
                self.m.half()
            elif dtype != "float32":
                raise ValueError(dtype)
            self.dtype = dtype
            if next(self.m.parameters()).dtype != getattr(torch, dtype):
                raise RuntimeError("dtype not applied")

        def scores(self, fit):
            """R6 scores; if a 128-item batch does not fit in device memory, the same batches are split into
            sub-batches (64, 32, 16) for the backward pass. Gradient sums are additive, so only the floating-point
            summation order changes (protocol Addendum 1)."""
            try:
                return super().scores(fit)
            except self.torch.cuda.OutOfMemoryError:
                self._reset()
                self.torch.cuda.empty_cache()
            for sb in (64, 32, 16):
                try:
                    out = self._scores_sub(fit, sb)
                    self.score_sub_batch = sb
                    return out
                except self.torch.cuda.OutOfMemoryError:
                    self._reset()
                    self.torch.cuda.empty_cache()
            raise RuntimeError("scores do not fit in memory at sub-batch 16")

        def _scores_sub(self, fit, sb):
            torch = self.torch
            self._reset()
            for k in self.mask:
                self.mask[k].requires_grad_(True)
            tot = {k: torch.zeros(self.I, device=self.dev) for k in self.mask}
            for enc, g, b in self._batches(list(fit)):
                for j in range(0, len(g), sb):
                    sub = {n: v[j:j + sb] for n, v in enc.items()}
                    for k in self.mask:
                        self.mask[k].grad = None
                    self._readout(self.m(**sub).logits, g[j:j + sb], b[j:j + sb], "margin").sum().backward()
                    for k in self.mask:
                        tot[k] += self.mask[k].grad
            self._reset()
            return {k * self.I + i: float(tot[k][i]) for k in tot for i in range(self.I)}

        def time_pass(self, ids):
            """Wall time of one unhooked-equivalent forward (all masks = 1) over ids; nothing is returned or stored."""
            self._reset()
            t = time.monotonic()
            with self.torch.no_grad():
                for enc, _, _ in self._batches(list(ids)):
                    self.m(**enc)
            if self.dev == "cuda":
                self.torch.cuda.synchronize()
            return time.monotonic() - t

    return Qwen3XBackend
