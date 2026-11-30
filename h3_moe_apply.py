"""
H3 MoE Apply / Free Cache nodes (part of the h3_moe package; drop the h3_moe folder into ComfyUI/custom_nodes/).  v4

Takes a MiniMax-H3 MODEL loaded the normal way from your dense int8 file and makes blocks 15..34
use  out = shared(x) + experts[argmax(normalize(x) @ router.T)](x)   (top-1 + always-on shared
expert, no probability scaling; identical to the reference shared_moe.py at inference).

v2 change: the expert modules are kept OUTSIDE the model's module tree. Each block's existing mlp
module stays in place and only its forward() is redirected. v1 put the experts inside the tree and
ComfyUI's unload code later crashed trying to restore weights at paths that no longer existed.

Expert weights come from the file written by the "H3 MoE Build Experts" node (or h3_moe_convert.py).
Put experts files in ComfyUI/models/h3_moe/ (older files in models/diffusion_models/ whose name
contains "moe" are still found).

v3: adds the "H3 MoE Free Cache" node (releases the ~17 GB of cached experts without restarting
ComfyUI). No change to the MoE forward path.

Notes
 * The experts (~17 GB) stay in system RAM and are copied to the GPU as each block runs.
 * LoRAs that modify the FFN of blocks 15..34 (e.g. a distillation/turbo LoRA) do not apply to the
   experts: the dense FFN weights they patch are no longer used in those blocks.
 * If another node also redirects mlp.forward (e.g. an FFN-chunking patch), disable it for MoE runs.
"""
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management as mm
import folder_paths
from comfy.ldm.minimax.model import MLP

_H3_DIR = os.path.join(folder_paths.models_dir, "h3_moe")
os.makedirs(_H3_DIR, exist_ok=True)
folder_paths.add_model_folder_path("h3_moe", _H3_DIR)

_CACHE = {}  # experts file path -> {layer: H3MoEMLP}; avoids reloading 17 GB when the node re-runs


class H3MoEMLP(nn.Module):
    """Shared expert + top-1 of 8 private experts. Lives outside the diffusion model's tree."""

    def __init__(self, hidden, shared_w, private_w, operations, dtype=None, device=None, num_experts=8):
        super().__init__()
        self.shared = MLP(hidden, shared_w, dtype=dtype, device=device, operations=operations)
        self.experts = nn.ModuleList(
            MLP(hidden, private_w, dtype=dtype, device=device, operations=operations)
            for _ in range(num_experts))
        self.router = nn.Module()
        self.router.weight = nn.Parameter(
            torch.empty(num_experts, hidden, dtype=torch.float32, device=device), requires_grad=False)
        self.num_experts = num_experts
        self.log_routing = False
        self.layer_id = -1
        self._announced = False

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError(f"H3MoEMLP expects packed [tokens, hidden], got {tuple(x.shape)}")
        if not self._announced:
            self._announced = True
            print(f"[H3 MoE] block {self.layer_id}: MoE forward is running ({x.shape[0]} tokens)")
        w = mm.cast_to(self.router.weight, dtype=torch.float32, device=x.device)
        logits = F.linear(F.normalize(x.float(), dim=-1), w)
        chosen = logits.argmax(dim=-1)
        out = self.shared(x)
        if self.log_routing:
            counts = torch.bincount(chosen, minlength=self.num_experts).tolist()
            print(f"[H3 MoE] block {self.layer_id}: tokens per expert {counts}")
        for e, expert in enumerate(self.experts):
            idx = torch.nonzero(chosen == e, as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            part = expert(x.index_select(0, idx))
            out.index_add_(0, idx, part.to(out.dtype))
        return out


def _moe_files():
    new = [n for n in folder_paths.get_filename_list("h3_moe")
           if n.lower().endswith(".safetensors") and ("expert" in n.lower() or "moe" in n.lower())]
    old = [n for n in folder_paths.get_filename_list("diffusion_models") if "moe" in n.lower() and n not in new]
    return new + old or ["(run the H3 MoE Build Experts node, or put an experts file in models/h3_moe)"]


def _resolve(name):
    return folder_paths.get_full_path("h3_moe", name) or folder_paths.get_full_path("diffusion_models", name)


def _redirect(moe):
    def fwd(x):
        return moe(x)
    return fwd


class H3MoEApply:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "experts_file": (_moe_files(),),
            "log_routing": ("BOOLEAN", {"default": False,
                                        "tooltip": "Print how many tokens each expert gets (first MoE block, every call)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "H3 MoE"

    def apply(self, model, experts_file, log_routing):
        from safetensors import safe_open

        path = _resolve(experts_file)
        if path is None:
            raise FileNotFoundError(f"experts file not found: {experts_file}")

        m = model.clone()
        dm = m.model.diffusion_model
        if not hasattr(dm, "blocks"):
            raise ValueError("connected MODEL has no .blocks; this node is for MiniMax-H3")
        hidden = dm.hidden_size

        f = safe_open(path, framework="pt", device="cpu")
        keys = list(f.keys())
        layers = sorted(int(mt.group(1)) for k in keys if (mt := re.fullmatch(r"blocks\.(\d+)\.mlp\.router\.weight", k)))
        if not layers:
            raise ValueError("no MoE blocks found in the experts file (expected blocks.N.mlp.router.weight)")

        first = layers[0]
        shared_w = f.get_slice(f"blocks.{first}.mlp.shared.fc2.weight").get_shape()[1]
        private_w = f.get_slice(f"blocks.{first}.mlp.experts.0.fc2.weight").get_shape()[1]
        print(f"[H3 MoE] blocks {layers[0]}..{layers[-1]} ({len(layers)}), hidden {hidden}, "
              f"shared {shared_w}, private {private_w} x8")

        modules = _CACHE.get(path)
        if modules is None:
            dense_linear = type(dm.blocks[first].mlp.fc1)  # same (quantization-aware) Linear class the model uses

            class _Ops:
                Linear = dense_linear

            modules = {}
            for L in layers:
                prefix = f"blocks.{L}.mlp."
                sd = {k[len(prefix):]: f.get_tensor(k) for k in keys if k.startswith(prefix)}
                moe = H3MoEMLP(hidden, shared_w, private_w, _Ops, dtype=dm.dtype, device="cpu")
                missing, unexpected = moe.load_state_dict(sd, strict=False)
                missing = [k for k in missing if not k.endswith(".bias")]
                if missing or unexpected:
                    raise RuntimeError(f"block {L}: missing {missing[:4]} unexpected {unexpected[:4]}")
                for mod in moe.modules():
                    if hasattr(mod, "comfy_cast_weights"):
                        mod.comfy_cast_weights = True  # weights live on CPU and are cast to the GPU per use
                moe.eval()
                moe.layer_id = L
                modules[L] = moe
            _CACHE[path] = modules
            print(f"[H3 MoE] loaded experts for {len(modules)} blocks from {experts_file}")
        else:
            print("[H3 MoE] reusing experts already in memory")

        for L, moe in modules.items():
            moe.log_routing = bool(log_routing) and L == first
            moe._announced = False
            m.add_object_patch(f"diffusion_model.blocks.{L}.mlp.forward", _redirect(moe))
        print(f"[H3 MoE] redirected forward() of {len(modules)} blocks")
        return (m,)


class H3MoEFreeCache:
    """Pass-through node: drops the cached experts from system RAM when it executes.
    Put it after sampling/decoding (chain any output through it) so it runs last."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"anything": ("*",)}}

    RETURN_TYPES = ("*",)
    FUNCTION = "free"
    CATEGORY = "H3 MoE"

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        return True

    def free(self, anything):
        import gc

        n = len(_CACHE)
        _CACHE.clear()
        gc.collect()
        print(f"[H3 MoE] released cached experts ({n} file(s)); they reload on the next H3 MoE Apply run")
        return (anything,)


NODE_CLASS_MAPPINGS = {"H3MoEApply": H3MoEApply, "H3MoEFreeCache": H3MoEFreeCache}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3MoEApply": "H3 MoE Apply (shared + 8 experts)",
    "H3MoEFreeCache": "H3 MoE Free Cache",
}
