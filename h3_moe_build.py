"""
H3 MoE Build Experts  -  ComfyUI node.  Turns a dense MiniMax-H3 file (the base model or any finetune that
shares its architecture) plus the Agnes init.json and step-60 LoRA into an experts file for "H3 MoE Apply".

Optional: pick up to four extra LoRAs (for example an 8-step turbo LoRA). Their mlp.fc1/fc2 weights for the MoE
blocks are folded into the experts, because a normal LoRA cannot patch those layers once they are replaced.
The experts file then has that LoRA baked in at the chosen strength; keep loading the LoRA in the workflow as
usual, since its attention and other layers still apply. Use a different output name for each LoRA combination.

Put the Agnes init.json and step-60.safetensors in ComfyUI/models/h3_moe/. The experts file is written
there too (about 17 GB, int8 convrot). Takes a few minutes; progress shows in the node's bar and the
console. Needs comfy_kitchen when the base is a w3a8-w6a8 or INT4 convrot file (it is already part of a ComfyUI that runs them).
"""
import os

import folder_paths
import comfy.model_management as mm
import comfy.utils

from . import h3_moe_convert as conv

N_EXTRA = 4     # number of extra LoRA slots on the node


def _h3_files(ext, exclude=()):
    return [n for n in folder_paths.get_filename_list("h3_moe")
            if n.lower().endswith(ext) and not n.lower().endswith(".part")
            and not any(x in n.lower() for x in exclude)]


class H3MoEBuildExperts:
    @classmethod
    def INPUT_TYPES(cls):
        bases = folder_paths.get_filename_list("diffusion_models") or ["(no diffusion models found)"]
        inits = _h3_files(".json") or ["(put init.json in models/h3_moe)"]
        loras = _h3_files(".safetensors", exclude=("expert", "moe")) or ["(put step-60.safetensors in models/h3_moe)"]
        extra_choices = ["None"] + folder_paths.get_filename_list("loras")
        tip = ("Optional LoRA whose FFN (mlp.fc1/fc2) weights for the MoE blocks are baked into the experts. "
               "Still load it normally in your workflow for its other layers.")
        return {"required": {
            "base_model": (bases, {"tooltip": "Dense H3 file to cut the experts from: int8, w3a8/w4a8/w5a8/w6a8 convrot, INT4 convrot (convrot_w4a4) or unquantized bf16/fp16."}),
            "init_json": (inits, {"tooltip": "Agnes init.json (neuron indices of the shared / private experts)."}),
            "router_lora": (loras, {"tooltip": "Agnes step-60.safetensors (trained LoRA + router)."}),
            "output_name": ("STRING", {"default": "h3_moe_experts_int8.safetensors"}),
            "first_block": ("INT", {"default": 15, "min": 0, "max": 200}),
            "last_block": ("INT", {"default": 34, "min": 0, "max": 200}),
            "overwrite": ("BOOLEAN", {"default": False}),
        }, "optional": {
            **{key: val
               for i in range(1, N_EXTRA + 1)
               for key, val in ((f"extra_lora_{i}", (extra_choices, {"tooltip": tip})),
                                (f"extra_lora_strength_{i}",
                                 ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05})))},
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("experts_file",)
    FUNCTION = "build"
    OUTPUT_NODE = True
    CATEGORY = "H3 MoE"

    def build(self, base_model, init_json, router_lora, output_name, first_block, last_block, overwrite, **extra):
        base = folder_paths.get_full_path("diffusion_models", base_model)
        init = folder_paths.get_full_path("h3_moe", init_json)
        lora = folder_paths.get_full_path("h3_moe", router_lora)
        for label, pth in (("base_model", base), ("init_json", init), ("router_lora", lora)):
            if not pth or not os.path.isfile(pth):
                raise ValueError(f"{label}: file not found")
        extras = []
        for i in range(1, N_EXTRA + 1):
            nm = extra.get(f"extra_lora_{i}", "None")
            st = extra.get(f"extra_lora_strength_{i}", 1.0)
            if nm and nm != "None" and float(st) != 0.0:
                pth = folder_paths.get_full_path("loras", nm)
                if not pth or not os.path.isfile(pth):
                    raise ValueError(f"extra LoRA not found: {nm}")
                extras.append((pth, float(st)))
        if last_block < first_block:
            raise ValueError("last_block must be >= first_block")

        name = os.path.basename(output_name.strip()) or "h3_moe_experts_int8.safetensors"
        if not name.lower().endswith(".safetensors"):
            name += ".safetensors"
        if "expert" not in name.lower() and "moe" not in name.lower():
            name = "h3_moe_experts_" + name        # keeps it visible to H3 MoE Apply
        out = os.path.join(_h3_dir(), name)
        if os.path.exists(out) and not overwrite:
            print(f"[H3 MoE] {name} already exists; skipped (turn on overwrite to rebuild)")
            return {"ui": {"text": [f"{name} already exists - skipped"]}, "result": (name,)}

        mm.unload_all_models()      # free VRAM; the conversion needs a few GB on the GPU
        mm.soft_empty_cache()
        total = last_block - first_block + 1
        bar = comfy.utils.ProgressBar(total)

        def run(device):
            conv.build_experts(base, init, lora, out, first_block, last_block, device=device,
                               log=lambda m: print(f"[H3 MoE build] {m}"),
                               progress=lambda d, n: bar.update_absolute(d, n),
                               cancel=mm.throw_exception_if_processing_interrupted,
                               extra_loras=extras)

        try:
            run(str(mm.get_torch_device()))
        except conv.ConvertError as e:
            raise ValueError(str(e))
        except RuntimeError as e:      # CUDA out of memory -> retry once on the CPU (slower, no VRAM needed)
            if "out of memory" not in str(e).lower():
                raise
            print("[H3 MoE build] GPU out of memory; retrying on CPU")
            mm.soft_empty_cache()
            run("cpu")
        msg = f"wrote {name}; refresh the node list (R) to pick it in H3 MoE Apply"
        print(f"[H3 MoE build] {msg}")
        return {"ui": {"text": [msg]}, "result": (name,)}


def _h3_dir():
    return folder_paths.get_folder_paths("h3_moe")[0]


NODE_CLASS_MAPPINGS = {"H3MoEBuildExperts": H3MoEBuildExperts}
NODE_DISPLAY_NAME_MAPPINGS = {"H3MoEBuildExperts": "H3 MoE Build Experts (from your H3 model)"}
