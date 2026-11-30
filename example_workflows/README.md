# Example workflows

| File | Purpose |
|---|---|
| `h3_moe_build_experts.json` | Builds an experts file from your H3 model with **H3 MoE Build Experts**. Run once per base model. |
| `h3_moe_apply.json` | Video generation with **H3 MoE Apply** placed after the model loader. |

## Usage

1. Install the node pack and put `init.json` and `step-60.safetensors` in `ComfyUI/models/h3_moe/`.
2. Load `h3_moe_build_experts.json`, choose your base model, `init.json` and the LoRA, and run it.
3. Press `R` to refresh, then load `h3_moe_apply.json` and select the experts file you built.
4. Pair each experts file with the base model it was built from.

To check the MoE path is active, look for `[H3 MoE] block 15: MoE forward is running` in the console.
