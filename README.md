# H3 MoE for ComfyUI

ComfyUI nodes to run the Agnes shared-expert + 8 routed experts variant of MiniMax-H3 FL2VA, and to build the experts file from your own compatible H3 model. Experimental community port; the MoE conversion, router and LoRA are by Agnes-AI, MiniMax-H3 is by MiniMax. Not affiliated with either. This repo contains code only, no model weights.

## What it does

Blocks 15-34 of MiniMax-H3 FL2VA have their feed-forward layers replaced by one shared expert (3,072 neurons, always on) plus one of eight private experts (6,144 neurons each), chosen per token by a learned router: `out = shared(x) + expert_e(x)`. Each token runs 9,216 of the dense layer's 14,336 neurons (64%).

## Nodes

- **H3 MoE Build Experts**: cuts the experts out of a dense H3 file and writes an experts file (about 17 GB, int8).
- **H3 MoE Apply (shared + 8 experts)**: routes blocks 15-34 of a loaded model through the experts. Place it right after the model loader.
- **H3 MoE Free Cache**: releases the experts from system RAM.

## Install

1. Clone into `ComfyUI/custom_nodes/`: `git clone https://github.com/Winnougan/ComfyUI-H3-MoE`
2. Put Agnes's `init.json` and `step-60.safetensors` in `ComfyUI/models/h3_moe/`.
3. Restart ComfyUI.

## Use

1. Add **H3 MoE Build Experts**, choose your base model, `init.json` and the LoRA, set an output name that identifies the base, and run it (a few minutes).
2. Press `R` to refresh the node list.
3. Load your base with Load Diffusion Model, add **H3 MoE Apply** after it, and select the experts file. Always pair an experts file with the exact base it was built from.
4. In the console you should see `[H3 MoE] block 15: MoE forward is running`.

## Supported bases

int8 (convrot or tensorwise), w3a8/w4a8/w5a8/w6a8 convrot, INT4 convrot, and bf16/fp16 H3 files with FL2VA layer sizes (hidden 5,376, FFN 14,336). fp8, mxfp8 and nvfp4 files are refused. Tested working on the FL2VA reference configuration; other models need a per-model test, because the router and LoRA were trained on the original FL2VA weights.

## Limitations

- LoRAs that patch the FFN of blocks 15-34 do not apply (you will see `lora key not loaded` warnings).
- About 17 GB of system RAM is held for the experts.
- Bypass other nodes that patch `mlp.forward`.

## Licenses

Code: MIT. The Agnes checkpoint, MiniMax-H3 and any finetune have their own licenses. MiniMax's license Q&A says the H3 open-weight license is currently limited to the EU, UK, South Korea and US; check the full terms before using or redistributing anything derived from the weights.
