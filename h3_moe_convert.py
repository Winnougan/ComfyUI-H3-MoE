#!/usr/bin/env python
"""
Convert the Agnes "E8T1-shared1" MiniMax-H3 MoE package into a ComfyUI-friendly
experts file, starting from a dense H3 checkpoint (any base: plain int8 convrot, or a mixed
asym_w4a8_int8 / w6a8_int8 convrot finetune such as the "w4w6int8" releases).

  v4: bases may be int8 (convrot or tensorwise), w3a8 / w4a8 / w5a8 / w6a8 convrot, convrot_w4a4 (INT4),
      or unquantized bf16/fp16/fp32. fp8, mxfp8, nvfp4, svdquant and awq bases are refused with an error.
  v2: the base may now be a w4a8/w6a8 convrot file. It is dequantized with comfy_kitchen's own
      dequantize_w4a8_int8_weight (the same code ComfyUI runs). The experts are always written as
      plain int8 convrot (format "int8_tensorwise"), whatever the base format. --blob-from is optional.
  v3: the work lives in build_experts(), shared with the ComfyUI "H3 MoE Build Experts" node.

What it does, per MoE block (15..34 by default)
  1. dequantizes the dense block's mlp.fc1 / mlp.fc2 (int8 + Hadamard "convrot", group 256),
     rotating back to the original basis,
  2. copies the neuron triplets listed in init.json:
        shared expert  : init[L]["shared_indices"]      (3072 neurons)
        private expert : init[L]["private_indices"][e]  (6144 neurons, e = 0..7)
     fc1 rows  = [gate rows ids ; up rows FFN+ids]   fc2 columns = ids
     (identical to shared_moe.py: torch.cat((fc1[ids], fc1[width + ids])), fc2[:, ids]),
  3. merges the trained rank-64 LoRA from step-60.safetensors (scale = alpha / r = 1.0),
  4. re-rotates and re-quantizes to int8 convrot, per-row scales (same format as the base file),
  5. copies the trained router  blocks.L.mlp.router.weight  [8, hidden]  (stored float32).

Output = ONE safetensors file containing only the MoE tensors:
  blocks.L.mlp.shared.fc1.{weight,weight_scale,comfy_quant}   fc2 likewise
  blocks.L.mlp.experts.E.fc1.{...}                            fc2 likewise
  blocks.L.mlp.router.weight
The base checkpoint is NOT modified. The file is written incrementally, so memory use stays small
(a few GB, on GPU if available) even though the result is roughly 17 GB.

Usage
  python h3_moe_convert.py --base minimax_h3_fl2va_pruned_int8_convrot.safetensors ^
        --init init.json --lora step-60.safetensors --out h3_moe_experts_int8.safetensors

  Quick trial on a single block (small output, fast):  add  --first 15 --last 15
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import time

DEFAULT_INT8_BLOB = b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'
ITEMSIZE = {"I8": 1, "U8": 1, "F32": 4}
GROUP = 256


# --------------------------------------------------------------------------------------
# Pure-python helpers (no torch needed)
# --------------------------------------------------------------------------------------
def block_plan(layer, hidden, shared_w, private_w, blob_len):
    """Ordered list of (name, dtype, shape) for one block. Data is written in exactly this order."""
    plan = []
    parts = [("shared", shared_w)] + [(f"experts.{e}", private_w) for e in range(8)]
    for part, width in parts:
        p = f"blocks.{layer}.mlp.{part}"
        plan += [
            (f"{p}.fc1.weight", "I8", (2 * width, hidden)),
            (f"{p}.fc1.weight_scale", "F32", (2 * width, 1)),
            (f"{p}.fc1.comfy_quant", "U8", (blob_len,)),
            (f"{p}.fc2.weight", "I8", (hidden, width)),
            (f"{p}.fc2.weight_scale", "F32", (hidden, 1)),
            (f"{p}.fc2.comfy_quant", "U8", (blob_len,)),
        ]
    plan.append((f"blocks.{layer}.mlp.router.weight", "F32", (8, hidden)))
    return plan


def build_header(plan, metadata):
    header, off = {}, 0
    for name, dt, shape in plan:
        n = ITEMSIZE[dt] * math.prod(shape)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)  # pad to 8-byte alignment
    return hb, off


# --------------------------------------------------------------------------------------
# Math (torch imported lazily so the helpers above stay importable without it)
# --------------------------------------------------------------------------------------
def hadamard(n, device):
    import torch
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
                      dtype=torch.float32, device=device)
    h, s = h4, 4
    while s < n:
        h = torch.kron(h, h4)
        s *= 4
    if s != n:
        raise ValueError(f"group size {n} is not a power of 4")
    return h / math.sqrt(n)  # symmetric and its own inverse


def rot(w, H):
    o, i = w.shape
    if i % GROUP:
        raise ValueError(f"input width {i} is not a multiple of {GROUP}")
    return (w.reshape(o, i // GROUP, GROUP) @ H.T).reshape(o, i)


def deq_unrot(q, scale, H):
    return rot(q.float() * scale.float(), H)


def quant_rot(w, H):
    import torch
    wr = rot(w, H)
    scale = (wr.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
    q = torch.round(wr / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.float()


def read_qinfo(base, name):
    """comfy_quant JSON of a layer, or {} for an unquantized (plain float) layer."""
    if name not in base.keys():
        return {}
    return json.loads(bytes(base.get_tensor(name).tolist()).decode())


def is_wxa8(qinfo):
    """w3a8 / w4a8 / w5a8 / w6a8 (asym or symmetric): one comfy_kitchen layout, bit depth set by the packed width."""
    return re.search(r"w[3-6]a8", qinfo.get("format", "")) is not None


def is_convrot_w4a4(qinfo):
    return qinfo.get("format", "").startswith("convrot_w4a4")


def is_plain_int8(qinfo):
    fmt = qinfo.get("format", "")
    return "int8" in fmt and not is_wxa8(qinfo) and not is_convrot_w4a4(qinfo)


SUPPORTED = ("unquantized float (bf16 / fp16 / fp32)", "int8 (tensorwise or convrot)",
             "w3a8 / w4a8 / w5a8 / w6a8 (convrot)", "convrot_w4a4 (INT4)")


def load_dense(base, k, dev, H):
    """Dense float32 weight [out, in] in the ORIGINAL basis for layer key k (e.g. blocks.15.mlp.fc1)."""
    import torch
    qinfo = read_qinfo(base, f"{k}.comfy_quant")
    fmt = qinfo.get("format", "")
    keys_here = {n[len(k) + 1:] for n in base.keys() if n.startswith(k + ".")}

    def need_convrot():
        if not qinfo.get("convrot") or qinfo.get("convrot_groupsize") != GROUP:
            raise ConvertError(f"{k}: expected convrot with group {GROUP}, got {qinfo}")

    def refuse_unknown(known):
        extra = keys_here - known
        if extra:
            raise ConvertError(f"{k}: unexpected tensors {sorted(extra)}; refusing to guess the format")

    if not qinfo:                                           # unquantized float weight
        w = base.get_tensor(f"{k}.weight")
        if not w.dtype.is_floating_point:
            raise ConvertError(f"{k}: no comfy_quant and weight dtype {w.dtype}; cannot interpret")
        if w.dtype.itemsize == 1:
            raise ConvertError(f"{k}: 8-bit float weight without comfy_quant metadata is not supported")
        return w.to(dev).float()

    if is_wxa8(qinfo):
        import comfy_kitchen as ck
        need_convrot()
        refuse_unknown({"weight", "weight_s_rel", "weight_s_channel", "weight_codebook",
                        "weight_correction", "comfy_quant"})

        def opt(name):
            return base.get_tensor(f"{k}.{name}").to(dev) if name in keys_here else None
        return ck.dequantize_w4a8_int8_weight(
            base.get_tensor(f"{k}.weight").to(dev), base.get_tensor(f"{k}.weight_s_rel").to(dev),
            base.get_tensor(f"{k}.weight_s_channel").to(dev), codebook=opt("weight_codebook"),
            correction=opt("weight_correction"), group_size=qinfo.get("group_size", 16),
            convrot_groupsize=GROUP, output_dtype=torch.float32).float()

    if is_convrot_w4a4(qinfo):
        import comfy_kitchen as ck
        from comfy_kitchen.backends.eager.svdquant import _INT4_GROUP_SIZE
        need_convrot()
        refuse_unknown({"weight", "weight_scale", "comfy_quant"})
        qg = qinfo.get("quant_group_size", qinfo.get("group_size", _INT4_GROUP_SIZE))
        return ck.dequantize_convrot_w4a4_weight(
            base.get_tensor(f"{k}.weight").to(dev), base.get_tensor(f"{k}.weight_scale").to(dev),
            convrot_groupsize=GROUP, quant_group_size=qg, output_dtype=torch.float32).float()

    if is_plain_int8(qinfo):
        refuse_unknown({"weight", "weight_scale", "comfy_quant"})
        q = base.get_tensor(f"{k}.weight").to(dev)
        sc = base.get_tensor(f"{k}.weight_scale").to(dev)
        if qinfo.get("convrot"):
            need_convrot()
            return deq_unrot(q, sc, H)
        return q.float() * sc.float()                       # tensorwise or per-row scale, no rotation

    raise ConvertError(f"{k}: unsupported quantization {qinfo}. Supported bases: " + "; ".join(SUPPORTED))


def to_bytes(t):
    return t.detach().cpu().contiguous().numpy().tobytes()




class ConvertError(RuntimeError):
    pass


class _PrefixedSafe:
    """Read-only view of a safetensors file whose keys all start with `prefix`
    (e.g. "model.diffusion_model."). Looks like a file with the prefix removed, so the rest of this
    module can keep using plain "blocks.N.mlp...." names."""

    def __init__(self, f, prefix):
        self._f, self._p = f, prefix
        self._keys = [k[len(prefix):] for k in f.keys() if k.startswith(prefix)]

    def keys(self):
        return self._keys

    def get_tensor(self, name):
        return self._f.get_tensor(self._p + name)

    def get_slice(self, name):
        return self._f.get_slice(self._p + name)


def open_base(path, first, log=print):
    """Open the dense H3 file. Works whether its keys are "blocks.15...." or carry a prefix such as
    "model.diffusion_model.blocks.15....". Raises ConvertError with a readable message otherwise."""
    from safetensors import safe_open

    f = safe_open(path, "pt", device="cpu")
    keys = list(f.keys())
    suffix = f"blocks.{first}.mlp.fc2.weight"
    prefixes = sorted({k[:-len(suffix)] for k in keys
                       if k.endswith(suffix) and (len(k) == len(suffix) or k[-len(suffix) - 1] == ".")})
    if not prefixes:
        sample = [k for k in keys if ".mlp." in k][:3] or keys[:3]
        raise ConvertError(
            f"This base model has no '{suffix}' tensor, with or without a prefix such as "
            f"'model.diffusion_model.'. Is it a MiniMax-H3 model with an FFN in block {first}? "
            f"Example keys in the file: {sample}")
    if len(prefixes) > 1:
        raise ConvertError(f"Found '{suffix}' under several prefixes {prefixes}; cannot tell which one to use.")
    prefix = prefixes[0]
    if prefix:
        log(f"base keys start with '{prefix}'; handled automatically")
        return _PrefixedSafe(f, prefix)
    return f


def build_experts(base_path, init_path, lora_path, out_path, first=15, last=34, lora_scale=1.0,
                  device=None, blob_from=None, force=False, log=print, progress=None, cancel=None):
    """Build the experts file. Used by both the command line and the ComfyUI "H3 MoE Build Experts" node.

    progress(done, total) is called after each block; cancel() may raise to abort (the partial file is removed).
    The output is written to out_path + ".part" and renamed only when complete.
    """
    import os
    import torch
    from safetensors import safe_open

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    layers = list(range(first, last + 1))
    log(f"device={dev}  blocks={layers[0]}..{layers[-1]}")

    base = open_base(base_path, first, log)
    lora = safe_open(lora_path, "pt", device="cpu")
    with open(init_path) as f:
        init = json.load(f)

    have = set(base.keys())
    absent = [L for L in layers if f"blocks.{L}.mlp.fc2.weight" not in have]
    if absent:
        raise ConvertError(f"The base model is missing the FFN of block(s) {absent[:6]}; "
                           f"expected every block from {layers[0]} to {layers[-1]}.")

    # ---- inspect the base ------------------------------------------------------------
    k0 = f"blocks.{layers[0]}.mlp"
    q1 = read_qinfo(base, f"{k0}.fc1.comfy_quant")
    q2 = read_qinfo(base, f"{k0}.fc2.comfy_quant")
    log(f"fc1 quant: {q1}")
    log(f"fc2 quant: {q2}")
    hidden = base.get_slice(f"{k0}.fc2.weight").get_shape()[0]      # packing only changes the columns
    ffn = base.get_slice(f"{k0}.fc1.weight").get_shape()[0] // 2    # fc1 rows = 2 * ffn
    plain_int8 = is_plain_int8(q2) and bool(q2.get("convrot")) and q2.get("convrot_groupsize") == GROUP
    log(f"base layer type: {q2.get('format') or 'unquantized float'}")
    if blob_from:
        bf = safe_open(blob_from, "pt", device="cpu")
        bk = next((n for n in (f"{k0}.fc2.comfy_quant", f"{k0}.shared.fc2.comfy_quant") if n in bf.keys()), None)
        if bk is None:
            raise ConvertError(f"blob_from has no comfy_quant for {k0}")
        blob = bf.get_tensor(bk)
    elif plain_int8:
        blob = base.get_tensor(f"{k0}.fc2.comfy_quant")          # same format as the base
    else:
        blob = torch.tensor(list(DEFAULT_INT8_BLOB), dtype=torch.uint8)
    binfo = json.loads(bytes(blob.tolist()).decode())
    log(f"output quant blob: {binfo}")
    if not (binfo.get("convrot") and binfo.get("convrot_groupsize") == GROUP and "int8" in binfo.get("format", "")
            and not is_wxa8(binfo)):
        raise ConvertError("the blob to write must be plain int8 + convrot(256)")
    blob_len = len(blob)
    spec0 = init[str(layers[0])]
    shared_w, private_w = len(spec0["shared_indices"]), len(spec0["private_indices"][0])
    log(f"hidden={hidden} ffn={ffn} shared={shared_w} private={private_w} (x8)")
    top = max(max(spec0["shared_indices"]), max(max(p) for p in spec0["private_indices"]))
    if top >= ffn:
        raise ConvertError(f"init.json refers to FFN neuron {top}, but this base's FFN is only {ffn} wide. "
                           f"The partition was made for a different layout (a pruned or resized model "
                           f"cannot use it).")

    H = hadamard(GROUP, dev)

    # ---- self-check against comfy_kitchen's own dequantizer (plain int8 base only) -----
    if plain_int8:
        q_t = base.get_tensor(f"{k0}.fc2.weight").to(dev)
        s_t = base.get_tensor(f"{k0}.fc2.weight_scale").to(dev)
        ours = deq_unrot(q_t, s_t, H)
        try:
            from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight as ck_deq
            ref = ck_deq(q_t, s_t, GROUP).float()
            err = ((ours - ref).abs().max() / ref.abs().max()).item()
            log(f"self-check vs comfy_kitchen dequantizer: max rel diff = {err:.2e}")
            if err > 1e-4 and not force:
                raise ConvertError("self-check FAILED: rotation convention differs (use force only if you know why)")
        except ImportError:
            log("self-check skipped (comfy_kitchen not importable from this Python)")
        del q_t, s_t, ours

    # ---- header ----------------------------------------------------------------------
    plan, per_block = [], []
    for L in layers:
        spec = init[str(L)]
        sw, pw = len(spec["shared_indices"]), len(spec["private_indices"][0])
        if (sw, pw) != (shared_w, private_w) or len(spec["private_indices"]) != 8:
            raise ConvertError(f"block {L}: init.json expert sizes differ from block {layers[0]}")
        bp = block_plan(L, hidden, sw, pw, blob_len)
        per_block.append(bp)
        plan += bp
    meta = {"h3_moe": "shared_e8t1", "layers": f"{layers[0]}-{layers[-1]}", "hidden": hidden,
            "shared_width": shared_w, "private_width": private_w, "num_experts": 8,
            "convrot_groupsize": GROUP, "lora_merged": "step-60", "lora_scale": lora_scale,
            "base_format": f"{q1.get('format') or 'float'}/{q2.get('format') or 'float'}",
            "base_file": base_path.replace("\\", "/").split("/")[-1]}
    hb, total = build_header(plan, meta)
    log(f"output size ~ {(total + len(hb)) / 1e9:.2f} GB")

    # ---- write (to a .part file, renamed at the end) -----------------------------------
    t0 = time.time()
    worst = 0.0
    tmp_path = out_path + ".part"
    ok = False
    try:
        with open(tmp_path, "wb") as out:
            out.write(struct.pack("<Q", len(hb)))
            out.write(hb)
            for n_done, (L, bp) in enumerate(zip(layers, per_block), 1):
                if cancel:
                    cancel()
                spec = init[str(L)]
                p = f"blocks.{L}.mlp"
                W1 = load_dense(base, f"{p}.fc1", dev, H)
                W2 = load_dense(base, f"{p}.fc2", dev, H)
                if not (torch.isfinite(W1).all() and torch.isfinite(W2).all()):
                    raise ConvertError(f"block {L}: dequantized weights contain NaN/inf; the base format was probably misread")
                items = [("shared", spec["shared_indices"])] + [(f"experts.{e}", spec["private_indices"][e]) for e in range(8)]
                produced = []
                for part, ids in items:
                    ids = torch.as_tensor(ids, dtype=torch.long, device=dev)
                    w1 = torch.cat((W1[ids], W1[ffn + ids]))
                    w2 = W2[:, ids]
                    lp = f"{p}.{part}"
                    for tag in ("fc1", "fc2"):
                        A = lora.get_tensor(f"{lp}.{tag}.lora_A.default.weight").to(dev).float()
                        B = lora.get_tensor(f"{lp}.{tag}.lora_B.default.weight").to(dev).float()
                        if tag == "fc1":
                            w1 = w1 + lora_scale * (B @ A)
                        else:
                            w2 = w2 + lora_scale * (B @ A)
                    for tag, w in (("fc1", w1), ("fc2", w2)):
                        q, s = quant_rot(w, H)
                        worst = max(worst, ((deq_unrot(q, s, H) - w).norm() / w.norm()).item())
                        produced += [(f"{lp}.{tag}.weight", q), (f"{lp}.{tag}.weight_scale", s), (f"{lp}.{tag}.comfy_quant", blob)]
                    del w1, w2
                produced.append((f"{p}.router.weight", lora.get_tensor(f"{p}.router.weight").float()))
                if [n for n, _ in produced] != [n for n, _, _ in bp]:
                    raise ConvertError("tensor order mismatch")
                for (n, t), (_, dt, shape) in zip(produced, bp):
                    if list(t.shape) != list(shape):
                        raise ConvertError(f"{n}: shape {list(t.shape)} != planned {list(shape)}")
                    out.write(to_bytes(t))
                del W1, W2, produced
                log(f"block {L:2d} done  ({time.time() - t0:6.1f}s)  worst requant rel err so far {worst:.4f}")
                if progress:
                    progress(n_done, len(layers))
        ok = True
    finally:
        if not ok and os.path.exists(tmp_path):
            os.remove(tmp_path)
    os.replace(tmp_path, out_path)
    log(f"wrote {out_path}")

    # ---- read the header back as a final sanity check ----------------------------------
    with open(out_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        back = json.loads(f.read(n))
    back.pop("__metadata__", None)
    log(f"verified header: {len(back)} tensors")
    return out_path


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="dense H3 .safetensors: int8, w3a8-w6a8 convrot, convrot_w4a4, or bf16/fp16")
    ap.add_argument("--init", required=True, help="Agnes init.json")
    ap.add_argument("--lora", required=True, help="Agnes step-60.safetensors")
    ap.add_argument("--out", required=True, help="output .safetensors (experts file)")
    ap.add_argument("--blob-from", default=None, help="optional: copy the int8 comfy_quant blob from this safetensors")
    ap.add_argument("--first", type=int, default=15)
    ap.add_argument("--last", type=int, default=34)
    ap.add_argument("--lora-scale", type=float, default=1.0, help="alpha / r  (64/64 = 1.0)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true", help="continue even if the self-check fails")
    a = ap.parse_args()
    try:
        build_experts(a.base, a.init, a.lora, a.out, a.first, a.last, a.lora_scale, a.device, a.blob_from, a.force)
    except ConvertError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
