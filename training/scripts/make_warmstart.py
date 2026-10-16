#!/usr/bin/env python3
"""Build an rsl_rl warm-start checkpoint for Isaac-Velocity-Rough-Spot-v0.

NVIDIA's shipped flat Spot policy (`spot_policy.pt`) is a TorchScript module, not an rsl_rl
checkpoint, but it turns out to hold exactly the rsl_rl actor parameter names and shapes:

    actor.0.weight (512, 48)   actor.2.weight (256, 512)
    actor.4.weight (128, 256)  actor.6.weight (12, 128)   (+ biases)

The rough env is blind, so its observation is the same 48-dim vector and the actor is the same
MLP [512, 256, 128] -> these load directly, no first-layer surgery, no zero-padding.

Rather than constructing an rsl_rl ActorCritic by hand (its 3.x constructor takes obs dicts and
would be easy to get subtly wrong), this takes a REAL checkpoint produced by a short run of the
target task and overwrites only the actor tensors in it. Structure and shapes are then correct by
construction. The critic keeps its fresh initialisation (there is nothing to warm-start it from --
a value function is reward-specific and our reward set is not the flat one) and so does the action
noise std.

Usage:
    /isaac-sim/python.sh make_warmstart.py <donor_ckpt.pt> <flat_jit_policy.pt> <out_ckpt.pt>
"""

import sys

import torch


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    donor_path, jit_path, out_path = sys.argv[1:4]

    donor = torch.load(donor_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in donor:
        print(f"[ERROR] {donor_path} has no 'model_state_dict' (keys: {list(donor)})")
        return 1
    model_sd = donor["model_state_dict"]

    flat_sd = torch.jit.load(jit_path, map_location="cpu").state_dict()

    copied, skipped = [], []
    for key, src in flat_sd.items():
        if key not in model_sd:
            skipped.append(f"{key} (absent in donor)")
            continue
        dst = model_sd[key]
        if tuple(dst.shape) != tuple(src.shape):
            skipped.append(f"{key} (shape {tuple(src.shape)} != {tuple(dst.shape)})")
            continue
        model_sd[key] = src.clone().to(dst.dtype)
        copied.append(key)

    if skipped:
        print("[WARN] not copied:")
        for s in skipped:
            print("   ", s)
    if not any(k.startswith("actor.") for k in copied):
        print("[ERROR] no actor weights were copied - refusing to write a useless warm start")
        return 1

    # Reset the run counter. The donor's optimizer_state_dict is deliberately KEPT: rsl_rl's
    # OnPolicyRunner.load() indexes loaded_dict["optimizer_state_dict"] unconditionally whenever the
    # state dict loads as a full resume, so removing it raises KeyError. Coming from a 1-iteration
    # donor its Adam moments are ~zero, which is what a fresh optimizer would give anyway.
    donor["model_state_dict"] = model_sd
    donor["iter"] = 0

    torch.save(donor, out_path)
    print(f"[OK] copied {len(copied)} tensors from the flat policy into {out_path}")
    for k in copied:
        print("    ", k, tuple(model_sd[k].shape))
    print("[OK] critic + action noise std left at their fresh initialisation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
