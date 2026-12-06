"""Perturb future raw inputs and replay the two saved synthetic baselines."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "GMAW_Physics_Event_Research_Pack_v1" / "gmaw_phys_event_v1"
sys.path.insert(0, str(PACK))

from gmaw_phys.data import build_dataset
from gmaw_phys.models import build_model


def get_batch(root, cfg, sample_id=None):
    dataset = build_dataset(root, cfg, "val")
    idx = next(i for i, row in enumerate(dataset.records)
               if sample_id is None or row["sample_id"] == sample_id)
    return {k: v.unsqueeze(0) for k, v in dataset[idx].items()}, dataset.records[idx]


def invert_image(path):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"))
    Image.fromarray(255 - rgb).save(path)


def check(root, experiment, history_frames=None):
    checkpoint = torch.load(PACK / "results" / "demo_suite" / experiment / "seed_42" / "model.pt",
                            map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    trained_history = cfg["data"]["history_frames"]
    if history_frames is not None:
        cfg["data"]["history_frames"] = history_frames
    model = build_model(cfg).eval()
    model.load_state_dict(checkpoint["state_dict"])
    before, metadata = get_batch(root, cfg)
    sample_id = metadata["sample_id"]
    anchor = metadata["t_frame_s"]
    decision = metadata["t_decision_s"]
    signal_path = root / "SYNTH_06" / "signals.npz"
    with np.load(signal_path, allow_pickle=False) as arrays:
        signal = {key: arrays[key] for key in arrays.files}
    frames = pd.read_csv(root / "SYNTH_06" / "frames.csv")
    future = signal["t_s"] > anchor
    future_image = frames.loc[frames.t_s > anchor, "image_path"].iloc[0]
    current_image = frames.loc[frames.sample_id == sample_id, "image_path"].iloc[0]
    if not future.any():
        raise AssertionError("No future waveform to perturb")
    # Replay the same checkpoint and identical sample key after each mutation.
    with torch.inference_mode():
        base = model(before)["logits"]
        signal["current_a"][future] += 77.0
        signal["voltage_v"][future] += 9.0
        np.savez_compressed(signal_path, **signal)
        signal_only, _ = get_batch(root, cfg, sample_id)
        torch.testing.assert_close(model(signal_only)["logits"], base, rtol=0, atol=0)
        invert_image(root / future_image)
        signal_and_image, _ = get_batch(root, cfg, sample_id)
        for name in ("signal", "image", "condition"):
            torch.testing.assert_close(signal_and_image[name], before[name], rtol=0, atol=0)
        after = model(signal_and_image)["logits"]
        torch.testing.assert_close(after, base, rtol=0, atol=0)
        invert_image(root / current_image)
        control, _ = get_batch(root, cfg, sample_id)
        control_change = (model(control)["logits"] - base).abs().item()
        if control_change <= 0:
            raise AssertionError("Changing the current image did not change the baseline logit")
    return dict(experiment=experiment, sample_id=sample_id, frame_cutoff_s=anchor,
                trained_history_frames=trained_history, replay_history_frames=cfg["data"]["history_frames"],
                waveform_window_s=cfg["data"]["signal_window_s"],
                decision_s=decision, future_native_rows_changed=int(future.sum()),
                future_frame_path=future_image, logit_before=base.item(),
                logit_after=after.item(), current_image_control_abs_logit_change=control_change)


def main(output, history_frames=None):
    fixture = PACK / "dataset_demo"
    torch.set_num_threads(1)
    result = {"evidence": "synthetic_checkpoint_replay_only", "torch": str(torch.__version__), "checks": []}
    for experiment in ("B0_reference", "B1_history"):
        with TemporaryDirectory(dir=output.resolve().parent) as temporary:
            root = Path(temporary)
            shutil.copytree(fixture / "SYNTH_06", root / "SYNTH_06")
            manifest = pd.read_csv(fixture / "manifest.csv")
            manifest.loc[manifest.seam_id == "SYNTH_06"].to_csv(root / "manifest.csv", index=False)
            result["checks"].append(check(root, experiment, history_frames))
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history-frames", type=int)
    args = parser.parse_args()
    main(args.output, args.history_frames)
