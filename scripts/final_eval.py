import argparse
import os
import sys
import pathlib
import json
import torch
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from zerolora.lora import ClipLoRA, load_clip
from zerolora.probes import class_embeddings, load_probe, ZS_TEST
from zerolora.final_prompts import CIFAR100_TEMPLATES, FOOD101_TEMPLATES
from zerolora.frozen_eval import build_transform, load_task
from zerolora.prompts import prompts_for
import yaml

@torch.no_grad()
def evaluate(model, loader, class_text, device):
    correct = n = 0
    for x, y in loader:
        pred = model.logits(model.encode_image(x.to(device)), class_text).argmax(-1).cpu()
        correct += int((pred == y).sum())
        n += len(y)
    return correct / max(n, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/protocol_v1.yaml")
    ap.add_argument("--root", default="data")
    ap.add_argument("--adapter-path", required=True, help="Path to adapter.pt")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--task", default="dtd")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_y = yaml.safe_load(open(args.config))
    tf = build_transform(cfg_y["preprocessing"])

    print("Loading model...")
    clip, tok, _ = load_clip(cfg_y["base_model"]["hf_id"], cfg_y["base_model"].get("revision"), device)
    model = ClipLoRA(clip, rank=args.rank, alpha=args.alpha or 2*args.rank).to(device)
    
    print(f"Loading adapter from {args.adapter_path}...")
    st = torch.load(args.adapter_path, map_location=device)
    model.load_adapter_state(st)
    model.eval()

    # 1. Test Set (DTD)
    print(f"Evaluating {args.task} test set...")
    datasets, classnames, hashes, sizes = load_task(args.task, cfg_y, args.root, tf)
    mode = cfg_y["prompts"]["mode_primary"]
    task_ct = class_embeddings(model, tok, classnames, lambda c: prompts_for(args.task, c, mode), device)
    test_loader = DataLoader(datasets["test"], batch_size=256, num_workers=2)
    test_acc = evaluate(model, test_loader, task_ct, device)
    print(f"{args.task} Test Accuracy: {test_acc:.4f}")

    # 2. Locked ZS-Test Probes
    prompt_map = {"cifar100": CIFAR100_TEMPLATES, "food101": FOOD101_TEMPLATES}
    results = {"task_test_acc": test_acc, "zs_test": {}}
    
    for name in ZS_TEST:
        print(f"Evaluating locked probe: {name}...")
        p = load_probe(name, args.root, tf, max_images=0, unlock_test=True) 
        templates = prompt_map[name]
        ct = class_embeddings(model, tok, p["classnames"], lambda c: [t.format(c) for t in templates], device)
        loader = DataLoader(p["dataset"], batch_size=256, num_workers=2)
        acc = evaluate(model, loader, ct, device)
        results["zs_test"][name] = acc
        print(f"{name}: {acc:.4f}")

    print("\nFinal Results:", json.dumps(results, indent=2))

if __name__ == "__main__":
    main()