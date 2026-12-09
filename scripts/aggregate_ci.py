import os
import json
import numpy as np
from scipy import stats
from collections import defaultdict

DRIVE_DIR = "/content/drive/MyDrive/zero-lora-phase5"
results = []

for folder in os.listdir(DRIVE_DIR):
    summary_path = os.path.join(DRIVE_DIR, folder, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, 'r') as f:
            results.append(json.load(f))

grouped = defaultdict(list)
for r in results:
    key = (r['config']['loss'], r['config']['lam'])
    grouped[key].append(r)

print(f"| Config | Task Gain (Mean ± 95% CI) | ZS Drop (Mean ± 95% CI) |")
print(f"|---|---|---|")

for (loss, lam), runs in sorted(grouped.items()):
    if len(runs) < 2: continue
    
    task_gains = np.array([r['delta_dev_task_acc'] * 100 for r in runs])
    zs_drops = np.array([r['delta_zs_mean'] * 100 for r in runs])
    
    # Calculate 95% CI using t-distribution
    def get_ci(data):
        n = len(data)
        mean = np.mean(data)
        sem = stats.sem(data)
        # 95% CI
        ci = sem * stats.t.ppf((1 + 0.95) / 2., n - 1)
        return mean, ci

    task_mean, task_ci = get_ci(task_gains)
    zs_mean, zs_ci = get_ci(zs_drops)
    
    print(f"| {loss} λ={lam:g} | +{task_mean:.2f} ± {task_ci:.2f} | {zs_mean:+.2f} ± {zs_ci:.2f} |")