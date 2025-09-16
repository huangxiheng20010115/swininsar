from __future__ import annotations

import os
import subprocess
from datetime import datetime


def run(cmd: list[str]) -> int:
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


def main() -> None:
    base_py = os.path.join(os.path.dirname(__file__), "main_refactored.py")

    # 统一实验基本参数（可按需修改）
    common = [
        base_py,
        "--mode", "both",
        "--nEpochs", "10",
        "--batchSize", "16",
        "--val_save_n", "3",
        "--eval_interval", "1",
        "--w_grad", "0.0",
        "--w_pseudo", "0.0",
        "--w_res", "0.0",
        "--w_spec", "0.0",
    ]

    # 四种像素损失
    variants = [
        ("charb", []),
        ("l1", ["--pix_loss_type", "l1"]),
        ("l2", ["--pix_loss_type", "l2"]),
        ("huber", ["--pix_loss_type", "huber", "--huber_delta", "0.01"]),
    ]

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    for name, extra in variants:
        alias = f"AblatePix_{name}_{ts}"
        cmd = ["python", *common, "--model_alias", alias]
        if extra:
            # 默认 charb 已是默认值，这里也可显式传入
            cmd.extend(extra)
        ret = run(cmd)
        if ret != 0:
            print(f"Variant {name} exited with code {ret}")


if __name__ == "__main__":
    main()



