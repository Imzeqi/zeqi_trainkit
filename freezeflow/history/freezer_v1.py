"""layers_freezer.py
轻量级工具：按层级编号/名称通配冻结或解冻 PyTorch 模型参数。
三种模式：
1. freeze_spec 为通配串/列表 → 自动冻结
2. freeze_spec == -1            → 全解冻
3. freeze_spec 为 None          → 生成 layer_freeze_spec.json 交互编辑
层优先：子层覆盖父层，trainable 支持 true/false/null。根节点默认 true。
"""
from __future__ import annotations

import fnmatch, json, logging, os, sys, threading, time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch.nn as nn

__all__ = ["freeze_layers"]

# ---------------- index -----------------

def _build_layer_index(model: nn.Module) -> Dict[str, Tuple[str, nn.Module]]:
    index: Dict[str, Tuple[str, nn.Module]] = OrderedDict()
    def _rec(mod: nn.Module, num: str, name: str):
        index[num] = (name, mod)
        for i, (n, m) in enumerate(mod.named_children()):
            child_num = f"{num}.{i}" if num else str(i)
            child_name = f"{name}.{n}" if name else n
            _rec(m, child_num, child_name)
    _rec(model, "", "model")
    return index

# ---------------- json -----------------

def _export_json(index: Dict[str, Tuple[str, nn.Module]], p: Path):
    data = {k: {"name": v[0], "trainable": (True if k == "" else None)} for k, v in index.items()}
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def _load_json(p: Path) -> Dict[str, Optional[bool]]:
    return {k: v.get("trainable") for k, v in json.loads(p.read_text(encoding="utf-8")).items()}

# ---------------- spec parse -----------------

def _parse_freeze_spec(spec: Union[str, Sequence[str]], index: Dict[str, Tuple[str, nn.Module]]) -> List[str]:
    pats = [s.strip() for s in (spec if isinstance(spec, str) else spec)]
    res: List[str] = []
    for pat in pats:
        for idx, (fullname, _) in index.items():
            if fnmatch.fnmatch(idx, pat) or fnmatch.fnmatch(fullname, pat):
                res.append(idx)
    return sorted(set(res))

# ---------------- countdown -----------------

def _countdown(sec: int = 1) -> bool:
    cancel = {"c": False}
    def _wait():
        if sys.stdin.readline().strip().lower().startswith("c"): cancel["c"] = True
    threading.Thread(target=_wait, daemon=True).start()
    for i in range(sec, 0, -1):
        if cancel["c"]: break
        print(f"\r{i:2d}s 后继续，输入 c 回车取消…", end="", flush=True); time.sleep(1)
    print()
    return not cancel["c"]

# ---------------- main -----------------

def freeze_layers(
    model: nn.Module,
    freeze_spec: Union[None, str, Sequence[str], int] = None,
    json_path: Union[str, os.PathLike] = "layer_freeze_spec.json",
    countdown: int = 10,
    logger: Optional[logging.Logger] = None,
) -> None:
    log = logger or logging.getLogger(__name__)
    idx_map = _build_layer_index(model)

    if freeze_spec is None:
        fp = Path(json_path)
        if not fp.exists(): _export_json(idx_map, fp)
        print(f"编辑 {fp.resolve()} 后回车继续，q 回车退出…")
        if input().strip().lower().startswith("q"): sys.exit(0)
        explicit = _load_json(fp)
        depth = lambda s: 0 if s == "" else s.count(".") + 1
        eff: Dict[str, bool] = {}
        for k in sorted(idx_map, key=depth):
            parent = "" if k == "" else ".".join(k.split(".")[:-1])
            eff[k] = explicit.get(k, None) if explicit.get(k, None) is not None else eff.get(parent, True)
        to_freeze = [k for k, v in eff.items() if not v]
    elif str(freeze_spec).strip() == "-1":
        to_freeze = []
        log.info("全解冻")
    else:
        to_freeze = _parse_freeze_spec(freeze_spec, idx_map)

    frozen_params, frozen_names = 0, []
    for idx, (name, mod) in idx_map.items():
        ft = idx in to_freeze
        if ft: frozen_names.append(name)
        for p in mod.parameters(recurse=False):
            p.requires_grad = not ft
            if ft: frozen_params += p.numel()

    total = sum(p.numel() for p in model.parameters())
    trainable = total - frozen_params
    print(f"冻结 {len(to_freeze)} 层 / {frozen_params/1e6:.2f}M 参数，仍可训练 {trainable/1e6:.2f}M 参数")
    if frozen_names:
        print("冻结层:", ", ".join(frozen_names))
    log.info("; ".join([str(len(to_freeze)), "layers frozen"]))

    if countdown > 0 and not _countdown(countdown):
        print("取消，重新进入交互模式…"); freeze_layers(model, None, json_path, countdown, logger); return

    log.info("freeze_layers 完成")

# --------------- cli demo ---------------
if __name__ == "__main__":
    class D(nn.Module):
        def __init__(self):
            super().__init__(); self.a = nn.Linear(4,4); self.b = nn.Sequential(nn.Linear(4,4), nn.ReLU())
        def forward(self,x): return x
    logging.basicConfig(level=logging.INFO)
    freeze_layers(D(), None)
