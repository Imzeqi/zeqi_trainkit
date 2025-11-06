# scan_unblock_zone_identifier.py
# 功能：以脚本所在目录为根，递归查找并（可选）删除所有 NTFS 的 Zone.Identifier 附加数据流
# 用法：双击/IDE运行/命令行 `python scan_unblock_zone_identifier.py`

import os
from pathlib import Path
from typing import List, Tuple

STREAM_NAME = "Zone.Identifier"

def is_windows() -> bool:
    return os.name == "nt"

def stream_path(file_path: Path) -> str:
    # 在 Windows 上访问 ADS 的语法：<path>:<stream>
    return f"{str(file_path)}:{STREAM_NAME}"

def has_zone_identifier(file_path: Path) -> bool:
    """尝试打开 ADS 判断是否存在；不存在会抛 FileNotFoundError。"""
    try:
        with open(stream_path(file_path), "rb") as _:
            return True
    except FileNotFoundError:
        return False
    except OSError:
        # 非 NTFS / 权限问题等情况，当作不存在处理
        return False

def find_all_with_zone(root: Path) -> List[Path]:
    hits: List[Path] = []
    # 使用 scandir 提升性能
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            p = Path(entry.path)
                            if has_zone_identifier(p):
                                hits.append(p)
                    except PermissionError:
                        # 跳过无权限项
                        continue
        except (PermissionError, FileNotFoundError):
            continue
    return hits

def delete_zone_identifier(file_path: Path) -> Tuple[bool, str]:
    """删除 ADS；返回 (是否成功, 失败原因/空串)。"""
    sp = stream_path(file_path)
    try:
        os.remove(sp)  # 删除 ADS
        return True, ""
    except FileNotFoundError:
        return True, ""  # 已不存在
    except OSError as e:
        return False, str(e)

def main():
    if not is_windows():
        print("此脚本仅在 Windows/NTFS 上有效（需要支持备用数据流 ADS）。")
        return

    root = Path(__file__).resolve().parent
    print(f"[INFO] 扫描根目录：{root}")

    hits = find_all_with_zone(root)
    if not hits:
        print("[INFO] 未发现任何 :Zone.Identifier")
        return

    print("\n[FOUND] 发现以下文件带有 :Zone.Identifier：")
    for p in hits:
        # 打印为 相对路径:Zone.Identifier
        rel = p.relative_to(root)
        print(f"  {rel}:{STREAM_NAME}")

    print(f"\n[SUMMARY] 共 {len(hits)} 个文件包含 {STREAM_NAME}")
    choice = input("是否删除以上所有 :Zone.Identifier ? 输入 Y 后回车删除，N 后回车退出 [Y/N]: ").strip().lower()
    if choice != "y":
        print("已取消，不进行任何更改。")
        return

    ok, fail = 0, 0
    errors = []
    for p in hits:
        success, msg = delete_zone_identifier(p)
        if success:
            ok += 1
        else:
            fail += 1
            errors.append((p, msg))

    print(f"\n[DONE] 删除完成：成功 {ok} 个，失败 {fail} 个。")
    if errors:
        print("\n[FAILED LIST]")
        for p, msg in errors:
            try:
                rel = p.relative_to(root)
            except Exception:
                rel = p
            print(f"  {rel}:{STREAM_NAME} -> {msg}")

    print("\n提示：若以后想批量解除文件的来源标记，也可用 PowerShell：")
    print("  Unblock-File -Path <目录路径> -Recurse")
    print("或在组策略中启用：用户配置 → 管理模板 → Windows 组件 → 附件管理器 → “不保留文件附件的区域信息”")

if __name__ == "__main__":
    main()
