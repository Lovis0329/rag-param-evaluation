# -*- coding: utf-8 -*-
"""顺序跑完全部 12 组（断点续跑，可随时中断）。

用法:
    python scripts/run_all.py              # 按默认顺序跑完 12 组
    python scripts/run_all.py D0 C S1      # 只跑指定组
    python scripts/run_all.py --list       # 只列组别与配置

中断后重新执行同一条命令即可：结果文件里 status=ok 的题会被跳过，
不会重复调用模型。也可以单独跑某组：python src/run_group.py D0
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import rag_core  # noqa: E402

# 由便宜到贵：先跑基线，便于中途就能看到对照
ORDER = ["G0", "C2", "D0", "C", "D", "S1", "S1T6", "S2", "A", "A6", "BM25", "COPT"]


def main():
    args = [a for a in sys.argv[1:]]
    if args and args[0] in ("--list", "-l"):
        print("可用组别（默认执行顺序）：")
        for g in ORDER:
            print("  %-5s %s" % (g, rag_core.GROUPS[g]["desc"]))
        return 0

    groups = [g.upper() for g in args] or ORDER
    unknown = [g for g in groups if g not in rag_core.GROUPS]
    if unknown:
        print("未知组别：%s（用 --list 查看）" % unknown)
        return 1

    t0 = time.time()
    finished = []
    try:
        for i, g in enumerate(groups, 1):
            print("\n" + "#" * 68)
            print("# [%d/%d] 开始 %s" % (i, len(groups), g))
            print("#" * 68)
            rag_core.run(g)
            finished.append(g)
    except KeyboardInterrupt:
        print("\n[中断] 已完成：%s" % ", ".join(finished) if finished else "\n[中断] 尚未完成任何组")
        print("[中断] 重新执行本命令即可从断点继续（status=ok 的题会跳过）")
        return 130

    print("\n" + "=" * 68)
    print("全部完成：%d 组，总耗时 %.1f 分钟" % (len(finished), (time.time() - t0) / 60))
    print("下一步：python src/analyze.py && python src/stats.py && python src/report_143.py")
    print("        python verify/verify_results_143.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())