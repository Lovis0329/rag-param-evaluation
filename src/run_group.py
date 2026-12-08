# -*- coding: utf-8 -*-
"""统一入口：python src/run_group.py <组别> | --list

组别：G0 / C2 / D0 / C / COPT / D / S2 / A / A6 / S1 / S1T6 / BM25
环境变量 QIDS=1,21 可只跑指定题号（调试）。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rag_core  # noqa: E402


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("--list", "-l"):
        print("可用组别：")
        for k, v in rag_core.GROUPS.items():
            print("  %-5s %s" % (k, v["desc"]))
        return
    group = args[0]
    if group not in rag_core.GROUPS:
        print("未知组别：%s（用 --list 查看）" % group)
        sys.exit(1)
    rag_core.run(group)


if __name__ == "__main__":
    main()
