# -*- coding: utf-8 -*-
"""143 题结果的显著性检验与置信区间。

用法: python src/stats.py
输出: 控制台表 + results/stats_143.xlsx（置信区间、两两 McNemar、分层对比）
"""
import os, sys, math
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import load, acc, GROUPS

OUT = os.path.join(os.path.dirname(HERE), "results", "stats_143.xlsx")

# 事先声明的比较对（族内单变量）
PAIRS = [
    ("G0", "D0", "有无检索"),
    ("D0", "C", "top3 vs top6"),
    ("D0", "D", "无重排 vs 重排"),
    ("D0", "A", "定长 vs 标题切块(同 top3/1024)"),
    ("C", "A6", "定长 vs 标题切块(同 top6/1024)"),
    ("A", "S1", "块上限 1024 vs 512"),
    ("A", "S2", "块上限 1024 vs 整章"),
    ("C2", "D0", "top1 vs top3"),
    ("C", "COPT", "默认 prompt vs 结构化 prompt"),
    ("S1", "S1T6", "细粒度 512 下 top3 vs top6"),
    ("A", "BM25", "纯向量 vs BM25 混合（同切块/top3）"),
]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / float(n)
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)


def mcnemar_exact(b, c):
    """b/c 为两组的 0/1 不一致计数；返回双侧精确 p 值。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    return min(1.0, 2 * tail)


def main():
    data = {}
    for g in GROUPS:
        d = load(g)
        if d is not None and len(d) == 143:
            data[g] = d.set_index("qid")
    if not data:
        print("没有完整结果")
        return
    ci_rows = []
    for g, d in data.items():
        k, n = int(d.answer_correct.sum()), len(d)
        lo, hi = wilson(k, n)
        ci_rows.append({"组": g, "题数": n, "正确数": k, "正确率%": round(100.0 * k / n, 1),
                        "95%CI下限%": round(lo, 1), "95%CI上限%": round(hi, 1),
                        "半宽pp": round((hi - lo) / 2, 1)})
    ci = pd.DataFrame(ci_rows).sort_values("正确率%", ascending=False)
    print(ci.to_string(index=False))

    pair_rows = []
    for a, b, label in PAIRS:
        if a not in data or b not in data:
            continue
        x, y = data[a].answer_correct, data[b].answer_correct
        only_a = int(((x == 1) & (y == 0)).sum())
        only_b = int(((x == 0) & (y == 1)).sum())
        p = mcnemar_exact(only_a, only_b)
        pair_rows.append({"对比": "%s vs %s" % (a, b), "含义": label,
                          "仅前者对": only_a, "仅后者对": only_b,
                          "差值pp": round(100.0 * (y.mean() - x.mean()), 1),
                          "McNemar p": round(p, 4),
                          "显著(p<0.05)": "是" if p < 0.05 else "否"})
    pairs = pd.DataFrame(pair_rows)
    if len(pairs):
        print()
        print(pairs.to_string(index=False))

    # 分层：题型的组间一致性
    strat = []
    for g, d in data.items():
        for name, sub in (("单选", d[d.type == "single_choice"]),
                          ("简答", d[d.type == "short_answer"]),
                          ("可答", d[d.is_refusal == 0]),
                          ("拒答", d[d.is_refusal == 1]),
                          ("单跳", d[d.hop.astype(str) == "1"]),
                          ("多跳", d[d.hop.astype(str) == "2"])):
            if len(sub):
                strat.append({"组": g, "分层": name, "题数": len(sub),
                              "正确率%": round(acc(sub), 1)})
    st = pd.DataFrame(strat).pivot(index="分层", columns="组", values="正确率%").reset_index()

    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        ci.to_excel(w, sheet_name="置信区间", index=False)
        pairs.to_excel(w, sheet_name="两两McNemar", index=False)
        st.to_excel(w, sheet_name="分层正确率", index=False)
    print("\n已写出 %s" % OUT)


if __name__ == "__main__":
    main()
