# -*- coding: utf-8 -*-
"""143 题测试集校验脚本（只读，不改数据）。

替代丢失的 build_testset_143.py 中的断言部分：不重建题库，只校验现有 CSV 与手册是否一致。
校验项：
1. 结构：题数、qid 连续、题型/难度/来源分布、单选字母分布
2. 单选：四选项齐全、答案 A–D、正确项的每个数字都能在手册检索到
3. 简答：ground_truth_points 非空、要点数、拒答题首条含拒答表述
4. 事实支撑：每个要点在所属小节原文里的 3-gram 覆盖率，低于 0.5 的列为待人工确认
5. 重复：题干 3-gram Jaccard >= 0.45 的题对
运行：python verify_testset_143.py
"""
import csv
import itertools
import os
import re
import sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE, "data", "ql07_testset_143.csv")
MD_PATH = os.path.join(BASE, "data", "ql07_manual.md")

raw = open(MD_PATH, encoding="utf-8").read()
man = "".join(raw.split())

# 小节正文
secs, cur, ch = {}, None, ""
for line in raw.splitlines():
    if line.startswith("## "):
        ch, cur = line[3:].strip(), None
    elif line.startswith("### "):
        cur = line[4:].split(" ")[0]
        secs[cur] = []
    elif cur:
        secs[cur].append(line)
secs = {k: "".join("".join(v).split()) for k, v in secs.items()}

rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8-sig")))
errors, warns = [], []


def gram(t, n=3):
    t = "".join(str(t).split())
    return {t[i:i + n] for i in range(max(len(t) - n + 1, 0))}


print("题数:", len(rows))
print("qid 连续:", [int(r["qid"]) for r in rows] == list(range(1, len(rows) + 1)))
print("题型:", dict(Counter(r["type"] for r in rows)))
print("难度:", dict(Counter(r["difficulty"] for r in rows)))
print("来源:", dict(Counter(r["source"] for r in rows)))
print("hop:", dict(Counter(r["hop"] for r in rows)))

choice = [r for r in rows if r["type"] == "single_choice"]
print("单选答案分布:", dict(Counter(r["ground_truth"] for r in choice)))

for r in choice:
    opts = re.findall(r"(?:^|\s)([A-D])\.\s(.*?)(?=\s[A-D]\.\s|$)", r["question"])
    if [o[0] for o in opts] != ["A", "B", "C", "D"]:
        errors.append("q%s 选项不完整" % r["qid"])
        continue
    if r["ground_truth"] not in "ABCD":
        errors.append("q%s 答案非法 %s" % (r["qid"], r["ground_truth"]))
        continue
    cor = dict(opts)[r["ground_truth"]]
    for num in set(re.findall(r"\d+(?:\.\d+)?", cor)):
        if num not in man:
            warns.append("q%s 正确项数字 %s 未在手册出现（可能为派生值）" % (r["qid"], num))

pts_stat = Counter()
for r in rows:
    if r["type"] != "short_answer":
        continue
    pts = [p.strip() for p in (r["ground_truth_points"] or "").split("|") if p.strip()]
    pts_stat[len(pts)] += 1
    if not pts:
        errors.append("q%s 无要点" % r["qid"])
        continue
    if "拒答" in (r.get("note") or "") and not any("手册无对应规定" in p for p in pts):
        errors.append("q%s 拒答题未写拒答表述" % r["qid"])
    text = "".join(secs.get(s.split(" ")[0], "") for s in (r["section"] or "").split("／"))
    if not text:
        errors.append("q%s 找不到所属小节 %s" % (r["qid"], r["section"]))
        continue
    tg = gram(text, 3)
    tg2 = gram(text, 2)
    for p in pts:
        if "手册无对应规定" in p or "手册未规定" in p or "手册只规定" in p:
            continue          # 拒答题的“没有规定”类要点本来就不该在原文里
        gp, gp2 = gram(p, 3), gram(p, 2)
        if not gp:
            continue
        cov3 = len(gp & tg) / float(len(gp))
        cov2 = len(gp2 & tg2) / float(len(gp2)) if gp2 else 0.0
        cov = max(cov3, cov2 * 0.9)
        if cov < 0.5:
            warns.append("q%s 要点在原文覆盖仅 %.0f%%：%s" % (r["qid"], cov * 100, p[:26]))

print("简答要点数分布:", dict(sorted(pts_stat.items())))

dup = []
for a, b in itertools.combinations(rows, 2):
    ga = gram(re.split(r"\sA\.\s", a["question"])[0])
    gb = gram(re.split(r"\sA\.\s", b["question"])[0])
    if ga and gb:
        j = len(ga & gb) / float(len(ga | gb))
        if j >= 0.45:
            dup.append((round(j, 2), a["qid"], b["qid"]))
print("疑似重复题对:", dup if dup else "无")

print("\n错误 (%d):" % len(errors))
for e in errors:
    print("  -", e)
print("待人工确认 (%d):" % len(warns))
for w in warns[:40]:
    print("  -", w)

sys.exit(1 if errors else 0)
