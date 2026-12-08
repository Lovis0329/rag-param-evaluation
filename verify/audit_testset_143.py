# -*- coding: utf-8 -*-
"""对 143 题测试集做严格审计：结构、答案分布、重复、事实可回溯、要点可用性。"""
import os
import sys
import pandas as pd, re, itertools
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(BASE, 'data', 'ql07_testset_143.csv')
M = os.path.join(BASE, 'data', 'ql07_manual.md')
df = pd.read_csv(P, encoding='utf-8-sig')
man = ''.join(open(M, encoding='utf-8').read().split())
errors = []

print('题数 %d，列 %s' % (len(df), list(df.columns)))
print('qid 1..143 连续:', list(df.qid) == list(range(1, 144)))
print('题型:', dict(Counter(df.type)))
print('难度:', dict(Counter(df.difficulty)))
print('来源:', dict(Counter(df.source)))
print('hop:', dict(Counter(df.hop)))
print('章:', dict(Counter(df.chapter)))

# 1 单选答案字母分布
ch = df[df.type == 'single_choice']
print('\n[1] 单选答案分布:', dict(Counter(ch.ground_truth)))
print('    最集中字母占比 %.1f%%（25%% 为完全均衡）' % (100.0 * max(Counter(ch.ground_truth).values()) / len(ch)))

# 2 选项格式
bad_opt = []
for _, r in ch.iterrows():
    got = re.findall(r'(?:^|\s)([A-D])\.\s', r.question)
    if got != ['A', 'B', 'C', 'D']:
        bad_opt.append((r.qid, got))
print('\n[2] 四选项不完整:', bad_opt if bad_opt else '无')
if bad_opt:
    errors.append('四选项不完整: %s' % bad_opt)

# 3 近重复
def grams(t, n=3):
    t = ''.join(t.split())
    return set(t[i:i + n] for i in range(len(t) - n + 1))
stems = {r.qid: grams(re.split(r'\sA\.\s', r.question)[0]) for _, r in df.iterrows()}
pairs = []
for a, b in itertools.combinations(stems, 2):
    j = len(stems[a] & stems[b]) / max(len(stems[a] | stems[b]), 1)
    if j >= 0.45:
        pairs.append((round(j, 2), a, b))
pairs.sort(reverse=True)
print('\n[3] 题干 3-gram Jaccard >= 0.45 的疑似重复对:', pairs[:12] if pairs else '无')

# 4 金标数值/编号是否能在手册检索到
miss = []
for _, r in df.iterrows():
    gt = str(r.ground_truth)
    for t in set(re.findall(r'\d+(?:\.\d+)?', gt)):
        if t not in man:
            miss.append((r.qid, t))
print('\n[4] 金标数值未在手册出现:', miss if miss else '无')

# 5 简答要点
sa = df[df.type == 'short_answer']
print('\n[5] 简答 %d 题，ground_truth_points 非空 %d' % (len(sa), sa.ground_truth_points.notna().sum()))
cnt = Counter()
weak = []
for _, r in sa.iterrows():
    pts = str(r.ground_truth_points)
    n = len([x for x in pts.split('|') if x.strip()]) if pts != 'nan' else 0
    cnt[n] += 1
    if n <= 1:
        weak.append(r.qid)
print('    要点数分布:', dict(sorted(cnt.items())))
print('    要点 <=1 的题（难以按覆盖率判分）:', weak if weak else '无')
if weak:
    errors.append('要点 <=1 的简答题: %s' % weak)

# 6 section 标注是否真实存在于手册
heads = set(re.findall(r'###\s+([0-9.]+)', open(M, encoding='utf-8').read()))
bad_sec = []
for _, r in df.iterrows():
    for s in str(r.section).split('／'):
        m = re.match(r'([0-9.]+)', s.strip())
        if m and m.group(1) not in heads:
            bad_sec.append((r.qid, s))
print('\n[6] section 标注无对应小节:', bad_sec if bad_sec else '无')
if bad_sec:
    errors.append('section 标注无对应小节: %s' % bad_sec)

# 7 与早期 100 题版的对比（该文件未随仓库发布，缺失时跳过）
old_path = os.path.join(BASE, 'data', 'ql07_testset_100.csv')
if os.path.exists(old_path):
    old100 = pd.read_csv(old_path)
    o = {r.qid: r for _, r in old100.iterrows()}
    same = sum(1 for _, r in df.iterrows() if r.qid in o and r.question == o[r.qid].question)
    print('\n[7] 与 100 题版题干完全相同的行数:', same)
else:
    print('\n[7] 未找到 100 题版测试集，跳过跨版本对比')

print('\n错误 (%d):' % len(errors))
for e in errors:
    print('  -', e)
sys.exit(1 if errors else 0)
