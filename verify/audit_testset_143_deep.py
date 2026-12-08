# -*- coding: utf-8 -*-
"""143 题深度审计：要点完整性、拒答子集、答案键一致性启发式检查。"""
import os
import sys
import pandas as pd, re
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(BASE, 'data', 'ql07_testset_143.csv')
M = os.path.join(BASE, 'data', 'ql07_manual.md')
df = pd.read_csv(P, encoding='utf-8-sig')
man = ''.join(open(M, encoding='utf-8').read().split())

sa = df[df.type == 'short_answer'].copy()
sa['pts'] = sa.ground_truth_points.fillna('').astype(str).apply(
    lambda s: [x.strip() for x in s.split('|') if x.strip()])
print('简答要点数分布:', dict(sorted(Counter(len(p) for p in sa.pts).items())))
zero = list(sa[sa.pts.apply(len) == 0].qid)
print('要点数为 0 的题:', zero)
errors = ['简答要点数为 0: %s' % zero] if zero else []
print('平均要点长度(字): %.1f' % (sum(len(p) for ps in sa.pts for p in ps) / sum(len(p) for p in sa.pts)))

ref = sa[sa.note.fillna('').str.contains('拒答')]
print('\n拒答标记题数:', len(ref), 'qid:', list(ref.qid))
notref = [q for q in ref.qid if '手册无对应规定' not in ''.join(ref[ref.qid == q].pts.iloc[0])]
print('拒答题中金标未写“手册无对应规定”的:', notref)
print('拒答题平均要点数: %.2f' % (sum(len(p) for p in ref.pts) / len(ref)))
for _, r in ref.head(3).iterrows():
    print(' 示例 q%d 要点: %s' % (r.qid, ' / '.join(r.pts)))

# 拒答题的“干扰事实”：金标里出现的数字是否属于手册相邻条款（提示是否真的贴条款）
print('\n拒答题金标中的数字（应与手册相邻条款同源，用于判断是否“贴着条款问”）：')
for _, r in ref.iterrows():
    nums = set(re.findall(r'\d+(?:\.\d+)?', ' '.join(r.pts)))
    hit = [n for n in nums if n in man]
    print('  q%-4d 数字 %-22s 手册命中 %d/%d' % (r.qid, ','.join(sorted(nums)) or '-', len(hit), len(nums)))

# 单选答案键启发式：正确项的数字应尽量都能在手册找到
print('\n[启发式] 单选正确项含“手册中不存在的数字”的题：')
sus = []
for _, r in df[df.type == 'single_choice'].iterrows():
    q = r.question
    opts = dict(re.findall(r'(?:^|\s)([A-D])\.\s(.*?)(?=\s[A-D]\.\s|$)', q))
    cor = opts.get(r.ground_truth, '')
    miss = [n for n in set(re.findall(r'\d+(?:\.\d+)?', cor)) if n not in man]
    if miss:
        sus.append((r.qid, r.ground_truth, miss, cor[:40]))
for s in sus:
    print(' ', s)

# 每个选项的长度（检查“最长即答案”特征是否残留）
print('\n[检查] 正确项是否唯一最长：')
longest = 0
for _, r in df[df.type == 'single_choice'].iterrows():
    opts = dict(re.findall(r'(?:^|\s)([A-D])\.\s(.*?)(?=\s[A-D]\.\s|$)', r.question))
    if len(opts) != 4:
        continue
    lens = {k: len(v) for k, v in opts.items()}
    if max(lens, key=lens.get) == r.ground_truth and len(set(lens.values())) == 4:
        longest += 1
print(' 唯一最长项即答案的题数:', longest)

# 简答金标是否含“？”或明显未完成
print('\n[检查] 简答金标疑似残缺（含问号/以逗号结尾/少于 8 字）：')
bad = [r.qid for _, r in sa.iterrows() if ('？' in r.ground_truth) or r.ground_truth.strip().endswith('，') or len(r.ground_truth.strip()) < 8]
print(' ', bad if bad else '无')

print('\n错误 (%d):' % len(errors))
for e in errors:
    print('  -', e)
sys.exit(1 if errors else 0)
