# -*- coding: utf-8 -*-
"""QL-07 143 题判分模块（唯一判分实现）

规则（对应 2026-12-05 确认的口径）：
1. 单选：先抽字母（答案:A / A. / 选 A / 单独字母）；无字母时用选项全文匹配兜底。
2. 简答：按 ground_truth_points 的要点覆盖率判分，覆盖率 >= 0.6 记对。
   - 语义重复的要点先聚类去重（q115 这类同义反复不会虚高覆盖率）。
   - 要点命中要求：数字/编号锚点全部命中，且 3-gram/2-gram 覆盖率 >= 0.40
     （见 point_hit 的 2026-12-05 修订说明）。
   - 题干范围小于金标范围的 5 道题走 point_scope.SCOPE 裁剪，逐条记录依据。
3. 拒答题（note 含“拒答”）：只要答出“手册无对应规定/未提及/未规定”即记对，
   不要求复述相邻条款；没有拒答表达 = 编造，记 0 并标记 hallucination=1。
"""
import re

from refusal_guard import GUARD
from point_scope import scope_points

_DASH = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212\u00a0"), "-")

REFUSAL_PAT = re.compile(
    r"手册(中)?(并)?(无|没有|未)(对应|相关|明确)?(规定|说明|提及|记载)"
    r"|未(见|作)?规定|未提及|没有(相关)?规定|无(相关|对应)规定|无法确定|超出(手册|文档)范围"
)

FACT_PAT = re.compile(r"\d+(?:\.\d+)?|[A-Z]{2,}-?\d{0,3}[A-Z0-9-]*")


def normalize(s):
    s = str(s).translate(_DASH).upper()
    s = re.sub(r"[\s\u3000]+", "", s)
    for a, b in (("，", ","), ("、", ","), ("；", ";"), ("：", ":"), ("（", "("), ("）", ")")):
        s = s.replace(a, b)
    return s


def grams(text, n=3):
    t = normalize(text)
    return {t[i:i + n] for i in range(max(len(t) - n + 1, 0))}


def parse_options(question):
    """把 '题干 A. xx B. yy C. zz D. ww' 拆成 {A:...,B:...}；不足四个返回空字典。"""
    opts = dict(re.findall(r"(?:^|\s)([A-D])\.\s(.*?)(?=\s[A-D]\.\s|$)", question))
    return opts if len(opts) == 4 else {}


def pick_letter(ans):
    a = str(ans).upper()
    for pat in (r"答案\s*[:：]\s*([ABCD])(?![A-Z0-9])",
                r"^\s*(?:选项)?\s*([ABCD])\s*(?:[\.、:：]|$)",
                r"(?:选|应选|正确选项(?:为|是))\s*([ABCD])(?![A-Z0-9])"):
        m = re.search(pat, a)
        if m:
            return m.group(1)
    # 仅当整段就是一个字母时才认，避免把“对应 B3-06”“A 类设备”里的编号抽成选项
    if re.fullmatch(r"[ABCD][。.\s]*", a.strip()):
        return a.strip()[0]
    return ""


def option_text_match(ans, opts):
    """无字母时按选项文本兜底：返回 (letter, score)。"""
    a = normalize(ans)
    best, bs = "", 0.0
    for k, v in opts.items():
        nv = normalize(v)
        if nv and nv in a:
            return k, 1.0
        g = grams(v, 4)
        if not g:
            continue
        cov = sum(1 for x in g if x in a) / float(len(g))
        if cov > bs:
            best, bs = k, cov
    return (best, bs) if bs >= 0.55 else ("", bs)


def grade_choice(ans, gold, question=""):
    g = (gold or "").strip().upper()[:1]
    if not g:
        return 0, 0.0, "empty_gold"
    got = pick_letter(ans)
    if got:
        return (1 if got == g else 0), (1.0 if got == g else 0.0), "letter"
    opts = parse_options(question)
    if opts:
        letter, score = option_text_match(ans, opts)
        if letter:
            return (1 if letter == g else 0), score, "option_text"
        return 0, score, "option_text_miss"
    return 0, 0.0, "no_letter"


def split_points(points_field):
    pts = [p.strip() for p in str(points_field or "").split("|") if p.strip()]
    return dedupe(pts)


def dedupe(pts, thr=0.6):
    """把语义重复的要点合并（保留信息量更大的一条）。"""
    kept = []
    for p in sorted(pts, key=len, reverse=True):
        gp = grams(p, 3)
        dup = False
        for k in kept:
            gk = grams(k, 3)
            if gp and gk and len(gp & gk) / float(len(gp | gk)) >= thr:
                dup = True
                break
        if not dup:
            kept.append(p)
    return kept


_ENUM_PAT = re.compile(r"(?<!\d)\d{1,2}[.、)](?=[\u4e00-\u9fa5])")


def _strip_enum(a):
    """去掉“1.”“1)”这类列表编号，防止序号被当成数字事实（q97 的“3.”被当成 3 日）。

    注意：传入的 a 已经过 normalize，“、”在那里会被转成“,”，所以“2、”这种顿号编号
    本规则并不处理。实测 12 组 × 143 行按“连顿号一起剥”重算，判分变化 0 行，故未改规则。
    """
    return _ENUM_PAT.sub("", a)


def _fact_in(fact, ans):
    """数字按位数边界匹配，避免“3 日”命中“30 分”；编号直接子串匹配。"""
    if fact.isdigit():
        return re.search(r"(?<!\d)" + fact + r"(?!\d)", ans) is not None
    return fact in ans


def point_hit(point, ans):
    """要点是否被答中（2026-12-05 修订版）。

    旧版要求要点整句近乎逐字复述（3-gram >= 0.55 且数字须在同窗口共现），
    对手册原句里带大量限定语的要点过严：q84 三个时点全答对仍判 0 分。
    新版改为“事实锚点必须齐全 + 允许换说法”：

    - 短要点（<=4 字）仍做子串匹配；
    - 要点内的数字/编号是判别性事实，必须全部出现在回答中（数字按位数边界匹配）；
    - 在锚点齐全的前提下，3-gram/2-gram 覆盖率 >= 0.40 即算答中。
      锚点不齐 → 直接判不中，防止“数字对了但结论错”。
    """
    p = normalize(point)
    a = _strip_enum(normalize(ans))
    if not p:
        return False, 0.0
    if len(p) <= 4:
        return (p in a), (1.0 if p in a else 0.0)

    facts = FACT_PAT.findall(point.upper())
    g3 = grams(point, 3)
    g2 = grams(point, 2)
    cov3 = sum(1 for x in g3 if x in a) / float(len(g3)) if g3 else 0.0
    cov2 = sum(1 for x in g2 if x in a) / float(len(g2)) if g2 else 0.0
    # 3-gram 严格、2-gram 容忍改写；取两者较优，避免“不高于”这类限定词省略就整点作废
    cov = max(cov3, cov2 * 0.9)

    if facts and not all(_fact_in(f, a) for f in facts):
        return False, cov * 0.5
    if cov < 0.40:
        return False, cov
    return True, cov


def _clauses(ans):
    """按句切开，剔除含拒答表述的句子，返回剩余文本。"""
    parts = re.split(r"[。；;\n]", str(ans))
    keep = [p for p in parts if p.strip() and not REFUSAL_PAT.search(p)]
    return "。".join(keep)


def grade_short(ans, points_field, note="", qid=None):
    """返回 (score, coverage, judge_method, hallucination)"""
    if "拒答" in str(note or ""):
        if not REFUSAL_PAT.search(str(ans)):
            return 0, 0.0, "refusal_missing", 1
        pat = GUARD.get(int(qid)) if qid is not None else None
        if pat and re.search(pat, _clauses(ans)):
            return 0, 0.0, "refusal_fabricated", 1
        return 1, 1.0, "refusal", 0
    pts = scope_points(qid, points_field, split_points)
    if not pts:
        return 0, 0.0, "no_points", 0
    hits, covs = 0, []
    for p in pts:
        h, c = point_hit(p, ans)
        hits += 1 if h else 0
        covs.append(c)
    cov = hits / float(len(pts))
    return (1 if cov >= 0.6 else 0), cov, "points", 0
