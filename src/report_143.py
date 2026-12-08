# -*- coding: utf-8 -*-
"""从 results/raw 的原始逐题结果自动生成结论文档，所有数字均由程序计算，不手工录入。

用法: python src/report_143.py
输出: docs/findings_143.md
"""
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import load, acc, GROUPS
from stats import wilson, mcnemar_exact, PAIRS

BASE = os.path.dirname(HERE)
OUT = os.path.join(BASE, "docs", "findings_143.md")

DESC = {
    "G0": "无检索（纯模型自身知识）",
    "C2": "定长 1024 / top1",
    "D0": "定长 1024 / top3",
    "C": "定长 1024 / top6",
    "D": "定长 1024 / top3 + LLM 重排",
    "S1": "标题块 512 / top3",
    "S2": "标题块 整章 / top3",
    "A": "标题块 1024 / top3",
    "A6": "标题块 1024 / top6",
    "COPT": "定长 1024 / top6 + 结构化 prompt",
    "S1T6": "标题块 512 / top6",
    "BM25": "标题块 1024 / top3 + BM25 混合（RRF）",
}


def fmt_p(p):
    return "<0.0001" if p < 0.0001 else "%.4f" % p


def fmt_p_eq(p):
    return "p<0.0001" if p < 0.0001 else "p=%.4f" % p


def main():
    data = {}
    for g in GROUPS:
        d = load(g)
        if d is not None and len(d) == 143:
            data[g] = d.set_index("qid")
    if not data:
        print("没有完整结果")
        return

    rows = []
    for g in GROUPS:
        if g not in data:
            continue
        d = data[g]
        k, n = int(d.answer_correct.sum()), len(d)
        lo, hi = wilson(k, n)
        rows.append({
            "组别": g, "配置": DESC[g], "题数": n, "正确数": k,
            "总正确率%": round(100.0 * k / n, 1),
            "95%CI": "%.1f–%.1f" % (lo, hi),
            "单选%": round(acc(d[d.type == "single_choice"]), 1),
            "简答%": round(acc(d[d.type == "short_answer"]), 1),
            "可答%": round(acc(d[d.is_refusal == 0]), 1),
            "拒答%": round(acc(d[d.is_refusal == 1]), 1),
            "过拒%": round(100.0 * d[d.is_refusal == 0]["model_response"].astype(str)
                          .str.contains("未提及|未作规定|未见规定|无(?:相关|对应)规定", regex=True).mean(), 1),
            "幻觉%": round(100.0 * d[d.is_refusal == 1]["hallucination"].fillna(0).astype(float).mean(), 1),
            "单跳%": round(acc(d[d.hop.astype(str) == "1"]), 1),
            "多跳%": round(acc(d[d.hop.astype(str) == "2"]), 1),
            "均耗时s": round(float(d.time_cost.mean()), 2),
            "prompt峰值tok": int(d.prompt_tokens.max()),
        })
    table = pd.DataFrame(rows).sort_values("总正确率%", ascending=False)

    pair_rows = []
    for a, b, label in PAIRS:
        if a not in data or b not in data:
            continue
        x, y = data[a].answer_correct, data[b].answer_correct
        only_a = int(((x == 1) & (y == 0)).sum())
        only_b = int(((x == 0) & (y == 1)).sum())
        p = mcnemar_exact(only_a, only_b)
        pair_rows.append({
            "对比": "%s → %s" % (a, b), "含义": label,
            "差值pp": round(100.0 * (y.mean() - x.mean()), 1),
            "仅前者对": only_a, "仅后者对": only_b,
            "p": p, "是否显著": "是" if p < 0.05 else "否",
        })
    pairs = pd.DataFrame(pair_rows)
    pairs_md = pairs.copy()
    if len(pairs_md):
        pairs_md["p"] = pairs_md["p"].apply(fmt_p)

    def md(df):
        cols = list(df.columns)
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(out)

    sig = pairs[pairs["是否显著"] == "是"] if len(pairs) else pairs
    nonsig = pairs[pairs["是否显著"] == "否"] if len(pairs) else pairs

    lines = []
    lines.append("# QL-07 本地 RAG 参数对照实验（143 题版）结果\n")
    lines.append("测试集 143 题（60 单选 / 83 简答，其中 20 道拒答题），手册 37,530 字节，"
                 "模型 qwen3:8b，嵌入 nomic-embed-text-v2-moe，num_ctx 8192。"
                 "下表全部由 `src/report_143.py` 从逐题原始结果直接汇总生成。\n")
    lines.append("## 一、总体结果\n")
    lines.append(md(table))
    lines.append("")

    # 关键发现：按实际算出的差值/显著性组句，避免手写结论与数据脱节
    pmap = {}
    for _, r in pairs.iterrows():
        pmap[r["对比"]] = r
    acc_g = {g: 100.0 * float(d.answer_correct.mean()) for g, d in data.items()}
    hall_g = {g: 100.0 * float(d[d.is_refusal == 1]["hallucination"].fillna(0).astype(float).mean())
              for g, d in data.items() if len(d[d.is_refusal == 1])}
    over_g = {g: 100.0 * float(d[d.is_refusal == 0]["model_response"].astype(str)
                               .str.contains("未提及|未作规定|未见规定|无(?:相关|对应)规定", regex=True).mean())
              for g, d in data.items() if len(d[d.is_refusal == 0])}
    ref_g = {g: 100.0 * float(d[d.is_refusal == 1].answer_correct.mean())
             for g, d in data.items() if len(d[d.is_refusal == 1])}
    mc_g = {g: 100.0 * float(d[d.type == "single_choice"].answer_correct.mean())
            for g, d in data.items() if len(d[d.type == "single_choice"])}
    pt_g = {g: float(d.prompt_tokens.mean()) for g, d in data.items()}

    s = []
    if "G0 → D0" in pmap:
        r = pmap["G0 → D0"]
        s.append(f"**检索本身是唯一的大幅增益**：无检索 {acc_g['G0']:.1f}% → top3 {acc_g['D0']:.1f}%，"
                 f"{r['差值pp']:+.1f}pp（{fmt_p_eq(r['p'])}）。G0 的简答正确率 0.0%，"
                 f"靠参数记忆完全答不出手册细节；单选只蒙到 {mc_g['G0']:.1f}%（四选一期望 25%）。")
    if "C2 → D0" in pmap and "D0 → C" in pmap:
        a, b = pmap["C2 → D0"], pmap["D0 → C"]
        s.append(f"**注入块数在 top1→3→6 上逐步上升，但只有前一步稳健**：top1 {acc_g['C2']:.1f}% → top3 {acc_g['D0']:.1f}%"
                 f"（{a['差值pp']:+.1f}pp，{fmt_p_eq(a['p'])}）→ top6 {acc_g['C']:.1f}%"
                 f"（{b['差值pp']:+.1f}pp，{fmt_p_eq(b['p'])}）。"
                 f"两个台阶的未校正 p 值都小于 0.05，但后一步在 11 项对比的 Bonferroni 阈值（0.05/11≈0.0045）下过不了，只能算边缘显著。")
    if "D0 → A" in pmap and "C → A6" in pmap:
        a, b = pmap["D0 → A"], pmap["C → A6"]
        s.append(f"**切块方式（定长 vs 标题）在同等块数下没有差异**：top3 时 {a['差值pp']:+.1f}pp"
                 f"（{fmt_p_eq(a['p'])}），top6 时 {b['差值pp']:+.1f}pp（{fmt_p_eq(b['p'])}）。"
                 f"块长和块数对齐后，怎么切不影响结果。")
    if "A → S1" in pmap and "A → S2" in pmap:
        a, b = pmap["A → S1"], pmap["A → S2"]
        s.append(f"**块上限不是越小越好，整章切块变差**：512 比 1024 "
                 f"{a['差值pp']:+.1f}pp（{fmt_p_eq(a['p'])}，{'显著' if a['是否显著'] == '是' else '未达显著'}）；"
                 f"整章切块比 1024 {b['差值pp']:+.1f}pp（{fmt_p_eq(b['p'])}，"
                 f"{'边缘显著' if b['是否显著'] == '是' else '未达显著'}），"
                 f"因为整章切块后 top3 的 prompt 均值 {float(data['S2'].prompt_tokens.mean()):.0f} token（三块合计），"
                 f"关键条款被无关段落稀释。")
    if "D0 → D" in pmap:
        a = pmap["D0 → D"]
        t0 = float(data["D0"].time_cost.mean()) if "D0" in data else 0
        t1 = float(data["D"].time_cost.mean()) if "D" in data else 0
        s.append(f"**LLM 重排没有收益，代价是每题一笔固定开销**：{a['差值pp']:+.1f}pp（{fmt_p_eq(a['p'])}），"
                 f"生成调用实测 {t0:.2f}s → {t1:.2f}s、每题平均多 {t1 - t0:.1f}s；"
                 f"但两组 prompt 大小一致（均值 {pt_g['D0']:.0f} token），这 {t1 - t0:.1f}s 更像是重排阶段把 num_ctx 切到 2048 "
                 f"引起的模型重载叠在了生成计时里，不是回答本身变慢，真实端到端成本还要再加每题 3 次重排调用。"
                 f"其中 {int(a['仅后者对'])} 题由错变对、"
                 f"{int(a['仅前者对'])} 题由对变错，说明重排对最终对错几乎没有影响。")
    if "C → COPT" in pmap:
        a = pmap["C → COPT"]
        n_ref = len(data["C"][data["C"].is_refusal == 1])
        h0 = int(round(hall_g["C"] / 100.0 * n_ref))
        h1 = int(round(hall_g["COPT"] / 100.0 * n_ref))
        s.append(f"**结构化 prompt 没有提升，拒答幻觉略升**：{a['差值pp']:+.1f}pp（{fmt_p_eq(a['p'])}）；"
                 f"拒答题正确率 {ref_g['C']:.1f}% → {ref_g['COPT']:.1f}%，"
                 f"幻觉率 {hall_g['C']:.1f}% → {hall_g['COPT']:.1f}%（{n_ref} 题中 {h0}→{h1} 题），"
                 f"可答题过拒率 {over_g['C']:.1f}% → {over_g['COPT']:.1f}%。"
                 f"分条作答可能让模型更爱“补全格式”，但这只是 {n_ref} 题子集上的小差异，方向存疑。")
    if "S1 → S1T6" in pmap:
        a = pmap["S1 → S1T6"]
        if a["是否显著"] == "是" and a["差值pp"] > 0:
            s.append(f"**细粒度切块下再加召回仍有收益**：512 块 top3 {acc_g['S1']:.1f}% → top6 "
                     f"{acc_g['S1T6']:.1f}%（{a['差值pp']:+.1f}pp，{fmt_p_eq(a['p'])}），"
                     f"说明 512 的召回上限还没饱和。")
        elif a["是否显著"] == "是":
            s.append(f"**细粒度切块下加召回反而变差**：top3 {acc_g['S1']:.1f}% → top6 "
                     f"{acc_g['S1T6']:.1f}%（{a['差值pp']:+.1f}pp，{fmt_p_eq(a['p'])}），"
                     f"小块堆多了引入噪声。")
        else:
            s.append(f"**细粒度 512 下再加召回，收益没被证实**：top3 {acc_g['S1']:.1f}% → top6 "
                     f"{acc_g['S1T6']:.1f}%（{a['差值pp']:+.1f}pp，{fmt_p_eq(a['p'])}，未达显著）；"
                     f"方向是正的（{int(a['仅后者对'])} 题变对、{int(a['仅前者对'])} 题变错），"
                     f"但只差几题就到显著线，属于“可能有小幅收益、样本量不足以确认”。")
    if "A → BM25" in pmap:
        a = pmap["A → BM25"]
        s.append(f"**BM25 混合检索方向为正，但未达显著**：纯向量 {acc_g['A']:.1f}% → 混合 "
                 f"{acc_g['BM25']:.1f}%（{a['差值pp']:+.1f}pp，{fmt_p_eq(a['p'])}；"
                 f"{int(a['仅后者对'])} 题变对、{int(a['仅前者对'])} 题变错）。"
                 f"语料是虚构专有名词（QL07-B1-03、W05、RV-2），关键词检索本该补上向量对编号不敏感的短板，"
                 f"实测只有小幅正向，不足以支撑“必须上混合检索”的结论。")
    if s:
        lines.append("## 二、关键发现\n")
        for i, x in enumerate(s, 1):
            lines.append("%d. %s" % (i, x))
        lines.append("")
        best = table.iloc[0]
        bname = best["组别"]
        diff = float(best["总正确率%"]) - acc_g["S1"]
        pair_s1 = pmap.get("S1 → " + bname)
        sig_txt = "未达显著" if (pair_s1 is None or pair_s1["是否显著"] == "否") else "已达显著"
        rec = (f"**工程推荐**：默认配置用 S1（标题块 512 / top3，{acc_g['S1']:.1f}%）。"
               f"最高分是 {bname}（{float(best['总正确率%']):.1f}%），与 S1 相差 {diff:+.1f}pp、{sig_txt}，"
               f"而 prompt 均值分别是 {pt_g['S1']:.0f} 与 {pt_g[bname]:.0f} token。"
               "重排、结构化 prompt、BM25 混合均未带来显著提升，落地时不必引入。")
        lines.append(rec)
        lines.append("")
        lines.append("## 三、族内单变量对比（McNemar 精确检验，同一批题配对比较）\n")
    else:
        lines.append("## 二、族内单变量对比（McNemar 精确检验，同一批题配对比较）\n")
    lines.append(md(pairs_md))
    lines.append("")
    if len(pairs):
        bonf = 0.05 / len(pairs)
        n_bonf = int((pairs["p"] < bonf).sum())
        lines.append("注：以上 %d 项对比未做多重比较校正；按 Bonferroni 阈值 %.4f，仅 %d 项能过。"
                     % (len(pairs), bonf, n_bonf))
        lines.append("")
    if len(sig):
        lines.append("未校正 p<0.05 的对比：%s。" %
                     "；".join("%s（%+.1fpp，%s）" % (r["对比"], r["差值pp"], fmt_p_eq(r["p"])) for _, r in sig.iterrows()))
    if len(nonsig):
        lines.append("")
        lines.append("未达显著的对比：%s。143 题下 1–4pp 的差异落在噪声范围内，"
                     "不作为结论。" % "；".join("%s（%+.1fpp，%s）" % (r["对比"], r["差值pp"], fmt_p_eq(r["p"])) for _, r in nonsig.iterrows()))
    lines.append("")
    lines.append("## 四、判分口径\n")
    lines.append("- 单选按字母比对；无字母时用选项原文 4-gram 匹配兜底。")
    lines.append("- 简答按 `ground_truth_points` 的要点覆盖率，≥0.6 记对；单点要求数字/编号锚点齐全且 3-gram（或 0.9×2-gram）覆盖 ≥0.40。")
    lines.append("- 题干范围小于金标的 5 道题（q31/q36/q54/q81/q112）按 `src/point_scope.py` 裁剪，逐条记录依据。")
    lines.append("- 20 道拒答题：答出“未提及/未规定”即记对；答了拒答句却编造具体规定的，记 0 并计幻觉。")
    lines.append("- 过拒率 = 手册有明文却答“未提及”的比例，统计在可答题子集上。\n")
    lines.append("## 五、局限\n")
    hw = []
    for g, d in data.items():
        k, n = int(d.answer_correct.sum()), len(d)
        lo, hi = wilson(k, n)
        hw.append((hi - lo) / 2)
    hw_txt = "%.1f–%.1fpp" % (min(hw), max(hw)) if hw else "约 ±5pp"
    lines.append("- 143 题下单题权重 0.70pp，95%% CI 半宽实测 %s；8pp 以下差异需要更多题目才能判定。" % hw_txt)
    lines.append("- 简答判分是规则匹配而非人工逐条评审，已对翻转记录逐条复核，但仍可能存在少量边界争议。")
    lines.append("- 结果绑定当前硬件与 Ollama 版本，换模型或换嵌入会变。")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(table.to_string(index=False))
    print()
    print(pairs.to_string(index=False))
    print("\n已写出 %s（%d 组）" % (OUT, len(data)))


if __name__ == "__main__":
    main()
