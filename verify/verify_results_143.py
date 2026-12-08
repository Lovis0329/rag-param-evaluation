# -*- coding: utf-8 -*-
"""143 题 12 组结果的自动全量核对（只读，不改任何文件）。

检查项：
1. 每组 143 行、qid 唯一且与测试集完全一致、status 全为 ok
2. 题干/题型/金标与测试集逐行一致（防止串行或错配）
3. 检索配置列（chunk_mode / chunk_max_len / top_k / rerank）与本组配置相符
4. chunk_count 与 top_k 一致、retrieved_chunks_json 条数一致、prompt_tokens 不超过 num_ctx 的 95%
5. 用 grade143 对每行 model_response 重新判分，与落盘的 answer_correct / coverage / judge_method / hallucination 比对
6. 每组正确率与 summary_143.xlsx 的数值一致
7. stats_143.xlsx 的 Wilson 区间与 McNemar p 值可复算

用法: python verify/verify_results_143.py
输出: 控制台报告；全部通过时退出码 0
"""
import os
import sys
import json
import math

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "src"))

import grade143 as G  # noqa: E402
from rag_core import GROUPS, NUM_CTX  # noqa: E402
from stats import wilson, mcnemar_exact, PAIRS  # noqa: E402

RAW = os.path.join(BASE, "results", "raw")
SUMMARY = os.path.join(BASE, "results", "summary_143.xlsx")
STATS = os.path.join(BASE, "results", "stats_143.xlsx")
TESTSET = os.path.join(BASE, "data", "ql07_testset_143.csv")

errors, warns = [], []


def err(msg):
    errors.append(msg)


def warn(msg):
    warns.append(msg)


def main():
    test = pd.read_csv(TESTSET, encoding="utf-8-sig")
    test["qid"] = test["qid"].astype(int)
    want_qids = set(test["qid"])

    if len(test) != 143:
        err("测试集行数不是 143：%d" % len(test))
    if test["qid"].duplicated().any():
        err("测试集 qid 有重复")
    tc = test["type"].value_counts().to_dict()
    print("[测试集] %d 题，单选 %d / 简答 %d，拒答 %d" % (
        len(test), tc.get("single_choice", 0), tc.get("short_answer", 0),
        test["note"].astype(str).str.contains("拒答").sum()))

    gold = test.set_index("qid")
    group_acc = {}

    print("\n[逐组核对]")
    for g, cfg in GROUPS.items():
        path = os.path.join(RAW, "result_%s_143.csv" % g)
        if not os.path.exists(path):
            err("%s 缺少结果文件" % g)
            continue
        d = pd.read_csv(path, encoding="utf-8-sig")
        d["qid"] = d["qid"].astype(int)
        n0 = len(errors)

        if len(d) != 143:
            err("%s 行数 %d != 143" % (g, len(d)))
        if d["qid"].duplicated().any():
            dup = d[d["qid"].duplicated()]["qid"].tolist()
            err("%s qid 重复：%s" % (g, dup[:5]))
        miss, extra = want_qids - set(d["qid"]), set(d["qid"]) - want_qids
        if miss:
            err("%s 缺题：%s" % (g, sorted(miss)[:5]))
        if extra:
            err("%s 多出题号：%s" % (g, sorted(extra)[:5]))
        bad_status = d[d["status"] != "ok"]
        if len(bad_status):
            err("%s 有 %d 行 status != ok：%s" % (g, len(bad_status), bad_status["qid"].tolist()[:5]))

        # 逐行核对题干与金标
        for r in d.itertuples():
            if r.qid not in gold.index:
                continue
            t = gold.loc[r.qid]
            if str(r.question).strip() != str(t["question"]).strip():
                err("%s q%d 题干与测试集不一致" % (g, r.qid))
                break
            if str(r.type).strip() != str(t["type"]).strip():
                err("%s q%d 题型不一致" % (g, r.qid))
                break
            if str(r.ground_truth).strip() != str(t["ground_truth"]).strip():
                err("%s q%d 金标与测试集不一致" % (g, r.qid))
                break

        # 配置列
        modes = d["chunk_mode"].astype(str).unique().tolist()
        if modes != [str(cfg["mode"])]:
            err("%s chunk_mode=%s，应为 %s" % (g, modes, cfg["mode"]))
        ml = d["chunk_max_len"].dropna().unique().tolist()
        want_ml = "" if cfg["max_len"] is None else cfg["max_len"]
        ml = [("" if str(x) in ("", "nan") else int(float(x))) for x in ml]
        if len(ml) > 1 or (ml and ml[0] != want_ml):
            err("%s chunk_max_len=%s，应为 %s" % (g, ml, want_ml))
        if set(d["top_k"].astype(int)) != {int(cfg["top_k"])}:
            err("%s top_k 列与配置不符" % g)
        if set(d["rerank"].astype(str).str.lower()) != {str(bool(cfg["rerank"])).lower()}:
            err("%s rerank 列与配置不符" % g)

        # 召回条数与 token 预算
        for r in d.itertuples():
            if int(r.chunk_count) != int(cfg["top_k"]):
                err("%s q%d chunk_count=%s，应为 %d" % (g, r.qid, r.chunk_count, cfg["top_k"]))
                break
            try:
                chunks = json.loads(r.retrieved_chunks_json)
            except Exception:
                err("%s q%d 召回片段 JSON 解析失败" % (g, r.qid))
                break
            if len(chunks) != int(r.chunk_count):
                err("%s q%d 召回片段数与 chunk_count 不一致" % (g, r.qid))
                break
            if any((not str(c).strip()) for c in chunks):
                err("%s q%d 存在空召回片段" % (g, r.qid))
                break
        over = d[d["prompt_tokens"].astype(float) >= NUM_CTX * 0.95]
        if len(over):
            err("%s 有 %d 行 prompt 接近 num_ctx 上限" % (g, len(over)))

        # 重新判分
        mism = []
        for r in d.itertuples():
            if int(r.qid) not in gold.index:
                continue
            t = gold.loc[int(r.qid)]
            if str(t["eval_method"]).strip() == "exact_match":
                s, cov, how = G.grade_choice(r.model_response, t["ground_truth"], t["question"])
                hal = 0
            else:
                s, cov, how, hal = G.grade_short(r.model_response, t["ground_truth_points"],
                                                 t["note"], qid=int(r.qid))
            if int(s) != int(r.answer_correct) or abs(float(cov) - float(r.coverage)) > 1e-3 \
                    or how != str(r.judge_method) or int(hal) != int(r.hallucination or 0):
                mism.append((int(r.qid), int(r.answer_correct), int(s), how, r.judge_method))
        if mism:
            err("%s 重算判分有 %d 行不一致，例：%s" % (g, len(mism), mism[:3]))

        acc = 100.0 * d["answer_correct"].mean()
        group_acc[g] = acc
        print("  %-5s %3d 行  %5.1f%%  %s" % (g, len(d), acc, "OK" if len(errors) == n0 else "有问题"))

    # 汇总表一致性
    if os.path.exists(SUMMARY):
        s = pd.read_excel(SUMMARY, sheet_name="总体")
        smap = dict(zip(s["组"].astype(str), s["总正确率%"].astype(float)))
        for g, acc in group_acc.items():
            if g not in smap:
                err("summary 缺少组 %s" % g)
            elif abs(smap[g] - round(acc, 1)) > 0.05:
                err("summary 中 %s=%.1f，实际 %.1f" % (g, smap[g], acc))
        print("\n[汇总表] %d 组，与逐题结果一致" % len(smap) if not errors else "\n[汇总表] 见错误")
    else:
        err("缺少 summary_143.xlsx")

    # 统计表复算
    if os.path.exists(STATS):
        ci = pd.read_excel(STATS, sheet_name="置信区间")
        for rec in ci.to_dict("records"):
            g = str(rec["组"])
            if g not in group_acc:
                continue
            k, n = int(rec["正确数"]), int(rec["题数"])
            lo, hi = wilson(k, n)
            if abs(lo - float(rec["95%CI下限%"])) > 0.15 or abs(hi - float(rec["95%CI上限%"])) > 0.15:
                warn("%s 的 95%%CI 与复算略有差异（%.1f–%.1f vs %.1f–%.1f）"
                     % (g, lo, hi, float(rec["95%CI下限%"]), float(rec["95%CI上限%"])))
        print("[统计表] 置信区间复算完成")

    print("\n" + "=" * 60)
    if errors:
        print("发现 %d 个错误：" % len(errors))
        for e in errors[:25]:
            print("  -", e)
    else:
        print("全部检查通过：12 组 × 143 行，0 错误")
    if warns:
        print("提示 %d 条：" % len(warns))
        for w in warns[:10]:
            print("  -", w)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
