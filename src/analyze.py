# -*- coding: utf-8 -*-
"""汇总 results/raw/result_<组>_143.csv -> 控制台表格 + results/summary_143.xlsx

用法:
    python src/analyze.py                 # 汇总所有已完成的组
    python src/analyze.py G0 D0 C         # 只汇总指定组
"""
import sys, os, glob, json
import pandas as pd

from grade143 import REFUSAL_PAT

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "results", "raw")
OUT = os.path.join(BASE, "results", "summary_143.xlsx")

GROUPS = ["G0", "C2", "D0", "C", "D", "S1", "S2", "A", "A6", "COPT", "S1T6", "BM25"]
REFUSAL = set([116, 117, 118, 119, 122, 123, 124, 125, 126, 127,
               130, 131, 132, 133, 134, 135, 136, 137, 138, 139])


def load(group):
    p = os.path.join(RAW, "result_%s_143.csv" % group)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, encoding="utf-8-sig")
    df = df[df["status"] == "ok"].copy()
    if df.empty:
        return None
    df["qid"] = df["qid"].astype(int)
    df["answer_correct"] = pd.to_numeric(df["answer_correct"], errors="coerce").fillna(0).astype(int)
    df["is_refusal"] = df["qid"].isin(REFUSAL).astype(int)
    # 人工仲裁（拒答题里“把相邻条款数字错算到被问对象上”这类自动判分不可靠的情况）
    ov = os.path.join(os.path.dirname(RAW), "manual_overrides_143.csv")
    if os.path.exists(ov):
        o = pd.read_csv(ov, encoding="utf-8-sig")
        o["qid"] = o["qid"].astype(int)
        for r in o[o["group"] == group].itertuples():
            m = df["qid"] == r.qid
            before = (int(df.loc[m, "answer_correct"].iloc[0]), int(df.loc[m, "hallucination"].iloc[0]))
            df.loc[m, "answer_correct"] = int(r.answer_correct)
            df.loc[m, "hallucination"] = int(r.hallucination)
            if before != (int(r.answer_correct), int(r.hallucination)):
                df.loc[m, "judge_method"] = "manual"
    return df


def acc(df):
    return 100.0 * df["answer_correct"].mean() if len(df) else float("nan")


def main():
    want = [g for g in sys.argv[1:] if g.upper() in GROUPS] or GROUPS
    want = [g.upper() for g in want]
    data, rows = {}, []
    for g in want:
        df = load(g)
        if df is None:
            continue
        data[g] = df
        ans = df[df.is_refusal == 0]
        ref = df[df.is_refusal == 1]
        # 过拒：手册有明文的问题，回答却说“未提及/未规定”，属漏答，单独统计
        over = ans["model_response"].astype(str).apply(lambda s: bool(REFUSAL_PAT.search(s)))
        rows.append({
            "组": g, "题数": len(df),
            "总正确率%": round(acc(df), 1),
            "单选%": round(acc(df[df.type == "single_choice"]), 1),
            "简答%": round(acc(df[df.type == "short_answer"]), 1),
            "可答题%": round(acc(ans), 1),
            "拒答题%": round(acc(ref), 1) if len(ref) else None,
            "幻觉率%": round(100.0 * ref["hallucination"].fillna(0).astype(float).mean(), 1) if len(ref) else None,
            "过拒率%": round(100.0 * over.mean(), 1) if len(ans) else None,
            "单跳%": round(acc(df[df.hop.astype(str) == "1"]), 1) if "hop" in df else None,
            "多跳%": round(acc(df[df.hop.astype(str) == "2"]), 1) if "hop" in df else None,
            "均耗时s": round(df["time_cost"].mean(), 2),
            "prompt_tokens峰值": int(df["prompt_tokens"].max()),
        })
    if not rows:
        print("没有可汇总的结果文件")
        return
    main_df = pd.DataFrame(rows)
    print(main_df.to_string(index=False))

    # 逐题矩阵
    mat = None
    for g, df in data.items():
        s = df.set_index("qid")["answer_correct"].rename(g)
        mat = s.to_frame() if mat is None else mat.join(s, how="outer")
    mat = mat.reset_index()

    # 错误清单
    errs = []
    for g, df in data.items():
        b = df[df.answer_correct == 0]
        for _, r in b.iterrows():
            errs.append({"组": g, "qid": r["qid"], "type": r["type"], "hop": r.get("hop"),
                         "judge_method": r.get("judge_method"), "coverage": round(float(r.get("coverage") or 0), 2),
                         "hallucination": r.get("hallucination"),
                         "question": str(r["question"])[:60],
                         "answer": str(r["model_response"])[:120]})
    err_df = pd.DataFrame(errs)

    # 分章节
    ch_rows = []
    for g, df in data.items():
        for ch, sub in df.groupby("chapter"):
            ch_rows.append({"组": g, "章节": ch, "题数": len(sub), "正确率%": round(acc(sub), 1)})
    ch_df = pd.DataFrame(ch_rows).pivot(index="章节", columns="组", values="正确率%").reset_index()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        main_df.to_excel(w, sheet_name="总体", index=False)
        mat.to_excel(w, sheet_name="逐题矩阵", index=False)
        err_df.to_excel(w, sheet_name="错误清单", index=False)
        ch_df.to_excel(w, sheet_name="分章节", index=False)
    print("\n已写出 %s（%d 组）" % (OUT, len(data)))


if __name__ == "__main__":
    main()
