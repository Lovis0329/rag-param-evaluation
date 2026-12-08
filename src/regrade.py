# -*- coding: utf-8 -*-
"""用最新的 grade143 重新判分已有 CSV，不重跑模型。

用法: python src/regrade.py            # 重判 results/raw 下所有 result_*_143.csv
      python src/regrade.py C D0      # 只重判指定组
"""
import sys, os, glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grade143 as G

BASE = os.path.dirname(HERE)
RAW = os.path.join(BASE, "results", "raw")
TEST = os.path.join(BASE, "data", "ql07_testset_143.csv")


def main():
    t = pd.read_csv(TEST, encoding="utf-8-sig")
    meta = {int(r.qid): r for r in t.itertuples()}
    groups = [g.upper() for g in sys.argv[1:]] or None
    files = sorted(glob.glob(os.path.join(RAW, "result_*_143.csv")))
    for f in files:
        grp = os.path.basename(f)[len("result_"):-len("_143.csv")]
        if groups and grp not in groups:
            continue
        d = pd.read_csv(f, encoding="utf-8-sig")
        n = 0
        for i, row in d.iterrows():
            if str(row.get("status")) != "ok":
                continue
            m = meta.get(int(row["qid"]))
            if m is None:
                continue
            if str(row["type"]) == "single_choice":
                sc, cov, jm = G.grade_choice(row["model_response"], m.ground_truth, m.question)
                hal = 0
            else:
                sc, cov, jm, hal = G.grade_short(row["model_response"], m.ground_truth_points,
                                                 m.note, qid=int(row["qid"]))
            d.at[i, "answer_correct"] = sc
            d.at[i, "coverage"] = round(float(cov), 4)
            d.at[i, "judge_method"] = jm
            d.at[i, "hallucination"] = hal
            n += 1
        d.to_csv(f, index=False, encoding="utf-8-sig")
        print("%s 重判 %d 行 -> 正确率 %.1f%%" % (grp, n, 100.0 * d["answer_correct"].mean()))


if __name__ == "__main__":
    main()
