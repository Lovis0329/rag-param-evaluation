# -*- coding: utf-8 -*-
"""从 results/raw 的逐题结果生成 README 用图表（深色技术风）。

所有数字均由 CSV 现算，不手工录入；置信区间与 McNemar 直接复用 src/stats.py，
保证图上的数字与 results/stats_143.xlsx 完全一致。

用法: python scripts/make_charts.py
输出: assets/fig1_accuracy_by_group.png   12 组准确率 + Wilson 95%CI
      assets/fig2_marginal_gains.png      每个单变量的边际收益与显著性
      assets/fig3_avg_latency.png         12 组平均单题耗时
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from stats import PAIRS, mcnemar_exact, wilson  # noqa: E402

RAW = os.path.join(ROOT, "results", "raw")
ASSETS = os.path.join(ROOT, "assets")
os.makedirs(ASSETS, exist_ok=True)

# ---------------------------- 视觉规范 ----------------------------
BG = "#0d1117"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GRID = "#30363d"
BLUE = "#58a6ff"
GREEN = "#3fb950"
RED = "#f85149"
YELLOW = "#d29922"
GREY = "#6e7681"
DIM = "#484f58"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": GRID,
})

# 组名 → 配置（与 src/rag_core.py 的 GROUPS 一致，仅作图注）
CFG = {
    "G0": "无检索",
    "C2": "定长1024 top1",
    "D0": "定长1024 top3",
    "C": "定长1024 top6",
    "D": "定长1024 top3 + 重排",
    "S1": "标题块512 top3",
    "S1T6": "标题块512 top6",
    "S2": "标题块整章 top3",
    "A": "标题块1024 top3",
    "A6": "标题块1024 top6",
    "BM25": "标题块1024 top3 + BM25",
    "COPT": "定长1024 top6 + 结构化prompt",
}


def head(ax, title, subtitle):
    """统一的双行标题：标题与副标题分两层放，避免任何叠加。"""
    ax.text(0, 1.075, title, transform=ax.transAxes, fontsize=15,
            color=TEXT, ha="left", va="bottom")
    ax.text(0, 1.018, subtitle, transform=ax.transAxes, fontsize=10,
            color=MUTED, ha="left", va="bottom")


def load_all():
    data = {}
    for f in sorted(os.listdir(RAW)):
        if not (f.startswith("result_") and f.endswith("_143.csv")):
            continue
        g = f[len("result_"):-len("_143.csv")]
        d = pd.read_csv(os.path.join(RAW, f), encoding="utf-8-sig")
        d = d[d.status.astype(str) == "ok"]
        if len(d) == 143:
            data[g] = d.set_index("qid")
    return data


def fmt_p(p):
    return "p<0.0001" if p < 0.0001 else "p=%.4f" % p


def fig_accuracy(data):
    rows = []
    for g, d in data.items():
        k, n = int(d.answer_correct.sum()), len(d)
        lo, hi = wilson(k, n)
        rows.append(dict(g=g, acc=100.0 * k / n, lo=lo, hi=hi))
    df = pd.DataFrame(rows).sort_values("acc", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.4, 6.4), dpi=200)
    ys = list(range(len(df)))
    best = df.loc[df.acc.idxmax()]
    best_g, best_acc = best.g, best.acc
    colors = [GREY if g == "G0" else (GREEN if g == best_g else BLUE) for g in df.g]
    ax.barh(ys, df.acc, height=0.62, color=colors, alpha=0.92, zorder=3)
    ax.errorbar(df.acc, ys, xerr=[df.acc - df.lo, df.hi - df.acc],
                fmt="none", ecolor=TEXT, elinewidth=1.1, capsize=3.2,
                alpha=0.75, zorder=4)

    base = float(df.loc[df.g == "G0", "acc"].iloc[0])
    ax.axvline(base, color=YELLOW, lw=1.2, ls=(0, (4, 3)), zorder=2, alpha=0.9)
    ax.text(base + 1.5, len(df) - 0.25, "无检索基线 %.1f%%" % base, color=YELLOW,
            fontsize=9, va="center")

    for y, r in df.iterrows():
        ax.text(r.hi + 1.8, y, "%.1f%%" % r.acc, va="center", ha="left",
                fontsize=10, color=TEXT)

    ax.set_yticks(ys)
    ax.set_yticklabels(["%s  %s" % (g, CFG.get(g, "")) for g in df.g], fontsize=9.5)
    ax.set_xlim(0, 110)
    ax.set_xlabel("答案正确率（143 题；误差线为 Wilson 95% 置信区间）", fontsize=10, labelpad=8)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    head(ax, "12 组单变量对照实验：答案正确率",
         "同一份 37.5 KB 手册 · 同一个 qwen3:8b · 同一套判分器 · 每组只改一个变量")
    s1_acc = float(data["S1"].answer_correct.mean()) * 100
    only_a = int(((data["S1"].answer_correct == 1) & (data["S1T6"].answer_correct == 0)).sum())
    only_b = int(((data["S1"].answer_correct == 0) & (data["S1T6"].answer_correct == 1)).sum())
    p_s1 = mcnemar_exact(only_a, only_b)
    sig_txt = "未达显著" if p_s1 >= 0.05 else "已达显著"
    fig.text(0.012, 0.016,
             "绿 = 最高分 %.1f%%（%s，与 S1 差 %+.1fpp，%s %s）　灰 = 无检索基线　数据源 results/raw/"
             % (best_acc, best_g, best_acc - s1_acc, fmt_p(p_s1), sig_txt),
             fontsize=8, color=MUTED)

    fig.tight_layout(rect=[0, 0.035, 1, 0.955])
    out = os.path.join(ASSETS, "fig1_accuracy_by_group.png")
    fig.savefig(out)
    plt.close(fig)
    print("图1 ->", out)


def fig_gains(data):
    rows = []
    for a, b, label in PAIRS:
        if a not in data or b not in data:
            continue
        x, y = data[a].answer_correct, data[b].answer_correct
        only_a = int(((x == 1) & (y == 0)).sum())
        only_b = int(((x == 0) & (y == 1)).sum())
        p = mcnemar_exact(only_a, only_b)
        rows.append(dict(label="%s → %s\n%s" % (a, b, label),
                         delta=100.0 * (y.mean() - x.mean()), p=p))
    df = pd.DataFrame(rows).sort_values("delta", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.8, 7.2), dpi=200)
    ys = list(range(len(df)))
    colors = [(GREEN if r.delta > 0 else RED) if r.p < 0.05 else DIM
              for _, r in df.iterrows()]
    ax.barh(ys, df.delta, height=0.58, color=colors, alpha=0.92, zorder=3)
    ax.axvline(0, color=TEXT, lw=1.0, zorder=4, alpha=0.55)

    for y, r in df.iterrows():
        # 正向标签放条形右端，负向标签放到 0 线右侧，避免压住左侧组名
        if r.delta >= 0:
            x, ha = r.delta + 1.2, "left"
        elif r.delta < 0:
            x, ha = 1.2, "left"
        sig = "显著" if r.p < 0.05 else "不显著"
        ax.text(x, y, "%+.1fpp   %s  %s" % (r.delta, fmt_p(r.p), sig),
                va="center", ha=ha, fontsize=9.2,
                color=TEXT if r.p < 0.05 else MUTED)

    ax.set_yticks(ys)
    ax.set_yticklabels(df.label, fontsize=8.8, linespacing=1.35)
    ax.set_xlim(-9.5, 89)
    ax.set_xlabel("正确率变化（百分点；同一批 143 题配对比较）", fontsize=10, labelpad=8)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    n_sig = int((df.p < 0.05).sum())
    head(ax, "每个变量的边际收益：%d 项对比里 %d 项达到显著" % (len(df), n_sig),
         "McNemar 精确检验，α=0.05，未做多重比较校正；未达显著的差异在本样本量下无法与噪声区分")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, RED, DIM)]
    ax.legend(handles, ["显著正向", "显著负向", "未达显著（p>0.05）"],
              loc="lower right", frameon=False, fontsize=9,
              labelcolor=TEXT, handlelength=1.2, borderpad=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = os.path.join(ASSETS, "fig2_marginal_gains.png")
    fig.savefig(out)
    plt.close(fig)
    print("图2 ->", out)


def fig_latency(data):
    rows = [dict(g=g, t=float(d.time_cost.mean())) for g, d in data.items()]
    df = pd.DataFrame(rows).sort_values("t", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.4, 6.4), dpi=200)
    ys = list(range(len(df)))
    colors = [RED if g == "D" else (GREY if g == "G0" else BLUE) for g in df.g]
    ax.barh(ys, df.t, height=0.62, color=colors, alpha=0.92, zorder=3)

    for y, r in df.iterrows():
        ax.text(r.t + 0.12, y, "%.2fs" % r.t, va="center", ha="left",
                fontsize=10, color=TEXT)

    ax.set_yticks(ys)
    ax.set_yticklabels(["%s  %s" % (g, CFG.get(g, "")) for g in df.g], fontsize=9.5)
    ax.set_xlim(0, 11.6)
    ax.set_xlabel("平均单题生成耗时（秒；本机 Ollama 实测，num_ctx=8192、temperature=0，仅用于组间相对比较）",
                  fontsize=10, labelpad=8)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    t0 = float(data["D0"].time_cost.mean())
    t1 = float(data["D"].time_cost.mean())
    d_acc = 100.0 * (data["D"].answer_correct.mean() - data["D0"].answer_correct.mean())
    head(ax, "代价并不总是换来效果：12 组平均单题生成耗时",
         f"D 组在 D0 上加 LLM 重排：每题多 {t1 - t0:.1f}s（{t0:.2f}s → {t1:.2f}s，另计 3 次重排），"
         f"差值主要来自模型重载，准确率 {d_acc:+.1f}pp")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = os.path.join(ASSETS, "fig3_avg_latency.png")
    fig.savefig(out)
    plt.close(fig)
    print("图3 ->", out)


if __name__ == "__main__":
    data = load_all()
    print("读到 %d 组完整结果" % len(data))
    fig_accuracy(data)
    fig_gains(data)
    fig_latency(data)
