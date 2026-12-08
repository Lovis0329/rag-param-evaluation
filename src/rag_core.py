# -*- coding: utf-8 -*-
"""
QL-07 自建 RAG 统一评测引擎
--------------------------------
所有实验组共用同一份代码，只靠 GROUPS 里的配置区分，避免各组代码漂移。

修复的两处硬伤：
1. 切块统一：mode="title"（按 ## 切、### 级合并）与 mode="fixed"（定长窗口）
   用同一个函数实现，A / S1 / S2 / C / C2 / D 全部走它。
2. 上下文预算：num_ctx 提到 8192，并把 Ollama 返回的 prompt_eval_count 写进 CSV，
   一旦接近窗口上限立刻打印告警（上次 C 组 6107 字撞穿 4096 就是这么崩的）。

运行：python src/run_group.py <组名>     # 组名见 python src/run_group.py --list，共 12 组
      python scripts/run_all.py         # 顺序跑完全部 12 组，支持断点续跑
"""
import csv
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np
import requests

# ============================ 全局固定项（全组锁死） ============================
OLLAMA_BASE = "http://127.0.0.1:11434"
EMBED_URL = OLLAMA_BASE + "/api/embed"
CHAT_URL = OLLAMA_BASE + "/api/chat"

MODEL_EMBED = "nomic-embed-text-v2-moe"
MODEL_LLM = "qwen3:8b"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, "results")
RAW_DIR = os.path.join(RESULT_DIR, "raw")
CACHE_DIR = os.path.join(RESULT_DIR, ".cache")
DATA_DIR = os.path.join(BASE_DIR, "data")

MANUAL_PATH = os.path.join(DATA_DIR, "ql07_manual.md")
TEST_CSV_PATH = os.path.join(DATA_DIR, "ql07_testset_143.csv")
PROMPT_STYLE = "default"   # COPT 组在 GROUPS 里覆盖为 structured

CONN_TIMEOUT = 15
EMBED_READ_TIMEOUT = 120
LLM_READ_TIMEOUT = 480
MAX_RETRY = 3
SLEEP_SEC = 0.5
WARMUP = True
LLM_KEEP_ALIVE = "30m"
EMBED_KEEP_ALIVE = "30m"
NUM_CTX = 8192          # 8G 显存可容纳；上一批用 4096 时 C 组全部被截断
NUM_PREDICT = 512
TEST_QIDS = [q.strip() for q in os.environ.get("QIDS", "").split(",") if q.strip()] or None  # 调试：QIDS=1,21
# =============================================================================

# ============================ 各组配置（唯一变量在这里） ============================
GROUPS = {
    # 无检索基线
    "G0": dict(mode="none", max_len=0, overlap=0, top_k=0, rerank=False, desc="无RAG基线"),
    # 固定窗口族：切块完全一致，只差 top_k / 重排
    "C":  dict(mode="fixed", max_len=1024, overlap=200, top_k=6, rerank=False, desc="定长1024 top6"),
    "C2": dict(mode="fixed", max_len=1024, overlap=200, top_k=1, rerank=False, desc="定长1024 top1"),
    "D0": dict(mode="fixed", max_len=1024, overlap=200, top_k=3, rerank=False, desc="定长1024 top3 不重排(D的同族基线)"),
    "D":  dict(mode="fixed", max_len=1024, overlap=200, top_k=3, rerank=True,  desc="定长1024 top3 LLM重排"),
    # 标题族：同一套标题切块，只差单块上限
    "S1": dict(mode="title", max_len=512,  overlap=0,   top_k=3, rerank=False, desc="标题块 上限512"),
    "S2": dict(mode="title", max_len=None, overlap=0,   top_k=3, rerank=False, desc="标题块 整章不合并"),
    "A":  dict(mode="title", max_len=1024, overlap=0,   top_k=3, rerank=False, desc="标题块 上限1024 top3"),
    "A6": dict(mode="title", max_len=1024, overlap=0,   top_k=6, rerank=False, desc="标题块 上限1024 top6"),
    # 进阶优化组（2026-12-06 追加，用于验证细粒度召回上限与混合检索）
    "S1T6": dict(mode="title", max_len=512, overlap=0, top_k=6, rerank=False,
                 desc="标题块 上限512 top6（细粒度下再堆召回）"),
    "BM25": dict(mode="title", max_len=1024, overlap=0, top_k=3, rerank=False, hybrid="bm25",
                 desc="标题块 上限1024 top3 + BM25混合(RRF)"),
    # 生成侧变量族：检索配置与 C 完全一致，只改 prompt
    "COPT": dict(mode="fixed", max_len=1024, overlap=200, top_k=6, rerank=False,
                 prompt="structured", desc="定长1024 top6 结构化prompt"),
}


# ---------------------------- 工具 ----------------------------
def resolve_file(path, patterns):
    if os.path.exists(path):
        return path
    for p in patterns:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[0]
    return None


# ---------------------------- 切块（统一实现） ----------------------------
def chunk_manual(text, mode="title", max_len=1024, overlap=200, skip_toc=True):
    """两种切块模式，同一入口。

    mode="title"：按 ## 二级标题切；单节超过 max_len 时用 ### 细分并合并到不超过 max_len；
                  max_len=None 表示不合并，整节一块。
    mode="fixed"：定长窗口滑动，overlap 控制重叠；会跨越标题边界（对照组用）。
    """
    text = text.replace("\r\n", "\n").replace("\u2011", "-")

    if mode == "fixed":
        chunks, start = [], 0
        step = max(1, max_len - overlap)
        while start < len(text):
            piece = text[start:start + max_len].strip()
            if len(piece) > 20 and not _is_toc(piece):
                chunks.append(piece)
            start += step
        return chunks

    # mode == "title"
    blocks, buf = [], []
    for line in text.split("\n"):
        if re.match(r"^##\s+", line):
            if buf:
                blocks.append("\n".join(buf))
            buf = [line]
        else:
            buf.append(line)
    if buf:
        blocks.append("\n".join(buf))

    chunks = []
    for b in blocks:
        b = b.strip()
        if not b or len(b) < 20:
            continue
        if skip_toc and _is_toc(b):
            continue
        if max_len is None or len(b) <= max_len:
            chunks.append(b)
            continue
        # 用 ### 细分后贪心合并
        cur = ""
        for seg in re.split(r"(?m)^(?=###\s)", b):
            if len(cur) + len(seg) <= max_len:
                cur += seg
            else:
                if cur.strip():
                    chunks.append(cur.strip())
                cur = seg
        if cur.strip():
            chunks.append(cur.strip())

    # 个别单节本身就超过上限（例如 700+ 字的小节），硬切成 max_len 窗口，保证“上限”名副其实
    if max_len:
        fixed = []
        for c in chunks:
            if len(c) <= max_len:
                fixed.append(c)
                continue
            start = 0
            while start < len(c):
                piece = c[start:start + max_len].strip()
                if len(piece) > 20:
                    fixed.append(piece)
                start += max(1, max_len - 100)
        chunks = fixed
    return [c for c in chunks if len(c) > 20]


def _is_toc(block):
    """目录块是关键词汤，任何问题都容易命中它，必须排除。"""
    head = block.split("\n")[0]
    return "目录" in head or "目录" in block[:40]


# ---------------------------- 嵌入 ----------------------------
def get_embedding(text):
    payload = {"model": MODEL_EMBED, "input": text, "keep_alive": EMBED_KEEP_ALIVE}
    for attempt in range(MAX_RETRY):
        try:
            r = requests.post(EMBED_URL, json=payload,
                              timeout=(CONN_TIMEOUT, EMBED_READ_TIMEOUT))
            r.raise_for_status()
            vec = r.json().get("embeddings")
            if not vec:
                raise ValueError("返回无 embeddings")
            return np.asarray(vec[0], dtype=np.float32)
        except requests.exceptions.ReadTimeout:
            print("    [embed] 第%d次 读取超时" % (attempt + 1))
        except Exception as e:
            print("    [embed] 第%d次 失败：%s" % (attempt + 1, e))
        time.sleep(2 ** attempt)
    return None


# ---------------------------- 索引（带缓存） ----------------------------
def build_index(manual_path, cfg):
    tag = "%s_%s" % (cfg["mode"], cfg["max_len"])
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, "vectors_%s.npz" % tag)
    text = open(manual_path, "r", encoding="utf-8").read()
    chunks = chunk_manual(text, mode=cfg["mode"], max_len=cfg["max_len"],
                          overlap=cfg.get("overlap", 0))
    if os.path.exists(cache):
        try:
            z = np.load(cache, allow_pickle=True)
            if list(z["chunks"]) == chunks:
                print("[索引] 命中缓存 %s（%d 块）" % (cache, len(chunks)))
                return chunks, z["mat"].astype(np.float32)
        except Exception:
            pass
    print("[索引] 建库中：%s，共 %d 块" % (tag, len(chunks)))
    mats = []
    for i, ck in enumerate(chunks):
        v = get_embedding(ck)
        if v is None:
            raise RuntimeError("第 %d 块嵌入失败" % i)
        mats.append(v)
        if (i + 1) % 10 == 0:
            print("    %d/%d" % (i + 1, len(chunks)))
    mat = np.vstack(mats)
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)
    np.savez(cache, chunks=np.array(chunks, dtype=object), mat=mat)
    print("[索引] 完成，已缓存 %s" % cache)
    return chunks, mat


# ---------------------------- 检索 ----------------------------
def retrieve(question, chunks, mat, top_k):
    q = get_embedding(question)
    if q is None:
        return [], []
    q = q / (np.linalg.norm(q) + 1e-9)
    sim = mat @ q
    idx = np.argsort(sim)[::-1][:top_k]
    return [chunks[i] for i in idx], [float(round(sim[i], 4)) for i in idx]


# ---------------------------- 混合检索（BM25 + 向量，RRF 融合） ----------------------------
# 说明：不引入 jieba / rank_bm25 等外部依赖。中文按“字二元组”切，英文/编号/数字按整串切，
# 这样 RV-2、W05、QL07-B1-03、0.11 这类关键标识能作为整体命中，正是向量检索最弱的地方。
def bm25_tokens(text):
    t = str(text).lower().replace("\u2011", "-")
    toks = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", t)
    for run in re.findall(r"[\u4e00-\u9fff]+", t):
        if len(run) == 1:
            toks.append(run)
        else:
            toks.extend(run[i:i + 2] for i in range(len(run) - 1))
    return toks


class BM25Index(object):
    """标准 BM25（k1=1.5, b=0.75），语料就是本组实际使用的块。"""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tokens = [bm25_tokens(d) for d in docs]
        self.N = len(self.tokens)
        self.avgdl = (sum(len(d) for d in self.tokens) / float(self.N)) if self.N else 0.0
        df = {}
        for d in self.tokens:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = []
        for d in self.tokens:
            cnt = {}
            for w in d:
                cnt[w] = cnt.get(w, 0) + 1
            self.tf.append(cnt)

    def scores(self, query):
        out = np.zeros(self.N, dtype=np.float32)
        for w in bm25_tokens(query):
            idf = self.idf.get(w)
            if not idf:
                continue
            for i in range(self.N):
                f = self.tf[i].get(w, 0)
                if not f:
                    continue
                dl = len(self.tokens[i])
                out[i] += idf * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0)))
        return out


def retrieve_hybrid(question, chunks, mat, top_k, bm25, rrf_k=60):
    """向量召回与 BM25 召回各自排名，用 RRF（倒数秩融合）合并后取前 top_k。

    返回的 similarity 仍是向量余弦相似度（便于和纯向量组对齐对比），
    是否被 BM25 改写排序不影响该列语义。
    """
    q = get_embedding(question)
    if q is None:
        return [], []
    q = q / (np.linalg.norm(q) + 1e-9)
    sim = mat @ q
    v_rank = np.argsort(sim)[::-1]
    b_rank = np.argsort(bm25.scores(question))[::-1]

    fused = {}
    for r, i in enumerate(v_rank):
        fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + r + 1)
    for r, i in enumerate(b_rank):
        fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + r + 1)
    order = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
    return [chunks[i] for i in order], [float(round(sim[i], 4)) for i in order]


def llm_rerank(question, candidates, top_k):
    """LLM 逐块打分重排（与上一批 D 组实现保持一致）。"""
    scored = []
    for ck in candidates:
        prompt = ("问题：%s\n参考片段：%s\n请判断该片段对回答问题的相关性，"
                  "只输出一个0-10的数字，不要其他内容。" % (question, ck[:300]))
        payload = {"model": MODEL_LLM,
                   "messages": [{"role": "user", "content": prompt}],
                   "stream": False, "think": False,
                   "options": {"temperature": 0, "num_predict": 16, "num_ctx": 2048}}
        try:
            r = requests.post(CHAT_URL, json=payload, timeout=(CONN_TIMEOUT, 120))
            txt = r.json()["message"]["content"]
            num = float(re.search(r"\d+(?:\.\d+)?", txt).group())
        except Exception:
            num = 0.0
        scored.append((num, ck))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


# ---------------------------- 生成 ----------------------------
def llm_generate(question, ctx_chunks, expect_answer=True, style="default", prompt_rule=""):
    """统一生成入口。

    prompt_rule 来自测试集每行（单选“只输出正确选项的字母”，简答“按要点分条作答…”），
    全组一致，避免不同题型共用一套输出格式。
    """
    rule = (prompt_rule or "").strip()
    rule_block = ("\n输出要求：%s" % rule) if rule else ""
    base = "只依据参考文档作答，禁止引入文档之外的知识；文档未提及时直接回答「文档未提及」，不得编造。"
    # 无检索基线（G0）不套“只依据参考文档”，否则模型会对所有题拒答，基线失真；
    # 同时也不加任何“不确定就说明”的提示，保持“纯凭模型自身知识作答”的原始基线
    base = base if ctx_chunks else ""

    if ctx_chunks and style == "structured":
        ctx = "\n\n".join("【参考片段%d】\n%s" % (i + 1, c) for i, c in enumerate(ctx_chunks))
        prompt = (
            "你是严格的文档问答助手。\n"
            "任务：基于下面的参考片段，准确、完整地回答问题。\n\n"
            "规则：\n"
            "1. 答案必须严格来自参考片段，不得编造，不得遗漏关键数字、时间、主体名称。\n"
            "2. 先给结论，再补细节；分点作答，条理清晰。\n"
            "3. 片段中没有相关信息时，直接回答「文档未提及」。\n"
            "4. 不输出思考过程，不写多余解释。\n"
            "%s\n\n%s\n\n【问题】\n%s\n" % (rule_block, ctx, question)
        )
    elif ctx_chunks:
        ctx = "\n\n====参考文档片段====\n\n".join(ctx_chunks)
        prompt = ("参考文档：\n%s\n\n问题：%s\n%s%s\n禁止输出思考过程，禁止解释。"
                  % (ctx, question, base, rule_block))
    else:
        prompt = ("%s\n%s%s\n禁止输出思考过程，禁止解释。"
                  % (question, base, rule_block))

    payload = {
        "model": MODEL_LLM,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "keep_alive": LLM_KEEP_ALIVE,
        "options": {"temperature": 0, "num_predict": NUM_PREDICT, "num_ctx": NUM_CTX},
    }
    t0 = time.time()
    for attempt in range(MAX_RETRY):
        try:
            r = requests.post(CHAT_URL, json=payload,
                              timeout=(CONN_TIMEOUT, LLM_READ_TIMEOUT))
            r.raise_for_status()
            data = r.json()
            ans = (data.get("message") or {}).get("content", "").strip()
            if not ans:
                raise ValueError("空回复")
            ptok = int(data.get("prompt_eval_count") or 0)
            if ptok >= NUM_CTX * 0.95:
                print("    [警告] prompt 已用 %d/%d tokens，接近窗口上限，可能被截断" % (ptok, NUM_CTX))
            return ans, round(time.time() - t0, 2), "ok", ptok, len(prompt)
        except requests.exceptions.ReadTimeout:
            print("    [gen] 第%d次 读取超时" % (attempt + 1))
        except Exception as e:
            print("    [gen] 第%d次 失败：%s" % (attempt + 1, e))
        time.sleep(2 ** attempt)
    return "[生成失败]", 999.0, "gen_timeout", 0, 0


# ---------------------------- 判分（统一走 grade143） ----------------------------
from grade143 import grade_choice, grade_short  # noqa: E402


def judge(ans, row, method):
    """返回 (score, coverage, judge_method, hallucination)。"""
    if method == "exact_match":
        s, cov, how = grade_choice(ans, row.get("ground_truth", ""), row.get("question", ""))
        return s, cov, how, 0
    s, cov, how, hal = grade_short(ans, row.get("ground_truth_points", ""), row.get("note", ""),
                                  qid=row.get("qid"))
    return s, cov, how, hal


# ---------------------------- 主流程 ----------------------------
FIELDS = ["qid", "type", "eval_method", "question", "ground_truth", "model_response",
          "retrieved_chunks_json", "chunk_count", "answer_correct", "coverage",
          "judge_method", "hallucination", "time_cost", "top_k", "rerank",
          "status", "similarity", "prompt_tokens", "prompt_chars",
          "chunk_mode", "chunk_max_len", "chapter", "section", "hop", "note"]


def run(group):
    cfg = GROUPS[group]
    os.makedirs(RAW_DIR, exist_ok=True)
    out_csv = os.path.join(RAW_DIR, "result_%s_143.csv" % group)
    print("=" * 68)
    print("[组别] %s = %s" % (group, cfg["desc"]))
    print("[输出] %s" % out_csv)

    manual = resolve_file(MANUAL_PATH, [os.path.join(DATA_DIR, "*manual*.md"),
                                       os.path.join(BASE_DIR, "*manual*.md")])
    qcsv = resolve_file(TEST_CSV_PATH, [os.path.join(DATA_DIR, "*testset_143.csv"),
                                       os.path.join(BASE_DIR, "*testset_143.csv")])
    if not manual or not qcsv:
        print("[错误] 找不到手册或测试集")
        print("       手册:", MANUAL_PATH)
        print("       测试集:", TEST_CSV_PATH)
        return

    if WARMUP:
        print("[warmup] 预热模型")
        get_embedding("预热")
        llm_generate("预热", [])
        print("[warmup] 完成，num_ctx=%d" % NUM_CTX)

    bm25 = None
    if cfg["mode"] == "none":
        chunks, mat = [], None
        print("[索引] 无检索基线，跳过建库")
    else:
        chunks, mat = build_index(manual, cfg)
        print("[索引] 块数=%d，平均块长=%.0f" % (len(chunks), np.mean([len(c) for c in chunks])))
        if cfg.get("hybrid") == "bm25":
            bm25 = BM25Index(chunks)
            print("[索引] BM25 词索引已构建（k1=1.5, b=0.75，语料 %d 块）" % len(chunks))

    rows = list(csv.DictReader(open(qcsv, "r", encoding="utf-8-sig")))
    done = set()
    if os.path.exists(out_csv):
        for rr in csv.DictReader(open(out_csv, "r", encoding="utf-8-sig")):
            if (rr.get("status") or "") == "ok":
                done.add(str(rr.get("qid")))
        print("[续跑] 已完成 %d 题" % len(done))

    todo = [r for r in rows
            if (not TEST_QIDS or str(r["qid"]).strip() in TEST_QIDS)
            and str(r["qid"]).strip() not in done]
    print("[任务] 待跑 %d 题" % len(todo))

    new_file = not os.path.exists(out_csv)
    fw = open(out_csv, "a", encoding="utf-8-sig", newline="")
    w = csv.DictWriter(fw, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    fw.flush()

    for i, r in enumerate(todo, 1):
        qid = str(r["qid"]).strip()
        q = (r.get("question") or "").strip()
        gold = (r.get("ground_truth") or "").strip()
        qtype = (r.get("type") or "").strip()
        method = (r.get("eval_method") or "").strip()
        rule = (r.get("prompt_rule") or "").strip()
        print("\n==== QID:%s | %s (%d/%d) ====" % (qid, qtype, i, len(todo)))

        if cfg["top_k"] > 0:
            if bm25 is not None:
                got, sims = retrieve_hybrid(q, chunks, mat, cfg["top_k"], bm25)
            else:
                got, sims = retrieve(q, chunks, mat, cfg["top_k"])
            if cfg["rerank"]:
                got = llm_rerank(q, got, cfg["top_k"])
            print("  召回 %d 块" % len(got))
        else:
            got, sims = [], []

        ans, cost, status, ptok, pchars = llm_generate(
            q, got, style=cfg.get("prompt", "default"), prompt_rule=rule)
        print("  %.2fs | prompt %d chars / %d tokens | %s" % (cost, pchars, ptok, status))
        print("  答：%s" % ans[:90].replace("\n", " "))

        score, cov, how, hal = 0, 0.0, "", 0
        if status == "ok":
            score, cov, how, hal = judge(ans, r, method)
            print("  判分：%d（%s，覆盖率 %.2f）" % (score, how, cov))

        w.writerow({
            "qid": qid, "type": qtype, "eval_method": method, "question": q,
            "ground_truth": gold, "model_response": ans[:1200],
            "retrieved_chunks_json": json.dumps(got, ensure_ascii=False),
            "chunk_count": len(got), "answer_correct": score,
            "coverage": round(cov, 4), "judge_method": how, "hallucination": hal,
            "time_cost": cost, "top_k": cfg["top_k"], "rerank": cfg["rerank"],
            "status": status, "similarity": json.dumps(sims),
            "prompt_tokens": ptok, "prompt_chars": pchars,
            "chunk_mode": cfg["mode"], "chunk_max_len": cfg["max_len"],
            "chapter": r.get("chapter", ""), "section": r.get("section", ""),
            "hop": r.get("hop", ""), "note": r.get("note", ""),
        })
        fw.flush()
        time.sleep(SLEEP_SEC)

    fw.close()

    # 汇总
    allrows = list(csv.DictReader(open(out_csv, "r", encoding="utf-8-sig")))
    ok = [x for x in allrows if x["status"] == "ok"]
    if ok:
        acc = sum(int(float(x["answer_correct"])) for x in ok)
        print("\n[完成] %s：%d/%d = %.1f%%" % (group, acc, len(ok), 100.0 * acc / len(ok)))
        mt = np.mean([float(x["time_cost"]) for x in ok])
        pt = [int(x["prompt_tokens"] or 0) for x in ok]
        print("[完成] 平均耗时 %.2fs，prompt tokens 均值 %d，最大 %d（num_ctx=%d）"
              % (mt, int(np.mean(pt)), max(pt), NUM_CTX))
        if max(pt) >= NUM_CTX * 0.95:
            print("[警告] 存在被截断的题目，结论不可用，先降块数或提高 num_ctx")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "C")

