#!/usr/bin/env python3
"""Build a compact .hep v3 context-to-hot-expert predictor file from embeddings, prompts, and LLAMA_EXPERT_TRACE files.

Each cluster entry pairs a training prompt's L2-normalized semantic embedding (from bge-small-zh-v1.5)
and an 8-dim L2-normalized lexical/script/code feature vector with the empirical per-physical-layer
expert routing histogram recorded via LLAMA_EXPERT_TRACE.
Version 3 also stores 48-logical-layer top-K Markov transition targets and quantized conditional
probabilities P(e_next | il, e_cur) so looped architectures preserve per-pass transitions.
"""
import argparse
import json
import math
import os
import struct
import sys


def extract_lex_features(text):
    """8-dim L2-normalized script/lexical/code feature vector (must match C++ extract_lex_features)."""
    n = 0
    cjk = alpha = digit = code = mathop = nl = upper = ws = 0
    for ch in text:
        cp = ord(ch)
        n += 1
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x3000 <= cp <= 0x303F) or (0xFF00 <= cp <= 0xFFEF):
            cjk += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            alpha += 1
            if "A" <= ch <= "Z":
                upper += 1
        elif "0" <= ch <= "9":
            digit += 1
        if ch in "{}()[];=<>_/*:":
            code += 1
        if ch in "+-*/^=%|&~":
            mathop += 1
        if ch in "\n\t":
            nl += 1
        if ch in " \n\t\r":
            ws += 1
    n = max(1, n)
    v = [
        cjk / n,
        alpha / n,
        digit / n,
        code / n,
        mathop / n,
        nl / n,
        upper / max(1, alpha),
        ws / n,
    ]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def load_trace(path, n_layers, n_logical, n_experts, trans_counts=None, loop_start=6, loop_end=17, loop_passes=3):
    """Parse LLAMA_EXPERT_TRACE binary int16 records [layer, n_tokens, n_used, ids...]."""
    counts = [[0.0] * n_experts for _ in range(n_layers)]
    core_len = loop_end - loop_start + 1
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    total = 0
    prev_il = -1
    prev_ids = None
    while off + 6 <= len(data):
        il, n_tok, n_used = struct.unpack_from("<hhh", data, off)
        off += 6
        n_ids = max(n_tok, 0) * max(n_used, 0)
        if off + 2 * n_ids > len(data):
            break
        ids = struct.unpack_from(f"<{n_ids}h", data, off)
        off += 2 * n_ids
        if il < 0 or il >= n_logical:
            continue
        if il < loop_start:
            phys = il
        elif il < loop_start + core_len * loop_passes:
            phys = loop_start + ((il - loop_start) % core_len)
        else:
            phys = il - core_len * (loop_passes - 1)
        if not (0 <= phys < n_layers):
            continue
        w = 2.0 if n_tok <= 4 else 1.0
        for e in ids:
            if 0 <= e < n_experts:
                counts[phys][e] += w
                total += 1
        # Accumulate logical-layer cross-layer Markov transitions for decode steps (il -> il+1)
        if trans_counts is not None and n_tok == 1 and prev_ids is not None and il == prev_il + 1:
            tc = trans_counts[prev_il]
            for ep in prev_ids:
                if 0 <= ep < n_experts:
                    row = tc[ep]
                    for en in ids:
                        if 0 <= en < n_experts:
                            row[en] += 1
        if n_tok == 1:
            prev_il = il
            prev_ids = ids
        else:
            prev_il = -1
            prev_ids = None
    s = sum(sum(row) for row in counts)
    if s > 0:
        for l in range(n_layers):
            for e in range(n_experts):
                counts[l][e] /= s
    return counts, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSON list of {name, emb, trace, [text|prompt_file]}")
    ap.add_argument("--prompts-dir", default="", help="Optional directory containing <name>.txt prompt files")
    ap.add_argument("--out", required=True, help="Output .hep v3 binary path")
    ap.add_argument("--n-layers", type=int, default=24)
    ap.add_argument("--n-logical-layers", type=int, default=48)
    ap.add_argument("--n-experts", type=int, default=128)
    ap.add_argument("--top-k-trans", type=int, default=8)
    ap.add_argument("--temp", type=float, default=6.0)
    ap.add_argument("--lex-temp", type=float, default=10.0)
    ap.add_argument("--prior-alpha", type=float, default=0.20)
    args = ap.parse_args()

    items = json.load(open(args.manifest, encoding="utf-8"))
    if not items:
        sys.exit("Empty manifest")

    n_dim = len(items[0]["emb"])
    n_lex_dim = 8
    n_clusters = len(items)
    n_le = args.n_layers * args.n_experts
    n_log_le = args.n_logical_layers * args.n_experts

    prior = [0.0] * n_le
    centroids = []
    lex_centroids = []
    probs = []
    trans_counts = [[[0] * args.n_experts for _ in range(args.n_experts)] for _ in range(args.n_logical_layers)]

    for it in items:
        emb = [float(x) for x in it["emb"]]
        norm = math.sqrt(sum(x * x for x in emb)) or 1.0
        centroids.extend(x / norm for x in emb)

        text = it.get("text", "")
        if not text and it.get("prompt_file") and os.path.exists(it["prompt_file"]):
            text = open(it["prompt_file"], encoding="utf-8").read()
        if not text and args.prompts_dir and it.get("name"):
            pfile = os.path.join(args.prompts_dir, f"{it['name']}.txt")
            if os.path.exists(pfile):
                text = open(pfile, encoding="utf-8").read()
        lex = extract_lex_features(text)
        lex_centroids.extend(lex)

        hist, tot = load_trace(it["trace"], args.n_layers, args.n_logical_layers, args.n_experts, trans_counts=trans_counts)
        flat = [hist[l][e] for l in range(args.n_layers) for e in range(args.n_experts)]
        probs.extend(flat)
        for i in range(n_le):
            prior[i] += flat[i] / n_clusters
        print(f"cluster name={it.get('name','?')} trace={it['trace']}: {tot} selections, lex_cjk={lex[0]:.2f} lex_code={lex[3]:.2f}")

    tk = args.top_k_trans
    trans_ids = []
    trans_wts = []
    non_empty_rows = 0
    for l in range(args.n_logical_layers):
        for e in range(args.n_experts):
            row = trans_counts[l][e]
            row_sum = sum(row)
            ranked = sorted(range(args.n_experts), key=lambda x: row[x], reverse=True)
            picked = [x for x in ranked[:tk] if row[x] > 0]
            if picked:
                non_empty_rows += 1
            for x in picked:
                trans_ids.append(x)
                prob_q16 = int(round(min(1.0, row[x] / row_sum) * 65535.0)) if row_sum > 0 else 0
                trans_wts.append(max(1, min(65535, prob_q16)))
            for _ in range(tk - len(picked)):
                trans_ids.append(-1)
                trans_wts.append(0)

    with open(args.out, "wb") as f:
        f.write(struct.pack("<4sIIIIIff", b"HHEP", 3, n_dim, n_clusters, args.n_layers, args.n_experts, args.temp, args.prior_alpha))
        f.write(struct.pack(f"<{len(prior)}f", *prior))
        f.write(struct.pack(f"<{len(centroids)}f", *centroids))
        f.write(struct.pack(f"<{len(probs)}f", *probs))
        f.write(struct.pack("<If", n_lex_dim, args.lex_temp))
        f.write(struct.pack(f"<{len(lex_centroids)}f", *lex_centroids))
        f.write(struct.pack("<II", args.n_logical_layers, tk))
        f.write(struct.pack(f"<{len(trans_ids)}h", *trans_ids))
        f.write(struct.pack(f"<{len(trans_wts)}H", *trans_wts))
    print(f"Wrote {args.out} (v3): {n_clusters} clusters, dim={n_dim}+{n_lex_dim}, {args.n_layers} phys / {args.n_logical_layers} log x {args.n_experts}, trans top-{tk} ({non_empty_rows}/{n_log_le} active rows)")


if __name__ == "__main__":
    main()
