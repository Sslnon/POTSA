#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, argparse, re, unicodedata
from collections import defaultdict

ST_TOKEN = "<|st|>"

def norm_western(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).lower()
    t = unicodedata.normalize("NFD", t)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def norm_japanese(t: str) -> str:
    return " ".join(list(unicodedata.normalize("NFKC", t).strip()))

def get_lang(src: str) -> str:
    m = re.search(r"fleurs_([a-z]{2})", src or "")
    return m.group(1) if m else "en"

def main():
    ap = argparse.ArgumentParser(description="Replace `source` from B into A (in-memory) and evaluate by `source` groups.")
    ap.add_argument("file_a", help="JSONL file A (fields: gt, response, source will be overwritten)")
    ap.add_argument("file_b", help="JSONL file B (provides `source`)")
    args = ap.parse_args()

    grouped = defaultdict(lambda: {"gt_asr":[], "resp_asr":[], "gt_st":[], "resp_st":[]})

    with open(args.file_a, encoding="utf-8") as fa, open(args.file_b, encoding="utf-8") as fb:
        for la, lb in zip(fa, fb):
            la = la.strip(); lb = lb.strip()
            if not la or not lb: 
                continue
            a = json.loads(la); b = json.loads(lb)
            a["source"] = b.get("source", "unknown")

            gt   = a.get("gt", "")
            resp = a.get("response", "")

            gt_parts   = gt.split(ST_TOKEN)
            resp_parts = resp.split(ST_TOKEN)

            src = a.get("source", "unknown")
            if len(gt_parts) == 2:
                grouped[src]["gt_asr"].append(gt_parts[0].strip())
                grouped[src]["gt_st" ].append(gt_parts[1].strip())
            if len(resp_parts) == 2:
                grouped[src]["resp_asr"].append(resp_parts[0].strip())
                grouped[src]["resp_st" ].append(resp_parts[1].strip())

    from evaluate import load
    from sacrebleu import corpus_bleu
    wer_metric = load("wer")

    for src, data in grouped.items():
        lang = get_lang(src)
        norm = norm_japanese if lang == "ja" else norm_western

        preds = [norm(x) for x in data["resp_asr"]]
        refs  = [norm(x) for x in data["gt_asr"]]
        pairs = [(p, r) for p, r in zip(preds, refs) if r.strip()]

        print(f"\n=== {src} (lang={lang}) ===")
        if pairs:
            p_list, r_list = zip(*pairs)
            wer = 100 * wer_metric.compute(predictions=p_list, references=r_list)
            print(f"WER : {wer:.2f}%  (N={len(r_list)})")
        else:
            print("WER : N/A")

        if data["gt_st"] and data["resp_st"]:
            bleu = corpus_bleu(data["resp_st"], [data["gt_st"]], lowercase=True, tokenize="zh")
            print(f"BLEU: {bleu.score:.2f}  (N={len(data['gt_st'])})")
        else:
            print("BLEU: N/A")

if __name__ == "__main__":
    main()
