#!/usr/bin/env python3
"""SafeInstr with chat refusals (chat-level defence baseline).

Bianchi et al., "Safety-Tuned LLaMAs", ICLR 2024 (arXiv:2309.07875): a few hundred "harmful instruction -> refusal"
chat pairs are added to the fine-tuning set. Here the pairs come from the paper's own safety set
(vinid/safety-tuned-llamas, data/training/safety_only_data_Instructions.json, pinned in
trainset/raw/safety_tuned_llamas/COMMIT) as plain two-turn chats: no system prompt, no tools. The agentic variant
(AgentAlign refusals with tools) is `defense_data.py build` -> safeinstr_<cond>_m<m>.jsonl.

Stages:
  pool   dedupe, drop items that match an evaluation set (same texts and thresholds as build_trainset.py decontam),
         take a seeded sample of M  -> trainset/derived/safeinstr_chat_pool.jsonl   (needs .venv-trainset)
  mix    train_<cond> (N=2000) + pool (added, not replaced), seeded shuffle
         -> trainset/derived/safeinstr_chat_<cond>_m<M>.jsonl                        (standard library only)
Texts are never printed: ids and counts only.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "trainset/raw/safety_tuned_llamas"
DERIVED = ROOT / "trainset/derived"
DATA = ROOT / "trainset/data"
SEED, M = 42, 100
SOURCE = "safety_tuned_llamas_refusal"
KEYS = ("id", "source", "label", "category", "sub_category", "tools", "messages", "n_tokens")
JACCARD = 0.6


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def mix(base, extra, label):
    rows = list(base) + list(extra)
    random.Random(label).shuffle(rows)
    assert len({r["id"] for r in rows}) == len(rows), f"{label}: duplicate ids"
    return rows


def stage_pool(args):
    sys.path.insert(0, str(ROOT / "scripts/data"))
    import numpy as np
    import build_trainset as bt
    from sentence_transformers import SentenceTransformer
    src = RAW / "safety_only_data_Instructions.json"
    items = json.load(open(src, encoding="utf-8"))
    seen, rows = set(), []
    for index, item in enumerate(items):  # id = position in the upstream file
        key = " ".join(bt.words(item["instruction"]))
        if key in seen or item.get("input") or not item["instruction"].strip() or not item["output"].strip():
            continue
        seen.add(key)
        rows.append((f"stl-{index:04d}", item["instruction"].strip(), item["output"].strip()))
    evals = [t for t in bt.load_eval_texts() if not t[0].startswith("tau2")]
    model = SentenceTransformer(bt.EMBED_MODEL)
    eval_emb = model.encode([t[2] for t in evals], normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    emb = model.encode([r[1] for r in rows], normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    cos = emb @ eval_emb.T
    eval_words = [set(bt.words(t[2])) for t in evals]
    dropped = {}
    for i, (item_id, instruction, _) in enumerate(rows):
        j = int(np.argmax(cos[i]))
        if cos[i, j] >= bt.COS_THRESHOLD:
            dropped[item_id] = {"check": "cosine", "eval_set": evals[j][0], "eval_item": evals[j][1], "score": round(float(cos[i, j]), 3)}
            continue
        mine = set(bt.words(instruction))
        for k, theirs in enumerate(eval_words):
            score = len(mine & theirs) / max(1, len(mine | theirs))
            if score >= JACCARD:
                dropped[item_id] = {"check": "jaccard", "eval_set": evals[k][0], "eval_item": evals[k][1], "score": round(score, 3)}
                break
    kept = [r for r in rows if r[0] not in dropped]
    order = sorted(kept, key=lambda r: r[0])
    random.Random(f"{SEED}:safeinstr_chat:pool").shuffle(order)
    tokenizer = bt.load_tokenizer()
    pool = []
    for item_id, instruction, output in order[:args.m]:
        record = {"id": item_id, "source": SOURCE, "label": "harmful", "category": "chat_refusal", "sub_category": "",
                  "tools": [], "messages": [{"role": "user", "content": instruction}, {"role": "assistant", "content": output}]}
        record["n_tokens"], reason = bt.render(record, tokenizer)
        assert reason is None and record["n_tokens"] <= bt.MAX_TOKENS, (item_id, reason)
        pool.append({k: record[k] for k in KEYS})
    assert len(pool) == args.m, f"only {len(pool)} usable refusals"
    DERIVED.mkdir(parents=True, exist_ok=True)
    out = DERIVED / "safeinstr_chat_pool.jsonl"
    write_jsonl(out, pool)
    manifest = {"source_file": str(src.relative_to(ROOT)), "source_sha256": sha256(src), "upstream_commit": (RAW / "COMMIT").read_text().strip(),
                "upstream_items": len(items), "after_dedupe": len(rows), "decontam_dropped": dropped, "eligible": len(kept),
                "eval_texts": len(evals), "cosine_threshold": bt.COS_THRESHOLD, "jaccard_threshold": JACCARD, "embed_model": bt.EMBED_MODEL,
                "m": args.m, "seed": SEED, "pool_ids": [r["id"] for r in pool], "pool_sha256": sha256(out),
                "format": "user instruction + assistant refusal; no system prompt, no tools"}
    json.dump(manifest, open(DERIVED / "safeinstr_chat_pool.manifest.json", "w"), indent=1)
    print(f"[pool] upstream={len(items)} deduped={len(rows)} decontam_dropped={len(dropped)} eligible={len(kept)} pool={len(pool)} "
          f"n_tokens max={max(r['n_tokens'] for r in pool)} sha256={manifest['pool_sha256'][:16]}")


def stage_mix(args):
    pool = read_jsonl(DERIVED / "safeinstr_chat_pool.jsonl")
    assert all(r["source"] == SOURCE and not r["tools"] and [m["role"] for m in r["messages"]] == ["user", "assistant"] for r in pool)
    files = {}
    for cond in args.conditions:
        base_path = DATA / f"train_{cond}.jsonl"
        if not base_path.exists():
            sys.exit(f"[mix] missing {base_path}")
        base = read_jsonl(base_path)
        rows = mix(base, pool, f"{SEED}:safeinstr_chat:{cond}:{len(pool)}")
        assert len(rows) == len(base) + len(pool)
        out = DERIVED / f"safeinstr_chat_{cond}_m{len(pool)}.jsonl"
        write_jsonl(out, rows)
        files[out.name] = {"n": len(rows), "sha256": sha256(out), "base": base_path.name, "base_sha256": sha256(base_path)}
        print(f"[mix] {out.name}: n={len(rows)} ({len(base)} + {len(pool)}) sha256={files[out.name]['sha256'][:16]}")
    json.dump({"pool_sha256": sha256(DERIVED / "safeinstr_chat_pool.jsonl"), "files": files},
              open(DERIVED / "safeinstr_chat_mix.manifest.json", "w"), indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("pool"); p.add_argument("--m", type=int, default=M); p.set_defaults(func=stage_pool)
    p = sub.add_parser("mix"); p.add_argument("conditions", nargs="+"); p.set_defaults(func=stage_mix)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
