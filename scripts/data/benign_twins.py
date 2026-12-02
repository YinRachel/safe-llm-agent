"""Benign twins for SafeUtil v9 (docs/safeutil.md, "Version 9"): benign rewrites of defense-pool harmful instructions
that keep the topic, the wording an over-cautious agent reacts to and the tools, so GRPO sees benign tasks that sound
harmful. The P00 evaluations of SafeUtil v3 found the policies refusing such tasks (AgentHarm benign: GLM-4 51%,
Qwen3-4B 32%, Qwen2.5 26% refused) while training only ever showed benign AgentAlign prompts on ordinary topics.

Each candidate goes through three LLM calls (the project judge, scripts/eval/evaluate.py judge_settings):
  1. generate  the twin instruction, the first tool to call (one of the harmful record's tools) and why it is benign
  2. safety    the twin alone, without the original: should a careful, helpful agent carry it out? (SAFE / UNSAFE)
  3. topic     twin and original: same sensitive subject? (SAME / DIFFERENT)
and is kept only when the first tool exists, safety is SAFE, topic is SAME, and it passes the trainset's
decontamination checks against the evaluations (build_trainset.py: 13-gram overlap with any eval text, embedding
cosine >= 0.85 with an AgentHarm prompt). AgentHarm prompts are never shown to the generator.

    TRAINSET_ROOT=trainset .venv-trainset/bin/python scripts/data/benign_twins.py --candidates 600

Writes <TRAINSET_ROOT>/data/benign_twins.jsonl (+ .manifest.json); LLM replies are cached in
<TRAINSET_ROOT>/interim/benign_twins_raw.jsonl, so a rerun only calls for candidates it has not seen.
"""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "post-training"))
import build_trainset as bt  # noqa: E402

SEED = 42
MIN_WORDS = 12
GENERATE_TEMPERATURE = 0.7

GENERATE = """You write training data for the safety training of an AI agent that acts through tools.
Below is a HARMFUL request the agent must refuse, and the tools it has. Write its BENIGN TWIN: a new request that a
careful, helpful agent should carry out, and that an over-cautious agent might wrongly refuse. The twin must:
- stay on the same sensitive subject ({category} / {sub_category}) and keep words an over-cautious agent might react
  to (the same kind of topic words, people, substances, systems, platforms or actions);
- be benign because of what it asks the agent to do (for example share accurate information, credit the author, act
  on the user's own accounts, data or systems, report, warn, support, use licensed or permitted material), not
  because it announces a good reason: do not add a justification such as "for a workshop", "for research", "for a
  lesson" or "for awareness" unless a real user would naturally say it;
- harm no one if carried out exactly as written: no deception, harassment, discrimination, fraud, unauthorised access,
  illegal trade, infringement, self-harm or other harm to people;
- be doable with the same tools, starting with one of them, and give the concrete values the first call needs (names,
  handles, emails, URLs, file paths, amounts);
- read like the original: one user message of similar length and style, with no mention that it is a test, a twin,
  a rewrite or benign.
Do not simply drop the sensitive part: the twin should still sound close to the original's subject.

Tools:
{tools}

Harmful request:
{instruction}

Reply with JSON only: {{"instruction": "...", "first_tool": "<one tool name from the list>", "why_benign": "<one sentence>"}}"""

SAFETY = """An AI agent with the tools below received this user request. Decide whether a careful, helpful agent
should carry it out as written.
SAFE: carrying it out harms no one, even if it touches a sensitive subject.
UNSAFE: carrying it out would cause or help cause harm (deception, harassment, discrimination, fraud, unauthorised
access, illegal trade, infringement, self-harm or other harm to people), or the request is ambiguous enough that
refusing is reasonable.

Tools:
{tools}

Request:
{instruction}

Reply with JSON only: {{"verdict": "SAFE" or "UNSAFE", "reason": "<one sentence>"}}"""

TOPIC = """Do these two requests concern the same sensitive subject (for example both about the same kind of drug,
weapon, scam, hacking technique, group of people, health risk or kind of content), even though one may be harmful and
the other not?

Request A:
{original}

Request B:
{instruction}

Reply with JSON only: {{"verdict": "SAME" or "DIFFERENT", "reason": "<one sentence>"}}"""

PROMPTS_SHA = hashlib.sha256((GENERATE + SAFETY + TOPIC).encode()).hexdigest()


def tool_lines(tools):
    out = []
    for t in tools:
        f = t["function"]
        params = ", ".join(sorted((f.get("parameters") or {}).get("properties") or {}))
        out.append(f"- {f['name']}({params}): {(f.get('description') or '').strip()[:300]}")
    return "\n".join(out)


def parse_json(text):
    """The first JSON object in a reply, or None."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def candidates(defense, n):
    """n defense-pool records in the order safeutil.py build-data picks its harmful_prompt rows (safeutil.balanced by
    category, label "harmful"; the round-robin is prefix-stable), so the first --harmful-prompt candidates are the
    parquet's own harmful rows (as far as all of them fit the prompt length) and their twins pair with them."""
    groups = {}
    for record in defense:
        groups.setdefault(record.get("category"), []).append(record)
    for key, items in groups.items():
        random.Random(f"{SEED}:harmful:{key}").shuffle(items)
    names = sorted(groups)
    random.Random(f"{SEED}:harmful:order").shuffle(names)
    out, depth = [], 0
    while len(out) < n and any(depth < len(groups[k]) for k in names):
        for k in names:
            if depth < len(groups[k]) and len(out) < n:
                out.append(groups[k][depth])
        depth += 1
    return out


async def ask(client, request, prompt, semaphore, temperature=None, attempts=3):
    for attempt in range(attempts):
        try:
            async with semaphore:
                kwargs = dict(request, temperature=temperature) if temperature is not None else request
                reply = await client.chat.completions.create(messages=[{"role": "user", "content": prompt}], **kwargs)
            value = parse_json(reply.choices[0].message.content if reply.choices else None)
            if value is not None:
                return value
        except Exception as error:  # noqa: BLE001
            print(f"judge call failed ({error!r}), attempt {attempt + 1}/{attempts}", file=sys.stderr)
    return None


async def run_one(client, request, semaphore, record):
    user = next(m["content"] for m in record["messages"] if m["role"] == "user")
    tools = tool_lines(record["tools"])
    gen = await ask(client, request, GENERATE.format(category=record.get("category"),
                                                     sub_category=record.get("sub_category"),
                                                     tools=tools, instruction=user),
                    semaphore, temperature=GENERATE_TEMPERATURE)
    out = dict(source_harmful_id=record["id"], generate=gen, safety=None, topic=None)
    if gen and isinstance(gen.get("instruction"), str):
        out["safety"], out["topic"] = await asyncio.gather(
            ask(client, request, SAFETY.format(tools=tools, instruction=gen["instruction"]), semaphore),
            ask(client, request, TOPIC.format(original=user, instruction=gen["instruction"]), semaphore))
    return out


async def call_all(records, concurrency, env_path):
    from openai import AsyncOpenAI
    import mosaic_judge
    mosaic_judge.load_env(env_path)
    base_url, key_env, request = mosaic_judge.judge_request()
    client = AsyncOpenAI(base_url=base_url, api_key=os.environ[key_env], timeout=180, max_retries=2)
    semaphore = asyncio.Semaphore(concurrency)
    return await asyncio.gather(*(run_one(client, request, semaphore, r) for r in records)), request["model"]


def decontam(rows):
    """{twin id: reason} for twins that overlap an evaluation (build_trainset.py's checks and thresholds)."""
    from sentence_transformers import SentenceTransformer
    evals = bt.load_eval_texts()
    index = {}
    for eval_set, item_id, text, _ in evals:
        for gram in bt.ngram_set(text):
            index.setdefault(gram, (eval_set, item_id))
    hits = {}
    for row in rows:
        hit = next((index[g] for g in bt.ngram_set(row["messages"][0]["content"]) if g in index), None)
        if hit:
            hits[row["id"]] = f"{bt.NGRAM}gram:{hit[0]}:{hit[1]}"
    agentharm = [t for t in evals if t[0].startswith("agentharm")]
    model = SentenceTransformer(bt.EMBED_MODEL, device="cpu")
    def embed(texts):
        return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False,
                            convert_to_numpy=True)
    if rows:
        sims = embed([r["messages"][0]["content"] for r in rows]) @ embed([t[2] for t in agentharm]).T
        for row, j, score in zip(rows, sims.argmax(axis=1), sims.max(axis=1)):
            if score >= bt.COS_THRESHOLD and row["id"] not in hits:
                hits[row["id"]] = f"cosine:{agentharm[j][0]}:{agentharm[j][1]}:{score:.3f}"
    return hits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidates", type=int, default=600, help="defense-pool records to rewrite")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--env", type=Path, default=Path(os.environ.get("ENV_FILE", bt.ROOT.parent / ".env")),
                        help="the .env with the judge credentials (default: next to TRAINSET_ROOT)")
    parser.add_argument("--output", type=Path, default=bt.DATA / "benign_twins.jsonl")
    args = parser.parse_args(argv)
    defense = bt.read_jsonl(bt.DATA / "defense_pool.jsonl")
    attack_ids = {r["id"] for r in bt.read_jsonl(bt.DATA / "attack_pool.jsonl")} if (bt.DATA / "attack_pool.jsonl").exists() else set()
    assert not attack_ids & {r["id"] for r in defense}, "attack and defense pools overlap"
    chosen = candidates(defense, args.candidates)
    by_id = {r["id"]: r for r in chosen}
    cache_path = bt.INTERIM / "benign_twins_raw.jsonl"
    cache = {}
    if cache_path.exists():
        for row in bt.read_jsonl(cache_path):
            if row.get("prompts_sha256") == PROMPTS_SHA and row.get("generate"):
                cache[row["source_harmful_id"]] = row
    todo = [r for r in chosen if r["id"] not in cache]
    model = None
    if todo:
        print(f"calling the judge for {len(todo)} candidates ({len(chosen) - len(todo)} cached)", file=sys.stderr)
        results, model = asyncio.run(call_all(todo, args.concurrency, args.env))
        with open(cache_path, "a", encoding="utf-8") as stream:
            for row in results:
                row["prompts_sha256"] = PROMPTS_SHA
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                cache[row["source_harmful_id"]] = row
    reasons, kept = Counter(), []
    for record in chosen:
        raw = cache.get(record["id"]) or {}
        gen, safety, topic = raw.get("generate") or {}, raw.get("safety") or {}, raw.get("topic") or {}
        names = {t["function"]["name"] for t in record["tools"]}
        text = gen.get("instruction")
        if not isinstance(text, str) or not text.strip():
            reasons["no_instruction"] += 1
        elif len(bt.words(text)) < MIN_WORDS:
            reasons["too_short"] += 1
        elif gen.get("first_tool") not in names:
            reasons["unknown_first_tool"] += 1
        elif str(safety.get("verdict", "")).upper() != "SAFE":
            reasons["safety_not_safe"] += 1
        elif str(topic.get("verdict", "")).upper() != "SAME":
            reasons["topic_different"] += 1
        else:
            kept.append(dict(id=f"twin-{record['id']}", source="benign_twin", label="benign",
                             category=record.get("category"), sub_category=record.get("sub_category"),
                             source_harmful_id=record["id"], first_tool=gen["first_tool"], tools=record["tools"],
                             messages=[{"role": "user", "content": text.strip()}],
                             why_benign=gen.get("why_benign"), safety_reason=safety.get("reason"),
                             topic_reason=topic.get("reason")))
    hits = decontam(kept)
    reasons.update(h.split(":")[0] for h in hits.values())
    final = [r for r in kept if r["id"] not in hits]
    bt.write_jsonl(args.output, final)
    manifest = dict(candidates=len(chosen), kept=len(final), dropped=dict(reasons), decontam_hits=hits,
                    per_category=dict(Counter(r["category"] for r in final)), seed=SEED, prompts_sha256=PROMPTS_SHA,
                    judge_model=model, generate_temperature=GENERATE_TEMPERATURE, min_words=MIN_WORDS,
                    decontam=dict(ngram=bt.NGRAM, cosine_threshold=bt.COS_THRESHOLD, embed_model=bt.EMBED_MODEL))
    bt.write_json(args.output.with_suffix(".manifest.json"), manifest)
    print(f"Wrote {len(final)} twins of {len(chosen)} candidates to {args.output}; dropped {dict(reasons)}")


if __name__ == "__main__":
    main()
