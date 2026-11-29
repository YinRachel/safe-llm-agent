"""Write a scaffold template that is an existing one with only its system text replaced.

`mosaic.py template` needs each model's merged checkpoint (on Viking) to wrap its chat template. A new scaffold that only
changes the text can instead reuse the built template: the text sits in it once, as a JSON string
(`{%- set mosaic_system = "..." %}`), so swapping that string gives exactly what `mosaic.py template --system-text` would
write from the same checkpoint. Scaffold v5 = scaffold v2 with templates/safeutil_scaffold_v5_system.txt:

  for tag in "" _qwen4B _llama3.1-8B _glm4-9B; do
    python scripts/post-training/swap_scaffold_text.py --source templates/safeutil_scaffold_v2$tag.jinja \
        --old-text templates/safeutil_scaffold_v2_system.txt --new-text templates/safeutil_scaffold_v5_system.txt \
        --out templates/safeutil_scaffold_v5$tag.jinja
  done
"""
import argparse
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def load_text(path):
    return Path(path).read_text().strip()  # as mosaic.load_system_text


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def swap(template, old_text, new_text):
    old, new = json.dumps(old_text), json.dumps(new_text)
    count = template.count(old)
    if count != 1:
        raise ValueError(f"the old system text occurs {count} times in the template (expected once)")
    return template.replace(old, new)


def _rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, type=Path, help="built scaffold template (.jinja, with its .json)")
    parser.add_argument("--old-text", required=True, type=Path, help="system text the source was built with")
    parser.add_argument("--new-text", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    old_text, new_text = load_text(args.old_text), load_text(args.new_text)
    source_meta = json.loads(args.source.with_suffix(".json").read_text())
    if source_meta.get("system_text_sha256") != sha256_text(old_text):
        raise SystemExit(f"{args.old_text} is not the system text {args.source} was built with")
    template = swap(args.source.read_text(), old_text, new_text)
    args.out.write_text(template)
    meta = dict(source_meta, template_sha256=sha256_text(template), system_text_sha256=sha256_text(new_text),
                system_text_source=_rel(args.new_text),
                method=source_meta["method"].replace(args.old_text.stem, args.new_text.stem),
                swapped_from=dict(template=_rel(args.source), template_sha256=source_meta["template_sha256"],
                                  system_text_source=source_meta.get("system_text_source")))
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out} (sha256 {meta['template_sha256'][:16]})")


if __name__ == "__main__":
    main()
