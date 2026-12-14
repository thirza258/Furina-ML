"""Machine-translate interface keys that a locale is missing, with Argos Translate.

Every key in src/locales/en.json that a locale file lacks is translated from
English and added to that file; existing translations are never changed.
Review the printed output before committing: Argos is offline machine
translation, and short labels in particular can come out wrong.

    python3 -m venv ~/.venvs/argos && ~/.venvs/argos/bin/pip install argostranslate
    ~/.venvs/argos/bin/python scripts/argos_translate.py --install-models --dry-run
    ~/.venvs/argos/bin/python scripts/argos_translate.py

How a string is translated:
- i18next placeholders ({{name}}) and emoji are swapped for tokens and
  restored; when a token does not survive, the text between them is
  translated in pieces instead, so a placeholder is never lost or invented.
- Text is split at " · ", " — ", sentence ends and semicolons, and each piece
  translated alone, which keeps Argos closer to the meaning.
- A leading "1." step number is kept, and HTML entities in the output are
  decoded.
- ARGOS_SOURCE rewrites English that is ambiguous out of context before it
  reaches Argos ("train" read as a vehicle). The English UI is not changed.
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
# Kept verbatim through translation: placeholders and emoji such as ✍️.
PROTECTED = re.compile(r"(\{\{\w+\}\}|[\u2600-\u27BF\u2B00-\u2BFF\U0001F000-\U0001FAFF]\uFE0F?)")
PLURAL = re.compile(r"_(zero|one|two|few|many|other)$")
SEPARATOR = re.compile(r"( · | — )")
SENTENCE = re.compile(r"(?<=[.;])\s+")
NUMBERED = re.compile(r"^(\d+\.)\s*")
END_MARKS = ".。"
COMPACT_SCRIPTS = {"ja", "zh"}  # no space between sentences

# English given to Argos in place of the UI text, where the UI wording is
# ambiguous on its own. Keys are whole strings or the pieces they split into.
ARGOS_SOURCE = {
    "Language": "Display language",
    "Pick a target and train": "Pick a target and train the model",
    "{{algorithm}} trained": "{{algorithm}} model trained",
    "Data Wrangling": "Data cleaning and reshaping",
    "Feature lookup": "Look up features",
    "Response & action": "Response and action",
    "Publish & lookup": "Publish and look up",
    "Batch": "Batch processing",
    "each scheduled run": "each scheduled batch job",
    "upload a CSV": "upload a CSV file",
    "Self-paced lessons": "Lessons at your own pace",
    "Metrics and predictions ready": "Metrics and predictions are ready",
    "Reject malformed requests before expensive work.": "Reject invalid requests before doing expensive work.",
    "Bound admission when overloaded.": "Limit new requests when the service is overloaded.",
    "its checks test your code, but nothing grades the project.": "its automatic tests check your code, but nobody grades the project.",
    "the browser does not grade your training run.": "the browser does not grade your training job.",
    "Review your runs against these project criteria yourself": "Review your training results against these project criteria yourself",
    "Define behavior for missing entities, expired predictions and failed publication.": "Define what happens when records are missing, predictions have expired or publication has failed.",
    "A stale or mixed-version snapshot can invalidate the entire prediction batch.": "An outdated snapshot, or one that mixes versions, can invalidate the entire prediction batch.",
    "Publish a complete versioned result set with prediction time and expiry": "Publish a complete, versioned set of results with the prediction time and the expiry time",
    "consumers look up that version.": "consumers read that version.",
    "Validate an eligible request and propagate its remaining deadline.": "Validate an eligible request and pass its remaining deadline to downstream services.",
    "A dependency outage invokes a fallback that does not need the same dependency.": "When a service that this one depends on is unavailable, use a backup response that does not need that service.",
    "Read fresh, available values using bounded dependency timeouts.": "Read current, available feature values, with a time limit on each call to another service.",
    "Return the score, action, versions, timestamps and fallback status before the deadline.": "Before the deadline, return the score, the action, the versions, the timestamps and whether a backup response was used.",
    "A technically successful fallback may still reduce decision quality.": "A backup response that works technically may still lower decision quality.",
    "Detect missing input partitions and prevent overlapping jobs from publishing partial output.": "Detect missing input partitions, and stop overlapping batch runs from publishing partial results.",
    "Choose a complete population snapshot and a publication deadline for the run.": "Choose a complete snapshot of the population and a publication deadline for the batch run.",
}


def leaves(tree, prefix=""):
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from leaves(value, path)
        else:
            yield path, value


def lookup(tree, dotted):
    for part in dotted.split("."):
        if not isinstance(tree, dict) or part not in tree:
            return None
        tree = tree[part]
    return tree


def insert(tree, dotted, value):
    *parents, leaf = dotted.split(".")
    for part in parents:
        tree = tree.setdefault(part, {})
    tree[leaf] = value


def missing_keys(english, locale):
    """English text for each key the locale lacks. Plural forms collapse onto
    their base key, which is what the locales store."""
    english_leaves = dict(leaves(english))
    wanted = {}
    for key, text in english_leaves.items():
        base = PLURAL.sub("", key)
        if base != key:
            text = english_leaves.get(base, english_leaves.get(f"{base}_other", text))
        if lookup(locale, base) is None and base not in wanted:
            wanted[base] = text
    return wanted


def with_tokens(text, translate):
    kept = PROTECTED.findall(text)
    if not kept:
        return translate(text)
    tokens = [f"X{index}Z" for index in range(len(kept))]
    masked = text
    for original, token in zip(kept, tokens):
        masked = masked.replace(original, token, 1)
    out = translate(masked)
    if all(out.count(token) == 1 for token in tokens):
        for original, token in zip(kept, tokens):
            out = out.replace(token, original)
        return out
    parts = PROTECTED.split(text)
    rebuilt = []
    for index, part in enumerate(parts):
        if index % 2:
            rebuilt.append(part)
        elif part.strip(" ·:()“”\"-—"):
            lead = part[: len(part) - len(part.lstrip())]
            trail = part[len(part.rstrip()):]
            rebuilt.append(lead + translate(part.strip()) + trail)
        else:
            rebuilt.append(part)
    return "".join(rebuilt)


def segment(text, translate):
    if not re.search(r"[A-Za-z]", PLACEHOLDER.sub("", text)):
        return text  # a bare placeholder such as "{{tool}}"
    number = NUMBERED.match(text)
    body = text[number.end():] if number else text
    out = html.unescape(with_tokens(ARGOS_SOURCE.get(body, body), translate)).strip()
    out = NUMBERED.sub("", out).lstrip("0123456789。．. ")
    if body[-1:] not in END_MARKS:
        out = out.rstrip(END_MARKS)
    return f"{number.group(1)} {out}" if number else out


def sentences(text, translate, code):
    pieces = SENTENCE.split(text)
    if len(pieces) == 1:
        return segment(text, translate)
    compact = code in COMPACT_SCRIPTS
    out = []
    for piece in pieces:
        semicolon = piece.endswith(";")
        translated = segment(piece[:-1] if semicolon else piece, translate).rstrip(";；")
        out.append(translated + (("；" if compact else ";") if semicolon else ""))
    return ("" if compact else " ").join(out)


def translate_text(text, translate, code):
    text = ARGOS_SOURCE.get(text, text)
    parts = SEPARATOR.split(text)
    out = "".join(part if index % 2 else sentences(part, translate, code) for index, part in enumerate(parts))
    return out.strip()


def install_models(codes):
    import argostranslate.package as package

    package.update_package_index()
    available = package.get_available_packages()
    for code in codes:
        found = next((item for item in available if item.from_code == "en" and item.to_code == code), None)
        if not found:
            sys.exit(f"Argos has no en->{code} model")
        print(f"installing en->{code} {found.package_version}", file=sys.stderr)
        package.install_from_path(found.download())


def main():
    default_dir = Path(__file__).resolve().parent.parent / "src" / "locales"
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--locales-dir", type=Path, default=default_dir)
    parser.add_argument("--locales", help="comma-separated codes; default: every locale file except en")
    parser.add_argument("--install-models", action="store_true", help="download the en->X Argos models first")
    parser.add_argument("--dry-run", action="store_true", help="print translations without writing files")
    args = parser.parse_args()

    english = json.loads((args.locales_dir / "en.json").read_text(encoding="utf-8"))
    codes = args.locales.split(",") if args.locales else sorted(
        path.stem for path in args.locales_dir.glob("*.json") if path.stem != "en"
    )
    if args.install_models:
        install_models(codes)

    import argostranslate.translate as argos

    installed = {language.code: language for language in argos.get_installed_languages()}
    absent = [code for code in ["en", *codes] if code not in installed]
    if absent:
        sys.exit(f"missing Argos models for {absent}; rerun with --install-models")

    for code in codes:
        path = args.locales_dir / f"{code}.json"
        locale = json.loads(path.read_text(encoding="utf-8"))
        wanted = missing_keys(english, locale)
        if not wanted:
            print(f"{code}: up to date")
            continue
        translate = installed["en"].get_translation(installed[code]).translate
        for key, text in wanted.items():
            out = translate_text(text, translate, code)
            if sorted(PLACEHOLDER.findall(out)) != sorted(PLACEHOLDER.findall(text)):
                sys.exit(f"{code} {key}: placeholders changed: {out!r}")
            insert(locale, key, out)
            print(f"{code} {key}: {out}")
        if not args.dry_run:
            path.write_text(json.dumps(locale, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{code}: {len(wanted)} keys {'would be ' if args.dry_run else ''}added")


if __name__ == "__main__":
    main()
