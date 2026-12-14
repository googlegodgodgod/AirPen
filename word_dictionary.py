"""Build and query the project's offline English–Chinese word dictionary."""

from contextlib import closing
import csv
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata


DICTIONARY_PATH = Path(__file__).with_name("ecdict.sqlite3")
WORD = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
WORD_PUNCTUATION = str.maketrans({"’": "'", "‘": "'", "‐": "-", "‑": "-", "–": "-"})


def normalize_word(text):
    text = unicodedata.normalize("NFKC", text).translate(WORD_PUNCTUATION)
    return text.strip().strip(".,!?;:。\"'()[]{}").strip()


def find(word):
    if not DICTIONARY_PATH.is_file():
        raise ValueError("缺少本地英汉词库 ecdict.sqlite3，请将词库放到项目目录。")
    with closing(sqlite3.connect(f"{DICTIONARY_PATH.as_uri()}?mode=ro", uri=True)) as db:
        row = db.execute(
            "SELECT definition FROM words WHERE key = ? "
            "ORDER BY (word = ?) DESC, (word = key) DESC, word LIMIT 1",
            (word.lower(), word),
        ).fetchone()
    return row[0] if row else None


def lookup(text):
    word = normalize_word(text)
    if not WORD.fullmatch(word):
        raise ValueError("请一次输入一个英文单词。")
    definition = find(word)
    if definition is None:
        raise ValueError(f"本地词库没有收录“{word}”，请核对拼写。")
    return definition


def build_dictionary(source, target=DICTIONARY_PATH):
    """Build an indexed SQLite dictionary from the official ECDICT CSV."""
    with TemporaryDirectory(prefix="ecdict-", dir=target.parent) as temporary:
        database = Path(temporary) / target.name
        with source.open(encoding="utf-8-sig", newline="") as stream, closing(sqlite3.connect(database)) as db:
            db.execute("CREATE TABLE words (key TEXT NOT NULL, word TEXT NOT NULL, "
                       "definition TEXT NOT NULL, PRIMARY KEY (key, word)) WITHOUT ROWID")
            entries = csv.DictReader(stream)
            if not {"word", "translation"}.issubset(entries.fieldnames or ()):
                raise ValueError("ECDICT CSV 缺少 word 或 translation 列。")
            rows = (((entry["word"] or "").strip(), (entry["translation"] or "").replace(r"\n", "\n").strip())
                    for entry in entries)
            db.executemany("INSERT OR IGNORE INTO words VALUES (?, ?, ?)",
                           ((word.lower(), word, definition) for word, definition in rows
                            if WORD.fullmatch(word) and definition))
            # Keep the project's established greeting alongside the source entry.
            db.execute("UPDATE words SET definition = ? || char(10) || definition "
                       "WHERE word = 'hello' AND instr(definition, ?) = 0", ("你好（问候语）", "你好"))
            db.commit()
            count, = db.execute("SELECT count(*) FROM words").fetchone()
            if count == 0:
                raise ValueError("ECDICT CSV 中没有可用的英汉词条。")
        database.replace(target)
    return count


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the local dictionary from ECDICT data.")
    parser.add_argument("source", type=Path, help="ECDICT CSV file")
    args = parser.parse_args()
    print(f"Built {DICTIONARY_PATH.name} with {build_dictionary(args.source):,} entries.")
