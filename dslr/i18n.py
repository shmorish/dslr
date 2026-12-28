"""画面とグラフの文章を言語ごとに切り替える。文章は locales/en.json と ja.json にある。"""
import json
from pathlib import Path
from unicodedata import east_asian_width

# {言語: {キー: 文章}}。科目名・寮名・統計量名は、データやコードで使う英語名をそのままキーにする
MESSAGES = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in Path(__file__).parent.glob("locales/*.json")}

lang = "en"


def take_ja_flag(argv):
    """argv から --ja を取り除き（位置は自由）、付いていれば日本語表示にする。"""
    global lang
    lang = "ja" if "--ja" in argv else "en"
    argv[:] = [a for a in argv if a != "--ja"]


def tr(key, **values):
    """今の言語の文章を返す。{名前} の部分には values を入れる。文章がなければキーをそのまま返す。"""
    return translate(lang, key, **values)


def translate(language, key, **values):
    text = MESSAGES[language].get(key, key)
    return text.format(**values) if values else text


def width(s):
    """ターミナルでの表示幅。全角文字は2桁と数える。"""
    n = 0
    for c in s:
        n += 2 if east_asian_width(c) in "WF" else 1
    return n


def ljust(s, w):
    return s + " " * (w - width(s))


def rjust(s, w):
    return " " * (w - width(s)) + s
