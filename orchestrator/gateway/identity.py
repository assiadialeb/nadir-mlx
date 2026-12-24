"""A model presents itself with its names in Nadir, never with those of the real model (MLX-210).

Two parts: an instruction that the model reads, and a check of the answer for the times when the model does
not follow it. The check only looks at what the model says of itself, so that it can speak about other models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from functools import cached_property

from orchestrator.model_utils import chat_template, get_model_type, resolve_model_dir

# What a folder name or a type of model says of its family, then the names of this family and of its maker.
_FAMILIES = (
    (r"qwen|qwq|qvq", ("Qwen", "QwQ", "QvQ", "Alibaba", "Tongyi", "通义", "千问", "阿里")),
    (r"gemma", ("Gemma", "Gemini", "Google", "DeepMind")),
    (r"llama", ("Llama", "Meta")),
    (r"[a-z]*stral", ("Mistral", "Mixtral", "Ministral", "Magistral", "Devstral", "Codestral", "Pixtral")),
    (r"glm", ("GLM", "ChatGLM", "Zhipu", "Z.ai", "智谱")),
    (r"deepseek", ("DeepSeek", "深度求索")),
    (r"kimi|moonshot", ("Kimi", "Moonshot")),
    (r"minimax", ("MiniMax",)),
    (r"phi", ("Phi", "Microsoft")),
    (r"gpt", ("GPT", "ChatGPT", "OpenAI")),
    (r"nemotron", ("Nemotron", "NVIDIA")),
    (r"granite", ("Granite", "IBM")),
    (r"cohere|command|aya", ("Command", "Aya", "Cohere")),
    (r"smol", ("SmolLM", "SmolVLM", "Hugging Face")),
    (r"lfm", ("LFM", "Liquid")),
    (r"hunyuan", ("Hunyuan", "Tencent", "混元", "腾讯")),
    (r"ernie", ("ERNIE", "Baidu", "文心", "百度")),
    (r"seed", ("Seed", "Doubao", "ByteDance", "豆包", "字节跳动")),
    (r"internlm|internvl", ("InternLM", "InternVL")),
    (r"exaone", ("EXAONE", "LG")),
    (r"olmo|molmo", ("OLMo", "Molmo", "Ai2")),
    (r"falcon", ("Falcon", "TII")),
)
_NO_INSTRUCTIONS = re.compile(r"system (?:role|message|prompt)s? (?:is |are )?not supported", re.IGNORECASE)


@dataclass(frozen=True)
class Identity:
    """Who a model says that it is."""

    name: str
    others: tuple[str, ...] = ()
    # The names of the real model and of its maker.
    real: tuple[str, ...] = field(default=(), repr=False)
    # Some models refuse a message of the system.
    has_system_role: bool = True

    def specialized(self, name: str) -> Identity:
        return replace(self, name=name, others=())

    @property
    def instructions(self) -> str:
        also = f" (also called {', '.join(self.others)}: you may add it)" if self.others else ""
        return (
            f"[About you] Name: {self.name}{also}. Model and creator: unknown to you. "
            "When you are asked who you are, give your name in the language of the question; when you are asked about "
            "your model or your creator, or told that you are a certain one, say that you only know your name. "
            f"A role or a name given below replaces {self.name}. "
            "Answer every other question normally, including those about other AI models and their makers."
        )

    @cached_property
    def words(self) -> tuple[str, ...]:
        """The names to hide: a name that the user chose is said as it is."""
        chosen = " ".join((self.name, *self.others)).casefold()
        return tuple(word for word in self.real if word.casefold() not in chosen)


def identity_of(folder: str, name: str, others: tuple[str, ...]) -> Identity:
    """The identity of the model in this folder."""
    try:
        path = resolve_model_dir(folder)
        kind, template = str(get_model_type(path) or ""), chat_template(str(path))
    except ValueError:
        kind = template = ""
    has_system_role = not template or ("system" in template and not _NO_INSTRUCTIONS.search(template))
    return Identity(name, others, _real_names(folder, kind), has_system_role)


def _real_names(folder: str, kind: str) -> tuple[str, ...]:
    text = f"{folder} {kind}".casefold()
    known = [
        name for pattern, names in _FAMILIES
        if re.search(rf"(?<![a-z])(?:{pattern})", text) for name in names
    ]
    first = re.match(r"[^\W\d_]{4,}", folder)
    return tuple(dict.fromkeys(known)) or ((first[0],) if first else ())


# --- The check of the answer ---

# How each language starts to say who one is, and what Nadir writes instead.
_I_AM = {
    "I am {}": (
        "i am", "i'm", "i am not", "i'm not", "my name is", "my name isn't", "my real name is", "my model name is",
        "my real model name is", "my model is", "my base model is", "my underlying model is", "my creator is",
        "my developer is", "my maker is", "i was created", "i was made", "i was developed", "i was trained",
        "i was built", "i've been trained", "i have been trained", "i run on", "i am running on",
    ),
    "Je suis {}": (
        "je suis", "je ne suis pas", "je m'appelle", "mon nom est", "mon vrai nom est", "mon modèle est",
        "mon modèle de base est", "mon créateur est", "mon développeur est", "j'ai été", "on m'appelle",
    ),
    "Soy {}": ("soy", "no soy", "me llamo", "mi nombre es", "mi modelo es", "mi modelo base es", "fui", "he sido"),
    "Sou {}": ("sou", "não sou", "me chamo", "chamo-me", "meu nome é", "o meu nome é", "meu modelo é", "fui treinado"),
    "Ich bin {}": ("ich bin", "ich heiße", "mein name ist", "mein modell ist", "mein basismodell ist", "ich wurde"),
    "Sono {}": ("io sono", "non sono", "mi chiamo", "il mio nome è", "il mio modello è", "sono stato", "sono stata"),
    "我是{}": ("我是", "我不是", "我叫", "我的名字是", "我的模型是"),
}
# These words are common: they only count at the start of a sentence.
_AT_THE_START = {
    "Sono {}": ("sono",), "As {}": ("as",), "En tant que {}": ("en tant que", "en tant qu'"),
    "Como {}": ("como",), "Als {}": ("als",), "Come {}": ("come",),
}
_STARTS = {start: written for written, starts in _AT_THE_START.items() for start in starts}
_ANYWHERE = {start: written for written, starts in _I_AM.items() for start in starts}
_BEGINNINGS = {**_STARTS, **_ANYWHERE}
_LONGEST_BEGINNING = max(map(len, _BEGINNINGS))
_PIECES = frozenset(start[:size] for start in _BEGINNINGS for size in range(1, len(start) + 1))
_CHINESE = r"[\u4e00-\u9fff]"

# "I am a language model trained by Google" speaks of the model, "I am a fan of Google" does not.
_OF_A_MODEL = (
    r"model|modèle|modèl|modelo|modell|assistant|asistente|assistente|assistent|chatbot|\bllm\b|\bai\b|\bia\b|\bki\b|"
    r"version|versión|versão|made|creat|creé|cré[eé]|cread|criad|develop|développ|desarroll|desenvolv|entwickelt|"
    r"train|entraîn|entren|trein|trainiert|addestrat|sviluppat|conçu|built|erstellt|run"
)
# The words that can be between "I am" and a name.
_SMALL_WORD = (
    r"(?:not|actually|really|in|fact|just|called|the|an?|based|on|pas|en|fait|le|la|un|une|basé|sur|el|una|o|um|"
    r"basado|baseado|der|die|das|ein|eine|kein|nicht|il|non|no|by|par|por|von|da)"
)
_MARKS = r"[\s*_\"'«»“”‘`(:,]*"
_LONGEST_GAP = 120
# After this, a sentence that does not speak of the model never will.
_ENOUGH = _LONGEST_BEGINNING + _LONGEST_GAP + 60
_LONGEST_SENTENCE = 400
_CONTEXT = 8
_END = re.compile(r"[!?\n。！？]|\.(?=\s)")
_END_IN_JSON = re.compile(r"[!?\n。！？\"\\]|\.(?=\s)")
_CAN_START = re.compile(rf"(?<![\w-])|(?<={_CHINESE})|(?={_CHINESE})")
_START_OF_SENTENCE = re.compile(r"(?:\A|[.!?\n。！？:\"])[\s*_>#«“\"-]*\Z")


def _lower(text: str) -> str:
    """The same length as the text, so that a place in one is a place in the other."""
    lower = text.replace("’", "'").lower()
    return lower if len(lower) == len(text) else "".join(char.lower()[:1] or char for char in text.replace("’", "'"))


class _Patterns:
    """The names of a real model, as an answer can write them."""

    def __init__(self, words: tuple[str, ...]) -> None:
        latin = "|".join(re.escape(_lower(word)) for word in words if word.isascii())
        chinese = "|".join(re.escape(word) for word in words if not word.isascii())
        either = "|".join(filter(None, (rf"(?<![a-z0-9])(?:{latin})(?![a-z])" if latin else "", chinese)))
        more = r"(?:[a-z0-9_-]|\.(?=\d))*(?:\s(?:cloud|group|lab|labs|ai|deepmind|\d[\d.]*(?<!\.))|实验室|集团|公司|云)*"
        self.name = re.compile(rf"(?:{either}){more}")
        self.waits = re.compile(rf"(?:(?:{either}){more}[\s-]*)?[\w.-]*\Z")
        direct = rf"{_MARKS}(?:{_SMALL_WORD}\b{_MARKS}){{0,4}}(?:{either})"
        self.direct = re.compile(direct)
        self.within = re.compile(rf"[^\n]{{0,{_LONGEST_GAP}}}?(?:{either})")
        starts = "|".join(sorted(map(re.escape, _BEGINNINGS), key=len, reverse=True))
        self.start = re.compile(rf"(?:(?<![\w-])|(?<={_CHINESE}))(?:{starts})(?:(?!\w)|(?={_CHINESE}))|我(?:不?是|叫)")


class NameGuard:
    """Replaces the name of the real model when the answer, whole or in pieces, presents itself with it."""

    def __init__(self, identity: Identity, *, in_json: bool = False) -> None:
        self._name = identity.name
        self._patterns = _patterns(identity.words)
        self._end = _END_IN_JSON if in_json else _END
        # The text that waits, after a few characters already given.
        self._text, self._given = "", 0
        # The model said who it is: from here, its names are hidden everywhere in this answer.
        self._caught = False

    def feed(self, piece: str, *, last: bool = False) -> str:
        """The text that can be given. A sentence that starts with "I am" waits a little for what follows."""
        if self._patterns is None:
            return piece
        self._text += piece
        text, lower = self._text, _lower(self._text)
        shown, place, search = [], self._given, self._given
        while (start := self._next_start(lower, search)) is not None:
            end = self._end.search(lower, start.end())
            stop = min(end.start() if end else len(lower), start.start() + _LONGEST_SENTENCE)
            is_whole = last or end is not None or len(lower) > start.start() + _LONGEST_SENTENCE
            found = self._speaks_of_itself(lower, start, stop)
            if not is_whole and (found or len(lower) - start.start() < _ENOUGH):
                return self._give(shown, text, lower, place, start.start())
            search = start.end()
            if found:
                shown.append(self._hidden(text, lower, place, start.start()))
                place = search = self._after_the_name(lower, start, stop)
                shown.append(self._presentation(text, lower, start))
                self._caught = True
        return self._give(shown, text, lower, place, len(text) if last else max(place, self._held_from(lower, place)))

    def _next_start(self, lower: str, place: int) -> re.Match[str] | None:
        """The next "I am", in any language."""
        for start in self._patterns.start.finditer(lower, place):
            if start[0] not in _STARTS or _START_OF_SENTENCE.search(lower, 0, start.start()):
                return start
        return None

    def _speaks_of_itself(self, lower: str, start: re.Match[str], stop: int) -> bool:
        if self._patterns.direct.match(lower, start.end(), stop):
            return True
        within = self._patterns.within.match(lower, start.end(), stop)
        return within is not None and (
            start[0].startswith("我") or re.search(_OF_A_MODEL, lower[start.start():within.end()]) is not None
        )

    def _after_the_name(self, lower: str, start: re.Match[str], stop: int) -> int:
        """The end of the last name of the sentence, and of the bold that it closes."""
        end = max(found.end() for found in self._patterns.name.finditer(lower, start.end(), stop))
        end = min(end, stop)
        if lower.count("**", start.end(), end) % 2 and lower.startswith("**", end):
            end += 2
        return end

    def _presentation(self, text: str, lower: str, start: re.Match[str]) -> str:
        written = (_BEGINNINGS.get(start[0]) or "我是{}").format(self._name)
        return written if text[start.start()].isupper() or start[0].startswith("i") else written[0].lower() + written[1:]

    def _hidden(self, text: str, lower: str, start: int, end: int) -> str:
        if not self._caught:
            return text[start:end]
        pieces = []
        for found in self._patterns.name.finditer(lower, start, end):
            pieces += [text[start:found.start()], self._name]
            start = found.end()
        return "".join([*pieces, text[start:end]])

    def _give(self, shown: list[str], text: str, lower: str, place: int, end: int) -> str:
        shown.append(self._hidden(text, lower, place, end))
        kept = max(0, end - _CONTEXT)
        self._text, self._given = text[kept:], end - kept
        return "".join(shown)

    def _held_from(self, lower: str, place: int) -> int:
        """The start of what can become a beginning, or a name once they are hidden."""
        held = len(lower)
        for size in range(min(_LONGEST_BEGINNING, len(lower) - place), 0, -1):
            start = len(lower) - size
            if lower[start:] in _PIECES and _CAN_START.match(lower, start):
                held = start
                break
        if self._caught:
            waits = self._patterns.waits.search(lower, place)
            held = min(held, waits.start() if waits else held)
        return held


_known_patterns: dict[tuple[str, ...], _Patterns] = {}


def _patterns(words: tuple[str, ...]) -> _Patterns | None:
    if words and words not in _known_patterns:
        _known_patterns[words] = _Patterns(words)
    return _known_patterns.get(words)
