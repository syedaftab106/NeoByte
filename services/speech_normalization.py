"""Speech-only cleanup and context-aware pronunciation helpers.

The normalized value is used only by speech providers. Callers must keep the
original response for display and transcript history.
"""

from __future__ import annotations

import html
import json
import os
import re
from datetime import date
from urllib.parse import urlsplit


_SMALL = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_MONTHS = (
    "", "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
)
_ORDINALS = (
    "", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
    "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
    "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth", "twenty-first",
    "twenty-second", "twenty-third", "twenty-fourth", "twenty-fifth", "twenty-sixth",
    "twenty-seventh", "twenty-eighth", "twenty-ninth", "thirtieth", "thirty-first",
)

# Letter names make initialisms stable across provider voices. Lexical acronyms
# such as NASA are left intact so they retain their established pronunciation.
_ACRONYMS = {
    "AI": "ay eye", "AICTE": "ay eye see tee ee", "BCA": "bee see ay", "CET": "see ee tee",
    "CGPA": "see jee pee ay", "CSE": "see ess ee", "DTE": "dee tee ee", "ECE": "ee see ee",
    "EEE": "ee ee ee", "HOD": "aitch oh dee", "ID": "eye dee", "ISE": "eye ess ee",
    "JNNCE": "jay en en see ee", "KCET": "kay see ee tee", "MBA": "em bee ay", "MCA": "em see ay",
    "NAAC": "en double ay see", "NCC": "en see see", "NSS": "en ess ess", "OTP": "oh tee pee",
    "PIN": "pee eye en", "SGPA": "ess jee pee ay", "UGC": "you jee see", "USN": "you ess en",
    "VTU": "vee tee you",
}
_ACRONYM_RE = re.compile(r"\b(?:" + "|".join(sorted(_ACRONYMS, key=len, reverse=True)) + r")\b", re.I)
_LETTER_NAMES = {
    "A": "ay", "B": "bee", "C": "see", "D": "dee", "E": "ee", "F": "eff", "G": "jee",
    "H": "aitch", "I": "eye", "J": "jay", "K": "kay", "L": "ell", "M": "em", "N": "en",
    "O": "oh", "P": "pee", "Q": "cue", "R": "ar", "S": "ess", "T": "tee", "U": "you",
    "V": "vee", "W": "double you", "X": "ex", "Y": "why", "Z": "zee",
}

# Unicode ranges cover emoji planes, symbol emoji, flags, skin tones, keycaps,
# tag flags, variation selectors, and ZWJ-composed sequences.
_EMOJI_BASE = r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\u00A9\u00AE\u203C\u2049\u2122\u2139]"
_EMOJI_ELEMENT = rf"{_EMOJI_BASE}(?:[\uFE0E\uFE0F\U0001F3FB-\U0001F3FF])*(?:\u200D{_EMOJI_BASE}(?:[\uFE0E\uFE0F\U0001F3FB-\U0001F3FF])*)*"
_EMOJI_RE = re.compile(rf"(?:[#*0-9]\uFE0F?\u20E3|[\U0001F1E6-\U0001F1FF]{{2}}|{_EMOJI_ELEMENT}(?:[\U000E0020-\U000E007E]+\U000E007F)?)")

_UNITS = {
    "km": ("kilometre", "kilometres"), "kilometer": ("kilometre", "kilometres"),
    "kilometers": ("kilometre", "kilometres"), "kilometre": ("kilometre", "kilometres"),
    "kilometres": ("kilometre", "kilometres"), "m": ("metre", "metres"),
    "meter": ("metre", "metres"), "meters": ("metre", "metres"),
    "metre": ("metre", "metres"), "metres": ("metre", "metres"),
    "cm": ("centimetre", "centimetres"), "mm": ("millimetre", "millimetres"),
    "kg": ("kilogram", "kilograms"), "g": ("gram", "grams"), "mg": ("milligram", "milligrams"),
    "l": ("litre", "litres"), "ml": ("millilitre", "millilitres"),
}


def _under_thousand(value: int) -> str:
    if value < 20:
        return _SMALL[value]
    if value < 100:
        tens, rest = divmod(value, 10)
        return _TENS[tens] + (f"-{_SMALL[rest]}" if rest else "")
    hundreds, rest = divmod(value, 100)
    return f"{_SMALL[hundreds]} hundred" + (f" {_under_thousand(rest)}" if rest else "")


def _number_words(value: int) -> str:
    if value < 0:
        return "minus " + _number_words(-value)
    if value < 1000:
        return _under_thousand(value)
    for divisor, label in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if value >= divisor:
            whole, rest = divmod(value, divisor)
            return f"{_number_words(whole)} {label}" + (f" {_number_words(rest)}" if rest else "")
    return str(value)


def _decimal_words(value: str) -> str:
    whole, fraction = value.replace(",", "").split(".", 1)
    return _number_words(int(whole or "0")) + " point " + " ".join(_SMALL[int(digit)] for digit in fraction)


def _year_words(year: int) -> str:
    if 1900 <= year <= 1999:
        tail = year % 100
        return _number_words(year // 100) + (" hundred" if tail == 0 else " " + ("oh " if tail < 10 else "") + _number_words(tail))
    if 2000 <= year <= 2009:
        return "two thousand" + (" " + _number_words(year % 100) if year % 100 else "")
    if 2010 <= year <= 2099:
        tail = year % 100
        return _number_words(year // 100) + " " + ("oh " if tail < 10 else "") + _number_words(tail)
    return _number_words(year)


# Reserve one private-use character per protected phrase. There are more
# available code points than characters in a full speech request.
_PLACEHOLDER_START = 0xF0000


def _placeholder(value: str, replacements: dict[int, str]) -> str:
    token = _PLACEHOLDER_START + len(replacements)
    replacements[token] = value
    return chr(token)


def _remove_emojis(text: str) -> str:
    clean_lines = []
    for line in text.splitlines() or [text]:
        had_trailing = bool(re.search(rf"(?:{_EMOJI_RE.pattern})+\s*$", line))
        line = _EMOJI_RE.sub(" ", line)
        line = re.sub(r"[\uFE0E\uFE0F\u200D\U0001F3FB-\U0001F3FF\U000E0020-\U000E007F]", "", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        punctuation_check = line.rstrip(" *_`~\"'“”‘’)")
        if had_trailing and punctuation_check and punctuation_check[-1] not in ".!?;:":
            line += "."
        clean_lines.append(line)
    return "\n".join(clean_lines)


def _json_content(value: object) -> str:
    if isinstance(value, dict):
        ignored = {"id", "source", "sources", "url", "href", "metadata", "meta", "debug", "trace", "timestamp"}
        preferred = {"answer", "text", "message", "content", "summary", "reply", "description"}
        items = [(str(key).lower(), item) for key, item in value.items()]
        selected = [item for key, item in items if key in preferred]
        if not selected:
            selected = [item for key, item in items if key not in ignored]
        return "\n".join(part for part in (_json_content(item) for item in selected) if part)
    if isinstance(value, (list, tuple)):
        return "\n".join(part for part in (_json_content(item) for item in value) if part)
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _clean_markdown(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            text = _json_content(json.loads(stripped))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    text = html.unescape(text)
    text = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>", " ", text)
    text = re.sub(r"(?is)</?(?:p|div|br|li|h[1-6]|tr|blockquote)\b[^>]*>", "\n", text)
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^]]+)\]\((?:[^()]|\([^()]*\))*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = _remove_emojis(text)

    lines: list[str] = []
    paragraph_break = False
    for raw_line in text.splitlines() or [text]:
        line = raw_line.strip()
        if not line or re.fullmatch(r"(?:[-*_]\s*){3,}", line):
            paragraph_break = bool(lines)
            continue
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)
        line = re.sub(r"^>\s?", "", line)
        line = re.sub(r"^[-*+]\s+", "", line)
        numbered = re.match(r"^(\d+)[.)]\s+", line)
        if numbered:
            ordinal = {"1": "First", "2": "Second", "3": "Third", "4": "Fourth", "5": "Fifth"}.get(numbered.group(1))
            line = (ordinal + ". " if ordinal else "") + line[numbered.end():]
        line = re.sub(r"[*_`~#]", "", line).strip()
        if paragraph_break and lines and lines[-1] != "":
            lines.append("")
        lines.append(line)
        paragraph_break = False
    return "\n".join(lines)


def _identifier_words(value: str) -> str:
    parts = []
    for character in value:
        if character.isdigit():
            parts.append(_SMALL[int(character)])
        elif character.isalpha():
            parts.extend(_LETTER_NAMES.get(character.upper(), character).split())
    return " ".join(parts)


def _phone_words(value: str) -> str:
    raw = value.strip()
    has_plus = raw.startswith("+")
    groups = [re.sub(r"\D", "", part) for part in re.split(r"[\s().-]+", raw) if re.search(r"\d", part)]
    if has_plus and len(groups) == 1:
        digits = groups[0]
        calling_codes = ("971", "966", "977", "880", "975", "94", "91", "65", "64", "63", "62", "61", "60", "66", "49", "44", "33", "34", "39", "27", "20", "1", "7")
        code = next((item for item in calling_codes if digits.startswith(item) and len(digits) > len(item) + 6), "")
        if code:
            groups = [code, digits[len(code):]]
    groups = [part for group in groups for part in ([group[:5], group[5:]] if len(group) == 10 else [group])]
    spoken = [" ".join(_SMALL[int(digit)] for digit in group) for group in groups]
    return ("plus " if has_plus else "") + ", ".join(spoken)


def _spoken_date(day: int, month: int, year: int) -> str:
    return f"the {_ORDINALS[day]} of {_MONTHS[month]}, {_year_words(year)}"


def _spoken_domain(domain: str) -> str:
    def speak(char: str) -> str:
        if char.isdecimal():
            return _SMALL[int(char)]
        if char == "-":
            return "dash"
        return _LETTER_NAMES.get(char.upper(), char)
    return " dot ".join(" ".join(map(speak, label)) for label in domain.split(".") if label)


def _spoken_url(raw_url: str) -> str:
    try:
        parts = urlsplit(raw_url if "://" in raw_url else "https://" + raw_url)
        host = _spoken_domain(parts.hostname or "")
        if parts.port is not None:
            host += " port " + _identifier_words(str(parts.port))
    except ValueError:
        return ""
    path = " slash ".join(" ".join(piece.replace("-", " ").replace("_", " ").split()) for piece in parts.path.split("/") if piece)
    return host + (" slash " + path if path else "")


def _date_order() -> str:
    value = os.getenv("SPEECH_DATE_FORMAT", "DMY").strip().upper()
    return value if value in {"DMY", "MDY"} else "DMY"


def _normalize_date(value: str, order: str) -> str:
    try:
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", value):
            year, month, day = map(int, value.split("-"))
        else:
            first, second, year = map(int, re.split(r"[/.-]", value))
            if year < 100:
                year += 2000 if year < 50 else 1900
            month, day = (first, second) if order == "MDY" else (second, first)
        date(year, month, day)
    except (ValueError, TypeError):
        return value
    return _spoken_date(day, month, year)


def prepare_speech_text(text: str, *, normalize_numbers: bool = True) -> str:
    """Return speech-only text without changing the UI/display representation."""
    text = _clean_markdown(text)
    if not text.strip():
        return ""

    if not normalize_numbers:
        # Keep non-English numerals and pronunciation intact while still
        # removing visual-only emoji, tags, and Markdown markers.
        text = re.sub(r"(?i)(?:https?://|www\.)[^\s<>()]+", " ", text)
        text = re.sub(r"[{}\[\]<>\"“”‘’`*_#]", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    text = re.sub(r"[\U000F0000-\U000FFFFD]", " ", text)
    replacements: dict[int, str] = {}

    # Preserve email and explicitly requested web addresses as spoken groups;
    # ordinary raw URLs are hidden in speech because their links remain visible.
    url = re.compile(r"(?i)(?:https?://|www\.)[^\s<>()]+")
    def url_sub(match: re.Match[str]) -> str:
        raw_url = match.group().rstrip(".,!?;:")
        trailing_punctuation = match.group()[len(raw_url):]
        prefix = text[max(0, match.start() - 48):match.start()]
        if re.search(r"\b(?:url|web address|website(?: address)?|link)\s*(?:is|:)?\s*$", prefix, re.I):
            return _placeholder(_spoken_url(raw_url), replacements) + trailing_punctuation
        return trailing_punctuation or " "
    text = url.sub(url_sub, text)
    email = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
    def email_sub(match: re.Match[str]) -> str:
        username, domain = match.group().rsplit("@", 1)
        username = username.replace("_", " underscore ").replace("-", " dash ").replace(".", " dot ")
        if re.search(r"\d", username):
            username = _identifier_words(username)
        return _placeholder(f"{username} at {_spoken_domain(domain)}", replacements)
    text = email.sub(email_sub, text)

    # Explicitly labeled contact numbers take priority. An international +CC
    # form is also unambiguous when the number is written without a label.
    phone = re.compile(
        r"(?i)\b((?:phone|mobile|telephone|tel|contact)(?:\s+(?:number|no\.?))?|"
        r"call(?:\s+me)?(?:\s+(?:on|at))?|reach me at)\s*(?::|is|at|on)?\s*"
        r"(\+?\d[\d ().-]{6,}\d)"
    )
    def phone_sub(match: re.Match[str]) -> str:
        label = match.group(1)
        separator = match.group(0)[len(label):]
        pause = ", " if ":" in separator else " "
        return label + pause + _placeholder(_phone_words(match.group(2)), replacements)
    text = phone.sub(phone_sub, text)
    text = re.sub(r"(?<![\w])\+\d[\d ().-]{6,}\d", lambda m: _placeholder(_phone_words(m.group()), replacements), text)

    # Labeled IDs/codes and mixed letter-digit identifiers are spelled as
    # characters. Quantities without identifier context remain cardinal.
    labels = re.compile(
        r"(?i)\b(?P<label>otp|pin|verification(?:\s+code)?|roll(?:\s+(?:number|no\.?))?|"
        r"registration(?:\s+(?:number|no\.?))?|reg\s+no\.?|student\s+id|id(?:\s+(?:number|no\.?))?|"
        r"identifier|account(?:\s+(?:number|no\.?))?|reference(?:\s+(?:number|no\.?))?|"
        r"serial(?:\s+(?:number|no\.?))?|subject\s+code|course\s+code|model|room)"
        r"(?=\s|:|#|$)\s*(?:is|:|number|no\.?|#)?\s*"
        r"(?P<value>[A-Za-z0-9][A-Za-z0-9/-]*)"
    )
    label_spoken = {
        "otp": "O T P,", "pin": "P I N,", "verification": "Verification code,",
        "verification code": "Verification code,", "roll": "Roll number,", "roll number": "Roll number,",
        "roll no": "Roll number,", "registration": "Registration number,", "registration number": "Registration number,",
        "registration no": "Registration number,", "reg no": "Registration number,", "student id": "Student ID,",
        "id": "ID,", "id number": "ID number,", "id no": "ID number,", "identifier": "Identifier,",
        "account": "Account number,", "account number": "Account number,", "account no": "Account number,",
        "reference": "Reference number,", "reference number": "Reference number,", "reference no": "Reference number,",
        "serial": "Serial number,", "serial number": "Serial number,", "serial no": "Serial number,",
        "subject code": "Subject code,", "course code": "Course code,", "model": "Model", "room": "Room",
    }
    def code_sub(match: re.Match[str]) -> str:
        label = re.sub(r"\s+", " ", match.group("label").lower()).replace(".", "")
        value = match.group("value")
        if value.isalpha() and not value.isupper():
            return match.group()
        if label == "room":
            if re.match(r"\s+years?\s+old\b", text[match.end():], re.I):
                return match.group()
            if value.isdigit() and len(value) == 3 and value[1] == "0":
                spoken = _SMALL[int(value[0])] + " oh " + _SMALL[int(value[-1])]
            elif value.isdigit():
                spoken = _number_words(int(value))
            else:
                return match.group()
        else:
            spoken = _identifier_words(value)
        return label_spoken.get(label, match.group("label")) + " " + _placeholder(spoken, replacements)
    text = labels.sub(code_sub, text)
    text = re.sub(
        r"\b(?=[A-Z0-9/-]*[A-Z])(?=[A-Z0-9/-]*\d)[A-Z0-9]+(?:[-/][A-Z0-9]+)*\b",
        lambda m: _placeholder(_identifier_words(m.group()), replacements), text,
    )

    # Convert arithmetic before the numeric tokens are protected. This avoids
    # silently dropping operators while leaving their operand meanings intact.
    numeric = r"\d+(?:,\d{2,3})*(?:\.\d+)?"
    operators = {"+": "plus", "×": "times", "÷": "divided by", "=": "equals", "−": "minus", "-": "minus"}
    expression = re.compile(rf"(?<![\w]){numeric}(?:\s*(?:\+|×|÷|=|−)\s*{numeric}|\s+-\s+{numeric})+(?![\w])")
    def arithmetic(match: re.Match[str]) -> str:
        tokens = re.findall(rf"{numeric}|[+×÷=−-]", match.group())
        words = []
        for token in tokens:
            if token in operators:
                words.append(operators[token])
            else:
                words.append(_decimal_words(token) if "." in token else _number_words(int(token.replace(",", ""))))
        return _placeholder(" ".join(words), replacements)
    text = expression.sub(arithmetic, text)
    def comparison(match: re.Match[str]) -> str:
        left, symbol, right = match.group(1), match.group(2), match.group(3)
        left_words = _decimal_words(left) if "." in left else _number_words(int(left.replace(",", "")))
        right_words = _decimal_words(right) if "." in right else _number_words(int(right.replace(",", "")))
        relation = {">": "is greater than", "<": "is less than", "≥": "is greater than or equal to", "≤": "is less than or equal to"}[symbol]
        return _placeholder(f"{left_words} {relation} {right_words}", replacements)
    text = re.sub(rf"(?<![\w])({numeric})\s*(≥|≤|>|<)\s*({numeric})(?![\w])", comparison, text)

    # Clock times and dates are parsed before currency, measures, and counts.
    def clock_words(hour_text: str, minute_text: str, meridiem_text: str = "") -> str:
        hour, minute, meridiem = int(hour_text), int(minute_text), meridiem_text.lower()
        if meridiem:
            if hour == 12 and minute == 0:
                phrase = "noon" if meridiem.startswith("p") else "midnight"
            else:
                phrase = _number_words(hour % 12 or 12) + (" o'clock" if minute == 0 else (" oh " if minute < 10 else " ") + _number_words(minute))
                phrase += " p m" if meridiem.startswith("p") else " a m"
        elif hour == 0 and minute == 0:
            phrase = "midnight"
        else:
            phrase = _number_words(hour) + (" o'clock" if minute == 0 else (" oh " if minute < 10 else " ") + _number_words(minute))
        return phrase
    text = re.sub(r"(?i)\b(1[0-2]|0?[1-9]):([0-5]\d)\s*([ap])\.?\s*m(?![a-z])", lambda m: _placeholder(clock_words(m.group(1), m.group(2), m.group(3)), replacements), text)
    text = re.sub(r"(?<![\w/])([01]?\d|2[0-3]):([0-5]\d)(?!\d)", lambda m: _placeholder(clock_words(m.group(1), m.group(2)), replacements), text)

    order = _date_order()
    numeric_date = re.compile(r"(?<!\d)\d{4}-\d{1,2}-\d{1,2}(?!\d)|(?<!\d)\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}(?!\d)")
    text = numeric_date.sub(lambda m: _placeholder(_normalize_date(m.group(), order), replacements), text)
    month_pattern = "|".join(_MONTHS[1:])
    def named_date(day_text: str, month_text: str, year_text: str) -> str:
        day, year = int(day_text), int(year_text)
        month = next(index for index, name in enumerate(_MONTHS) if name.lower() == month_text.lower())
        try:
            date(year, month, day)
        except ValueError:
            return ""
        return _spoken_date(day, month, year)
    dmy = re.compile(rf"(?i)\b(\d{{1,2}})\s+({month_pattern})\s+(\d{{4}})\b")
    mdy = re.compile(rf"(?i)\b({month_pattern})\s+(\d{{1,2}}),?\s+(\d{{4}})\b")
    text = dmy.sub(lambda m: _placeholder(named_date(m.group(1), m.group(2), m.group(3)) or m.group(), replacements), text)
    text = mdy.sub(lambda m: _placeholder(named_date(m.group(2), m.group(1), m.group(3)) or m.group(), replacements), text)

    # Currency and measurements preserve units; percentages and fractions keep
    # the mathematical meaning rather than being read digit-by-digit.
    currencies = {"₹": "rupee", "INR": "rupee", "$": "dollar", "USD": "dollar", "£": "pound", "GBP": "pound", "€": "euro", "EUR": "euro"}
    currency = re.compile(r"(?i)(₹|\bINR\b|\$|\bUSD\b|£|\bGBP\b|€|\bEUR\b)\s*(\d+(?:,\d{2,3})*(?:\.\d{1,2})?)")
    def currency_sub(match: re.Match[str]) -> str:
        raw = match.group(2).replace(",", "")
        whole, dot, fraction = raw.partition(".")
        unit = currencies[match.group(1).upper() if match.group(1).isalpha() else match.group(1)]
        value = int(whole)
        phrase = f"{_number_words(value)} {unit if value == 1 else unit + 's'}"
        if dot and int(fraction or "0"):
            minor = "paise" if unit == "rupee" else "cents"
            phrase += f" and {_number_words(int(fraction.ljust(2, '0')))} {minor}"
        return _placeholder(phrase, replacements)
    text = currency.sub(currency_sub, text)

    unit_alternation = "|".join(sorted(_UNITS, key=len, reverse=True))
    def measure(match: re.Match[str]) -> str:
        raw, unit_key = match.group(1), match.group(2).lower()
        number = float(raw.replace(",", ""))
        spoken = _decimal_words(raw) if "." in raw else _number_words(int(number))
        singular, plural = _UNITS[unit_key]
        return _placeholder(f"{spoken} {singular if number == 1 else plural}", replacements)
    text = re.sub(rf"(?i)\b(\d+(?:,\d{{2,3}})*(?:\.\d+)?)\s*({unit_alternation})\b", measure, text)
    text = re.sub(r"(?i)(\d+(?:\.\d+)?)\s*°\s*C\b", lambda m: _placeholder((_decimal_words(m.group(1)) if "." in m.group(1) else _number_words(int(m.group(1)))) + " degrees Celsius", replacements), text)
    text = re.sub(r"(?i)(\d+(?:\.\d+)?)\s*°\s*F\b", lambda m: _placeholder((_decimal_words(m.group(1)) if "." in m.group(1) else _number_words(int(m.group(1)))) + " degrees Fahrenheit", replacements), text)

    def percent(match: re.Match[str]) -> str:
        raw = match.group(1).replace(",", "")
        phrase = _decimal_words(raw) if "." in raw else _number_words(int(raw))
        return _placeholder(phrase + " percent", replacements)
    text = re.sub(r"\b(\d+(?:,\d{2,3})*(?:\.\d+)?)\s*%", percent, text)
    text = re.sub(r"\b(\d+(?:,\d{2,3})*)\s*/\s*(\d+(?:,\d{2,3})*)\b", lambda m: _placeholder(f"{_number_words(int(m.group(1).replace(',', '')))} out of {_number_words(int(m.group(2).replace(',', '')))}", replacements), text)

    # Preserve the end of an academic year range before processing negatives.
    text = re.sub(
        r"\b((?:19|20)\d{2})[-–]((?:19|20)\d{2}|\d{2})\b",
        lambda m: _placeholder(f"{_year_words(int(m[1]))} to {_year_words(int(m[2]))}", replacements),
        text,
    )

    # Only treat a four-digit number as a year when nearby wording indicates
    # time. Bare four-digit codes/counts keep their normal numeric reading.
    def year_sub(match: re.Match[str]) -> str:
        before = text[max(0, match.start() - 48):match.start()]
        after = text[match.end():match.end() + 32]
        context = bool(re.search(r"\b(?:in|during|since|from|after|before|until|by|year)\s+(?:the\s+)?(?:academic\s+)?$", before, re.I))
        context = context or bool(re.match(r"\s*(?:academic|school|calendar)\s+year\b", after, re.I))
        value = int(match.group())
        spoken = _year_words(value) if context else _number_words(value)
        return _placeholder(spoken, replacements)
    text = re.sub(r"\b(?:19|20)\d{2}\b", year_sub, text)

    # Remaining numbers are ordinary quantities/decimals. Negative quantities
    # are spoken as minus; phone/code labels have already taken priority.
    text = re.sub(r"(?<![\w.])-\s*(\d+(?:,\d{2,3})*(?:\.\d+)?)", lambda m: _placeholder("minus " + (_decimal_words(m.group(1)) if "." in m.group(1) else _number_words(int(m.group(1).replace(',', '')))), replacements), text)
    text = re.sub(r"\b\d+(?:,\d{2,3})*\.\d+\b", lambda m: _placeholder(_decimal_words(m.group()), replacements), text)
    text = re.sub(r"\b\d+(?:,\d{2,3})*\b", lambda m: _placeholder(_number_words(int(m.group().replace(",", ""))), replacements), text)

    # Expand academic abbreviations in the speech-only copy. The display text
    # and source names/qualifications remain unchanged.
    text = re.sub(r"(?i)\bPh\.\s*D\.s\b", "Doctor of Philosophy degrees", text)
    text = re.sub(r"(?i)\bPh\.\s*D\.?(?![a-z])", "Doctor of Philosophy", text)
    text = re.sub(r"(?i)\bM\.\s*Tech\.?(?![a-z])", "Master of Technology", text)
    text = re.sub(r"(?i)\bM\.\s*E\.?(?![a-z])", "Master of Engineering", text)
    text = re.sub(r"(?i)\bB\.\s*E\.?(?![a-z])", "Bachelor of Engineering", text)
    text = re.sub(r"(?i)\bM\.\s*Sc\.?(?![a-z])\s*\(Engg\.\)", "Master of Science in Engineering", text)
    text = re.sub(r"(?i)\bAsst\.?(?![a-z])", "Assistant", text)
    text = re.sub(r"(?i)\bAssoc\.?(?![a-z])", "Associate", text)
    text = re.sub(r"(?i)\bEngg\.?(?![a-z])", "Engineering", text)
    text = re.sub(r"(?i)\bElecs\.?(?![a-z])", "Electronics", text)
    text = re.sub(r"(?i)\bD\.\s*&\s*C\.\s*E\.?(?![a-z])", "dee and see ee", text)
    text = re.sub(r"(?i)\bD\.\s*E\.\s*&\s*C\.\s*E\.?(?![a-z])", "dee ee and see ee", text)
    text = re.sub(r"(?i)\be\.g\.\s*", "for example ", text)
    text = re.sub(r"(?i)\bi\.e\.\s*", "that is ", text)

    # Dotted initials in names and qualifications are spoken as letter names,
    # not punctuation. This also covers J.O.C., I.T.I., and C.M.S.
    def speak_dotted_initials(match: re.Match[str]) -> str:
        letters = re.findall(r"([A-Za-z])\.", match.group())
        spoken = " ".join(_LETTER_NAMES.get(letter.upper(), letter) for letter in letters)
        if match.group().endswith((" ", "\t", "\n")):
            spoken += " "
        tail = text[match.end():]
        if match.group().endswith(".") and (not tail.strip() or re.match(r"\s*[!?](?:\s|$)", tail)):
            spoken += "."
        return spoken

    text = re.sub(r"(?<![A-Za-z])(?:[A-Za-z]\.\s*){2,6}", speak_dotted_initials, text)

    # Abbreviated subject-area labels such as "C S & E" and "L S & E" are
    # initialisms too; pronounce the letters while retaining their meaning.
    def speak_area_initials(match: re.Match[str]) -> str:
        letters = [match.group(i).upper() for i in (1, 2, 3)]
        return f"{_LETTER_NAMES[letters[0]]} {_LETTER_NAMES[letters[1]]} and {_LETTER_NAMES[letters[2]]}"

    text = re.sub(r"\b([A-Z])\s+([A-Z])\s*&\s*([A-Z])\b", speak_area_initials, text)

    text = _ACRONYM_RE.sub(lambda m: _ACRONYMS[m.group().upper()], text)
    text = re.sub(r"(?i)\bDr\.\s*", "Doctor ", text)
    text = re.sub(r"(?i)\bMr\.\s*", "Mister ", text)
    text = re.sub(r"(?i)\bMrs\.\s*", "Missus ", text)
    text = re.sub(r"(?i)\bMs\.\s*", "Miss ", text)
    text = re.sub(r"(?i)\bProf\.\s*", "Professor ", text)
    def etcetera(match: re.Match[str]) -> str:
        tail = text[match.end():]
        sentence_end = not tail.strip() or bool(re.match(r"\s+[A-Z]", tail))
        return "etcetera." if sentence_end else "etcetera"
    text = re.sub(r"(?i)\betc\.", etcetera, text)

    text = text.translate(replacements)

    text = text.replace("&", " and ").replace("—", ", ").replace("–", " to ")
    text = re.sub(r"([!?.,;])\1+", r"\1", text)
    text = re.sub(r"[:|\\]+", ", ", text)
    text = re.sub(r"[{}\[\]<>\"“”‘’`*_#]", " ", text)
    text = re.sub(r"(?<!\d)/(?!\d)", " ", text)
    text = re.sub(r"\s+([,.!?;])", r"\1", text)
    text = re.sub(r"([,.!?;])(?=\S)", r"\1 ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()
