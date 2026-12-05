"""GSTIN (Goods and Services Tax Identification Number) checks.

A GSTIN has 15 characters:

    27 AAPFU0939F 1 Z V
    |  |          | | `- check digit (mod-36 over the first 14 characters)
    |  |          | `--- always "Z" (reserved)
    |  |          `----- entity code: 1-9 then A-Z (registration number under the same PAN)
    |  `---------------- PAN of the holder: 5 letters, 4 digits, 1 letter
    `------------------- state code
"""

from __future__ import annotations

import random
import re
import string

_CHARS = string.digits + string.ascii_uppercase  # value of a character = its index

STATE_CODES: dict[str, str] = {
    "01": "Jammu and Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "25": "Daman and Diu",  # merged into 26 in 2020; older GSTINs still carry 25
    "26": "Dadra and Nagar Haveli and Daman and Diu",
    "27": "Maharashtra",
    "28": "Andhra Pradesh (Old)",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman and Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh",
    "38": "Ladakh",
    "97": "Other Territory",
    "99": "Centre Jurisdiction",
}

# States a generated invoice may use (excludes retired / special codes).
_ACTIVE_STATES = [c for c in STATE_CODES if c not in {"25", "28", "97", "99"}]

_NAME_TO_CODE = {name.lower(): code for code, name in STATE_CODES.items()}
_NAME_TO_CODE["andhra pradesh"] = "37"

# 4th PAN character: type of holder (Person, Company, HUF, Firm, AOP, Trust, BOI,
# Local authority, artificial Juridical person, Government).
_PAN_HOLDER_TYPES = "PCHFATBLJG"
_PAN_RE = re.compile(rf"^[A-Z]{{3}}[{_PAN_HOLDER_TYPES}][A-Z][0-9]{{4}}[A-Z]$")


def check_digit(first14: str) -> str:
    """Mod-36 check digit used by GSTN, computed over the first 14 characters."""
    total = 0
    for i, ch in enumerate(first14.upper()):
        product = _CHARS.index(ch) * (2 if i % 2 else 1)
        total += product // 36 + product % 36
    return _CHARS[(36 - total % 36) % 36]


def gstin_problems(gstin: str) -> list[str]:
    """Return problem codes; an empty list means the GSTIN is valid.

    Codes: length, charset, state_code, pan, entity, z, check_digit.
    """
    g = (gstin or "").strip().upper()
    if len(g) != 15:
        return ["length"]
    if any(ch not in _CHARS for ch in g):
        return ["charset"]

    problems = []
    if g[:2] not in STATE_CODES:
        problems.append("state_code")
    if not _PAN_RE.match(g[2:12]):
        problems.append("pan")
    if g[12] == "0":
        problems.append("entity")
    if g[13] != "Z":
        problems.append("z")
    if check_digit(g[:14]) != g[14]:
        problems.append("check_digit")
    return problems


def is_valid_gstin(gstin: str) -> bool:
    return not gstin_problems(gstin)


def state_code_of(place: str | None) -> str | None:
    """Map a place of supply ("29", "29-Karnataka", "Karnataka", "Delhi (07)") to a code."""
    if not place:
        return None
    m = re.search(r"\b(\d{2})\b", place)
    if m and m.group(1) in STATE_CODES:
        return m.group(1)
    name = re.sub(r"[^a-z ]", " ", place.lower())
    name = " ".join(name.split())
    return _NAME_TO_CODE.get(name)


def generate_gstin(rng: random.Random, state_code: str | None = None) -> str:
    """A syntactically valid, made-up GSTIN (for synthetic invoices only)."""
    state = state_code or rng.choice(_ACTIVE_STATES)
    letters = string.ascii_uppercase
    pan = (
        "".join(rng.choice(letters) for _ in range(3))
        + rng.choice(_PAN_HOLDER_TYPES)
        + rng.choice(letters)
        + "".join(rng.choice(string.digits) for _ in range(4))
        + rng.choice(letters)
    )
    entity = rng.choice("123456789")
    body = f"{state}{pan}{entity}Z"
    return body + check_digit(body)
