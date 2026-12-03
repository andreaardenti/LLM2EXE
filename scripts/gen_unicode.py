"""
Genera src/unicode_tables.h: intervalli di codepoint per le categorie Unicode
usate dal pre-tokenizer (lettere \\p{L}, numeri \\p{N}, segni combinanti \\p{M}).
Usa il database Unicode incluso in Python (unicodedata).

uso: python scripts/gen_unicode.py
"""
import os
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "src", "unicode_tables.h")

CLASS = {"L": 1, "N": 2, "M": 3}


def main() -> None:
    ranges = []
    cur = None  # [start, end, cls]
    for cp in range(0x110000):
        cls = CLASS.get(unicodedata.category(chr(cp))[0], 0)
        if cur and cls == cur[2] and cp == cur[1] + 1:
            cur[1] = cp
            continue
        if cur and cur[2]:
            ranges.append(tuple(cur))
        cur = [cp, cp, cls]
    if cur and cur[2]:
        ranges.append(tuple(cur))

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("/* Generato da scripts/gen_unicode.py - non modificare a mano.\n")
        f.write(f" * Unicode {unicodedata.unidata_version} (Python {sys.version.split()[0]}).\n")
        f.write(" * cls: 1 = lettera (L), 2 = numero (N), 3 = segno combinante (M) */\n")
        f.write("#pragma once\n#include <stdint.h>\n\n")
        f.write("typedef struct { uint32_t first, last; uint8_t cls; } ucat_range;\n\n")
        f.write(f"#define UCAT_N_RANGES {len(ranges)}\n")
        f.write("static const ucat_range UCAT_RANGES[UCAT_N_RANGES] = {\n")
        for a, b, c in ranges:
            f.write(f"    {{0x{a:X}, 0x{b:X}, {c}}},\n")
        f.write("};\n")
    print(f"{len(ranges)} intervalli scritti in {OUT} (Unicode {unicodedata.unidata_version})")


if __name__ == "__main__":
    main()
