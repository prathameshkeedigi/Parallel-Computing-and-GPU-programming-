"""Targeted extraction from a converted paper Markdown file (with page markers).
Modes: card | grep <regex> [cap] | page <n> [chars]"""
import re, sys
path, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "card")
txt = open(path, encoding="utf-8").read()
parts = re.split(r"\*\*\[Page (\d+)\]\*\*", txt)
P = [(int(parts[i]), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]

def clean(s): return re.sub(r"\s+", " ", re.sub(r"[*_`#]|<!--.*?-->|<br>|</?sup>|</?sub>", " ", s)).strip()
def sents(t): return re.split(r"(?<=[.!?])\s+(?=[A-Z(])", clean(t))

def show(title, pat, cap, maxlen=300):
    print(f"\n### {title}")
    n = 0
    for pg, t in P:
        if re.search(r"^\s*(References|REFERENCES|Bibliography)\s*$", t, re.M) and n > 0:
            pass
        for s in sents(t):
            if re.search(pat, s, re.I) and len(s) > 25:
                print(f"[p{pg}] {s[:maxlen]}"); n += 1
                if n >= cap: return

if mode == "card":
    first = clean(" ".join(t for pg, t in P[:3]))
    end = r"(?=\s(1\s+Introduction|I\.\s*INTRODUCTION|1\.\s*Introduction|Index Terms|CCS Concepts|Keywords|ACM Reference))"
    m = re.search(r"Abstract[\s.:—-]*(.{200,1800}?)" + end, first, re.I | re.S)
    print("### ABSTRACT\n" + (m.group(1) if m else first[:1500]))
    show("RESULTS", r"(\d+(\.\d+)?\s?(%|×|x\b|times))", 16, 280)
    show("SETUP", r"(trace|testbed|simulat|baseline|we compare)", 9, 260)
    show("LIMITS", r"(limitation|future work|we leave|does not (consider|support|handle)|do not (consider|support|handle)|assum(e|es|ption))", 6, 260)
elif mode == "grep":
    show("GREP " + sys.argv[3], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 12, 420)
elif mode == "page":
    n = int(sys.argv[3]); c = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
    for pg, t in P:
        if pg == n: print(clean(t)[:c])
