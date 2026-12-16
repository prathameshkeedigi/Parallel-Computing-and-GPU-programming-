"""Download selected papers (USENIX open-access pages or arXiv) into papers/<ID>.pdf; record source URL."""
import re, sys, time, json, urllib.request
OUT = sys.argv[1]
UA = {"User-Agent": "Mozilla/5.0 (course-literature-survey)"}
P = {
 "P01": ("usenix", "osdi21", "qiao"),            # Pollux
 "P02": ("usenix", "nsdi21", "hwang"),           # AFS: Elastic Resource Sharing
 "P03": ("arxiv", "2108.03645"),                 # ONES
 "P04": ("arxiv", "2112.13354"),                 # MARL cluster scheduling
 "P05": ("arxiv", "2306.14086"),                 # Mirage
 "P06": ("usenix", "nsdi23", "zheng"),           # Shockwave
 "P07": ("arxiv", "2403.18545"),                 # OEF
 "P08": ("arxiv", "2512.10271"),                 # Hybrid learning heterogeneous
 "P09": ("usenix", "osdi22", "mohan"),           # Synergy
 "P10": ("usenix", "atc23", "weng"),             # FGD
 "P11": ("arxiv", "2303.13803"),                 # MuxFlow
 "P12": ("arxiv", "2109.01313"),                 # Helios
 "P13": ("usenix", "nsdi22", "weng"),            # MLaaS in the wild
 "P14": ("arxiv", "2312.12621"),                 # Blox
 "F01": ("usenix", "osdi18", "xiao"),            # Gandiva
 "F02": ("usenix", "nsdi19", "gu"),              # Tiresias
 "F03": ("usenix", "atc19", "jeon"),             # Philly
 "F04": ("usenix", "nsdi20", "mahajan"),         # Themis
 "F05": ("usenix", "osdi20", "narayanan-deepak"),# Gavel
 "S01": ("arxiv", "2205.11913"),                 # Ye et al. survey (arXiv version)
}
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90).read()
src = {}
only = sys.argv[2:] or list(P)
for pid in only:
    s = P[pid]
    try:
        if s[0] == "arxiv":
            page = f"https://arxiv.org/abs/{s[1]}"; pdf = f"https://arxiv.org/pdf/{s[1]}"
            title = re.search(rb'<meta name="citation_title" content="([^"]+)"', get(page)).group(1).decode()
        else:
            page = f"https://www.usenix.org/conference/{s[1]}/presentation/{s[2]}"
            html = get(page)
            title = re.search(rb"<h1[^>]*>(.*?)</h1>", html, re.S).group(1).decode(errors="ignore").strip()
            links = [l.decode() for l in re.findall(rb'href="(https://(?:www\.usenix\.org/system/files|files\.usenix\.org/s3fs-public/cdn)/[^"]+\.pdf)"', html)]
            links = [l for l in links if "slides" not in l and "poster" not in l]
            pdf = links[0]
        data = get(pdf)
        assert data[:4] == b"%PDF", "not a PDF"
        open(f"{OUT}/{pid}.pdf", "wb").write(data)
        src[pid] = {"page": page, "pdf": pdf, "page_title": re.sub(r"<[^>]+>", "", title)}
        print(pid, "OK", len(data) // 1024, "KB |", src[pid]["page_title"][:80], flush=True)
    except Exception as e:
        print(pid, "FAIL", e, flush=True)
    time.sleep(3)
prev = {}
try: prev = json.load(open(f"{OUT}/_sources.json"))
except Exception: pass
prev.update(src); json.dump(prev, open(f"{OUT}/_sources.json", "w"), indent=1)
