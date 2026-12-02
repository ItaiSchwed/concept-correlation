"""Download the public humor datasets of DESIGN_MULTITASK.md into adapter_speed/data/external/<name>/.

Run it somewhere with direct internet access (off the corporate VPN/proxy). Python standard library only.

  python3 adapter_speed/data/download_external.py              # everything (skips files already there)
  python3 adapter_speed/data/download_external.py --list       # show what would be fetched
  python3 adapter_speed/data/download_external.py --only humicroedit,semeval2017_puns
  python3 adapter_speed/data/download_external.py --no-proxy   # ignore HTTP(S)_PROXY from the environment
  python3 adapter_speed/data/download_external.py --max-mb 2000  # allow bigger New Yorker parquet files

Writes external/MANIFEST.json (url, bytes, sha256, status, license as stated by the source). Exit code 1 if any item failed.
Not downloaded: UR-FUNNY (Dropbox pickle only, no direct URL). The folder is gitignored; check each license before use.
"""
import argparse
import hashlib
import json
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parent / "external"
HF = "https://huggingface.co"
GH_RAW = "https://raw.githubusercontent.com"
SOURCES = [
    {"name": "humicroedit", "urls": ["https://cs.rochester.edu/u/nhossain/semeval-2020-task-7-dataset.zip"],
     "file": "semeval-2020-task-7-dataset.zip", "extract": "zip", "license": "not stated"},
    {"name": "unfun_paper_repo", "file": "unfun_paper_repo.tar.gz", "extract": "tar", "license": "not stated",
     "urls": ["https://codeload.github.com/zacharyhorvitz/Getting-Serious-With-LLMs/tar.gz/refs/heads/main",
              "https://codeload.github.com/zacharyhorvitz/Getting-Serious-With-LLMs/tar.gz/refs/heads/master"]},
    {"name": "unfun_epfl_sql", "urls": ["https://github.com/epfl-dlab/unfun/raw/master/data/unfun_2023-02-02.sql.gz"],
     "file": "unfun_2023-02-02.sql.gz", "extract": None, "license": "not stated"},
    {"name": "semeval2017_puns", "urls": ["https://alt.qcri.org/semeval2017/task7/data/uploads/semeval2017_task7.tar.xz"],
     "file": "semeval2017_task7.tar.xz", "extract": "tar", "license": "CC BY-NC (official task page)"},
    {"name": "semeval2017_puns_hf_test",
     "urls": [f"{HF}/datasets/frostymelonade/SemEval2017-task7-pun-detection/resolve/main/heterographic-and-homographic-test.json"],
     "file": "heterographic-and-homographic-test.json", "extract": None, "license": "cc (HF metadata)"},
    {"name": "reddit_jokes", "urls": [f"{GH_RAW}/taivop/joke-dataset/master/reddit_jokes.json"], "file": "reddit_jokes.json",
     "extract": None, "license": "research use, no ownership claim, avoid commercial use (repo README)"},
    {"name": "short_jokes", "urls": [f"{GH_RAW}/amoudgl/short-jokes-dataset/master/shortjokes.csv"], "file": "shortjokes.csv",
     "extract": None, "license": "Open Database (Kaggle) / GPL-2.0 (repo)"},
    {"name": "colbert_humor", "urls": [f"{HF}/datasets/CreativeLang/ColBERT_Humor_Detection/resolve/main/dataset.csv"],
     "file": "dataset.csv", "extract": None, "license": "cc-by-2.0"},
    {"name": "hahackathon", "urls": [f"{HF}/datasets/hfht/SemEval-2021-Task-7-Jokes/resolve/main/hahackathon_train.csv"],
     "file": "hahackathon_train.csv", "extract": None, "license": "not stated"},
]
NYCC_REPO = "jmhessel/newyorker_caption_contest"  # parquet files include the cartoon images: can be large


def make_opener(no_proxy):
    handlers = [urllib.request.ProxyHandler({})] if no_proxy else []
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", "humor-dataset-downloader/1.0")]
    return opener


def nycc_sources(opener, max_bytes):
    """New Yorker Caption Contest: every parquet file of the HF repo under the size limit (the API lists the sizes)."""
    with opener.open(f"{HF}/api/datasets/{NYCC_REPO}/tree/main?recursive=true", timeout=60) as response:
        files = [f for f in json.load(response) if f["path"].endswith(".parquet")]
    out = []
    for f in files:
        item = {"name": "newyorker_caption_contest", "file": f["path"].replace("/", "__"), "extract": None,
                "urls": [f"{HF}/datasets/{NYCC_REPO}/resolve/main/{f['path']}"], "license": "annotations CC-BY-4.0",
                "size": f.get("size")}
        if f.get("size") and f["size"] > max_bytes:
            item["skip"] = f"{f['size'] / 1e6:.0f} MB > --max-mb limit"
        out.append(item)
    return out


def download(opener, urls, dest, retries=3):
    """First URL that works wins; atomic write through .part; returns the URL used."""
    last = None
    for url in urls:
        for attempt in range(retries):
            try:
                with opener.open(url, timeout=120) as response, open(dest.with_suffix(dest.suffix + ".part"), "wb") as handle:
                    while chunk := response.read(1 << 20):
                        handle.write(chunk)
                dest.with_suffix(dest.suffix + ".part").replace(dest)
                return url
            except Exception as error:  # noqa: BLE001 - report and retry, then try the next URL
                last = f"{url}: {error}"
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(last)


def unpack(path, kind):
    target = path.parent / "unpacked"
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            archive.extractall(target)
    elif kind == "tar":
        with tarfile.open(path) as archive:
            if hasattr(tarfile, "data_filter"):  # Python 3.12+ and recent 3.8-3.11 patch releases
                archive.extractall(target, filter="data")  # refuses absolute paths and links outside the target
            else:
                archive.extractall(target)  # older Python: only run this on the sources listed above


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(opener, source, force):
    folder = OUT / source["name"]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / source["file"]
    record = {"name": source["name"], "file": str(dest.relative_to(OUT)), "license": source["license"]}
    if source.get("skip"):
        return {**record, "status": f"skipped: {source['skip']}"}
    try:
        if force or not dest.exists() or dest.stat().st_size == 0:
            record["url"] = download(opener, source["urls"], dest)
            record["status"] = "downloaded"
        else:
            record["status"] = "already there"
        if source["extract"] and (force or record["status"] == "downloaded" or not (folder / "unpacked").exists()):
            unpack(dest, source["extract"])
        record.update(bytes=dest.stat().st_size, sha256=sha256(dest))
    except Exception as error:  # noqa: BLE001
        record["status"] = f"FAILED: {error}"
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="comma-separated source names")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--max-mb", type=int, default=300, help="size limit for each New Yorker parquet file")
    args = parser.parse_args()
    opener = make_opener(args.no_proxy)
    sources = list(SOURCES)
    try:
        sources += nycc_sources(opener, args.max_mb * 1_000_000)
    except Exception as error:  # noqa: BLE001
        print(f"could not list the New Yorker files ({error}); continuing without them")
    if args.only:
        wanted = set(args.only.split(","))
        sources = [s for s in sources if s["name"] in wanted]
    if args.list:
        for s in sources:
            print(f"{s['name']:28s} {s['urls'][0]}" + (f"   [skip: {s['skip']}]" if s.get("skip") else ""))
        return 0
    OUT.mkdir(exist_ok=True)
    records = []
    for s in sources:
        print(f"-> {s['name']} / {s['file']}", flush=True)
        records.append(fetch(opener, s, args.force))
        print(f"   {records[-1]['status']}  {records[-1].get('bytes', '')}", flush=True)
    (OUT / "MANIFEST.json").write_text(json.dumps({"downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"), "items": records}, indent=2))
    failed = [r for r in records if r["status"].startswith("FAILED")]
    print(f"\n{len(records) - len(failed)} ok, {len(failed)} failed. Manifest: {OUT / 'MANIFEST.json'}")
    for r in failed:
        print("  FAILED", r["name"], r["status"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
