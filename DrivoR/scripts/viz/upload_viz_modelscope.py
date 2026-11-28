#!/usr/bin/env python3
"""Upload local archives into one folder of a ModelScope dataset repo, check every uploaded file remotely
(size + sha256), and only then upload a README.md for the folder.

Same flow as Cosmos3forMultiGT/README_LAUNCH.md (upload -> remote size/sha256 check -> README.md), except that no
token is ever passed on a command line or printed: authentication is the cached `modelscope login` session in
~/.modelscope/credentials (or MODELSCOPE_API_TOKEN, which the SDK reads itself). Re-running skips files whose
remote size and sha256 already match.

usage: /opt/venv/bin/python upload_viz_modelscope.py --folder NAME --readme INTRO.md FILE [FILE ...]
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

# ModelScope is reachable directly; the machine's SOCKS proxy refuses it (upload_parts.sh unsets these too).
for key in ("ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "all_proxy", "https_proxy", "http_proxy"):
    os.environ.pop(key, None)

from modelscope.hub.api import HubApi, ModelScopeConfig  # noqa: E402

VISIBILITY = {1: "private", 3: "internal", 5: "public"}


def sha256_of(path):
    """Reuse `<file>.sha256` (sha256sum format) when it is newer than the file, else hash the file."""
    side = Path(f"{path}.sha256")
    if side.exists() and side.stat().st_mtime >= path.stat().st_mtime:
        return side.read_text().split()[0]
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(64 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def remote_files(api, repo, folder, page_size=100):
    """All files under `folder` (full repo paths). The listing is paginated, and a listing from the repo root would
    stop after the first page, so list only our folder and walk every page. A missing folder lists as empty."""
    found, page = {}, 1
    while True:
        batch = api.get_dataset_files(repo, root_path=folder, recursive=True, page_number=page, page_size=page_size)
        found.update((f["Path"], f) for f in batch if f.get("Type") != "tree")
        if len(batch) < page_size:
            return found
        page += 1


def readme_text(intro, folder, rows):
    lines = [intro.rstrip(), "", "## 文件", "", "| 文件 | 大小 (bytes) | sha256 |", "|---|---|---|"]
    lines += [f"| `{name}` | {size} | `{sha}` |" for name, size, sha in rows]
    lines += ["", "## 下载后校验与解压", "", "```bash", "sha256sum -c <<'EOF'"]
    lines += [f"{sha}  {name}" for name, _, sha in rows]
    lines += ["EOF"] + [f"unzip -q {name}" for name, _, _ in rows] + ["```", "",
              "每个压缩包解压后得到一个同名文件夹，打开其中的 `index.html` 浏览，`README.md` 是详细说明。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--repo", default="lmd0311/wam-tianyangxu", help="ModelScope dataset repo")
    parser.add_argument("--folder", required=True, help="folder inside the repo")
    parser.add_argument("--readme", type=Path, help="intro Markdown; a file table with sizes/sha256 is appended")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()
    if ModelScopeConfig.get_cookies() is None and not os.environ.get("MODELSCOPE_API_TOKEN"):
        sys.exit("not logged in to ModelScope (cached session missing or expired): run "
                 "`modelscope login --token <token>` in your own terminal, then re-run")
    api = HubApi()
    try:
        info = api.get_dataset(args.repo)
    except Exception as error:  # no access is reported by ModelScope as "dataset does not exist"
        sys.exit(f"cannot access {args.repo} with the cached login: {type(error).__name__}: {str(error)[:300]}")
    print(f"repo {args.repo}: visibility {VISIBILITY.get(info.get('Visibility'), info.get('Visibility'))}", flush=True)

    local = []
    for path in args.files:
        path = path.resolve()
        local.append((path, path.stat().st_size, sha256_of(path)))
        print(f"local {path.name}: {local[-1][1]} bytes, sha256 {local[-1][2]}", flush=True)
    remote = remote_files(api, args.repo, args.folder)
    for path, size, sha in local:
        target = f"{args.folder}/{path.name}"
        r = remote.get(target, {})
        if r.get("Size") == size and r.get("Sha256") == sha:
            print(f"{target}: already on ModelScope with the same size and sha256, skipped", flush=True)
            continue
        for attempt in range(1, args.retries + 1):
            start = time.time()
            try:
                api.upload_file(path_or_fileobj=str(path), path_in_repo=target, repo_id=args.repo,
                                repo_type="dataset", commit_message=f"upload {target}", disable_tqdm=True)
                print(f"{target}: uploaded {size / 1e9:.2f} GB in {time.time() - start:.0f} s", flush=True)
                break
            except Exception as error:
                print(f"{target}: try {attempt}/{args.retries} failed: {type(error).__name__}: {str(error)[:300]}",
                      flush=True)
                if attempt == args.retries:
                    raise
                time.sleep(60 * attempt)

    remote = remote_files(api, args.repo, args.folder)
    bad = []
    for path, size, sha in local:
        r = remote.get(f"{args.folder}/{path.name}", {})
        ok = r.get("Size") == size and r.get("Sha256") == sha
        print(f"check {args.folder}/{path.name}: remote size {r.get('Size')} sha256 {r.get('Sha256')} -> "
              f"{'OK' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            bad.append(path.name)
    if bad:
        sys.exit(f"remote size/sha256 mismatch for {bad}; README.md not uploaded")
    if args.readme:
        out = args.readme.with_name(f"{args.folder}_README.md")
        out.write_text(readme_text(args.readme.read_text(encoding="utf-8"), args.folder,
                                   [(p.name, s, h) for p, s, h in local]), encoding="utf-8")
        api.upload_file(path_or_fileobj=str(out), path_in_repo=f"{args.folder}/README.md", repo_id=args.repo,
                        repo_type="dataset", commit_message=f"upload {args.folder}/README.md", disable_tqdm=True)
        print(f"{args.folder}/README.md uploaded (local copy {out})", flush=True)
    print("done: all files match on ModelScope", flush=True)


if __name__ == "__main__":
    main()
