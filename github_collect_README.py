import base64
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests


# ============================================================
# 1. 配置
# ============================================================

API_ROOT = "https://api.github.com"

DAYS = 7                 # 最近多少天创建的项目
TARGET_COUNT = 800      # 有效 README + 完整元数据的目标数量
PER_PAGE = 100          # 搜索分页大小，最大 100
MAX_CANDIDATES = 1000   # 单个查询最多读取 1000 个搜索结果
REQUEST_INTERVAL = 0.1 # 串行请求的最小间隔；限流时保存进度并退出
SEARCH_INTERVAL = 2.1  # 搜索请求间隔，匹配认证后的搜索额度
MAX_RETRIES = 3         # 网络异常和 5xx 的额外重试次数

# 默认按运行时电脑本地日期创建目录；同一天重跑会续采。
# 跨天续采或给旧数据补字段时，填写原目录，例如：
# RESUME_DIR = "data/github_100_projects_20261011"
RESUME_DIR = None
OUTPUT_DIR = (
    Path(RESUME_DIR) if RESUME_DIR
    else Path("data") / datetime.now().strftime("%Y-%m-%d")
)

METADATA_VERSION = 2
EXTRA_FIELDS = (
    "name", "url", "git_url", "keys_url", "languages_url", "statuses_url",
    "homepage", "open_issues_count", "is_template", "has_issues",
    "has_projects", "has_wiki", "has_pages", "has_downloads",
    "has_discussions", "archived", "disabled", "visibility",
)
REMOVED_FIELDS = ("tags", "labels", "tags_url", "labels_url", "git_tags_url")

since = (
    datetime.now(timezone.utc) - timedelta(days=DAYS)
).date().isoformat()

QUERY = (
    f"language:Python created:>={since} "
    "is:public archived:false fork:false"
)


# ============================================================
# 2. 设置 API 会话
# ============================================================

session = requests.Session()
session.headers.update({
    "Accept": "application/vnd.github+json",
    "User-Agent": "si650-project-collector",
})

token = os.getenv("GITHUB_TOKEN")

if token:
    session.headers["Authorization"] = f"Bearer {token}"

_last_request = 0.0
_last_search_request = 0.0


class StopCollection(RuntimeError):
    """需要停止本轮采集的错误，例如限流或认证失败。"""


def get_json(path, params=None):
    global _last_request, _last_search_request
    is_search = path.startswith("/search/")
    for attempt in range(MAX_RETRIES + 1):
        delay = REQUEST_INTERVAL - (time.monotonic() - _last_request)
        if is_search:
            delay = max(delay, SEARCH_INTERVAL - (time.monotonic() - _last_search_request))
        if delay > 0:
            time.sleep(delay)
        _last_request = time.monotonic()
        if is_search:
            _last_search_request = _last_request
        try:
            response = session.get(f"{API_ROOT}{path}", params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 ** attempt)
            continue
        if response.status_code >= 500 and attempt < MAX_RETRIES:
            time.sleep(2 ** attempt)
            continue
        break

    if response.status_code in (401, 403, 429):
        try:
            message = response.json().get("message", "")
        except ValueError:
            message = response.text[:300]

        remaining = response.headers.get("X-RateLimit-Remaining")
        reset = response.headers.get("X-RateLimit-Reset")
        retry_after = response.headers.get("Retry-After")

        reset_text = reset
        if reset and reset.isdigit():
            reset_text = (
                datetime.fromtimestamp(int(reset), timezone.utc)
                .astimezone()
                .isoformat()
            )

        raise StopCollection(
            f"HTTP {response.status_code}；"
            f"remaining={remaining}；"
            f"额度恢复时间={reset_text}；"
            f"retry_after={retry_after}；"
            f"说明：{message}"
        )

    response.raise_for_status()
    return response.json()


# ============================================================
# 3. 文件保存函数
# ============================================================

def atomic_write_text(path, text):
    """先写临时文件，再替换目标，减少中断留下半个文件的风险。"""
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())

    temporary.replace(path)


def save_readme(record, readme_dir):
    """从记录生成独立 README 文件；不发送 API 请求。"""
    repo_filename = record["full_name"].replace("/", "__")
    original_filename = Path(record["readme_path"]).name

    path = readme_dir / f"{repo_filename}__{original_filename}"
    text = record["readme_raw"]

    # 已存在且内容一致时，不重复写入
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return path

    atomic_write_text(path, text)
    return path


def append_jsonl(file_object, record):
    """每条记录立即写入磁盘，供下次续采使用。"""
    file_object.write(
        json.dumps(record, ensure_ascii=False) + "\n"
    )
    file_object.flush()
    os.fsync(file_object.fileno())


def ensure_final_newline(path):
    """避免旧文件最后一行没有换行，导致追加记录粘连。"""
    if not path.exists() or path.stat().st_size == 0:
        return

    with path.open("rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.seek(0, os.SEEK_END)
            f.write(b"\n")
            f.flush()
            os.fsync(f.fileno())


# ============================================================
# 4. 首次搜索，或者读取固定名单
# ============================================================

def load_or_search(search_file, data_file, readme_dir):
    """缓存每一页；兼容原来的单页 search.json，并固定旧批次查询。"""
    if not 1 <= PER_PAGE <= 100 or not 1 <= MAX_CANDIDATES <= 1000:
        raise ValueError("PER_PAGE 必须为 1—100；MAX_CANDIDATES 必须为 1—1000")
    if TARGET_COUNT < 1:
        raise ValueError("TARGET_COUNT 必须大于 0")
    if search_file.exists():
        saved = json.loads(search_file.read_text(encoding="utf-8"))
        if "pages" not in saved:
            # 老文件第一页的大小决定后续页边界，不直接改变它。
            if saved.get("page", 1) != 1:
                raise ValueError("旧搜索缓存不是从第一页开始，请使用新目录")
            saved["pages"] = [{"page": 1, "response": saved["response"]}]
        print("使用缓存中的固定查询：", saved["query"])
    else:
        if (data_file.exists() and data_file.stat().st_size) or any(readme_dir.iterdir()):
            raise RuntimeError("目录已有数据但缺少 search.json，请恢复清单或使用新目录")
        saved = {
            "query": QUERY, "sort": "stars", "order": "desc",
            "per_page": PER_PAGE, "pages": [],
            "collected_at": datetime.now(timezone.utc).isoformat(),
        }
    page_size = saved["per_page"]
    if not isinstance(page_size, int) or not 1 <= page_size <= 100:
        raise ValueError("缓存的 per_page 不合法")
    # 完整保存每页之后才请求下一页；中断重跑不丢已取得的名单。
    while True:
        pages = saved["pages"]
        if pages:
            last = pages[-1]
            result = last["response"]
            if result.get("incomplete_results"):
                raise RuntimeError("搜索结果不完整；请使用更窄日期范围的新目录重新采集")
            scanned = last["page"] * page_size
            if (len(result["items"]) < page_size
                    or scanned >= min(result.get("total_count", 1000), MAX_CANDIDATES)):
                break
        page = pages[-1]["page"] + 1 if pages else 1
        result = get_json("/search/repositories", params={
            "q": saved["query"], "sort": saved.get("sort", "stars"),
            "order": saved.get("order", "desc"), "per_page": page_size, "page": page,
        })
        if result.get("incomplete_results"):
            raise RuntimeError(f"第 {page} 页搜索不完整，未缓存该页；稍后重跑可重试")
        saved["pages"].append({"page": page, "response": result})
        saved["response"] = result if page == 1 else saved["response"]
        atomic_write_text(search_file, json.dumps(saved, ensure_ascii=False, indent=2))
        print(f"搜索第 {page} 页：{len(result['items'])} 个候选")
    # 搜索排序可能随时间变化，跨页按稳定的仓库 ID 去重。
    unique = {}
    for entry in saved["pages"]:
        for repo in entry["response"]["items"]:
            unique.setdefault(repo["id"], repo)
    saved["candidates"] = list(unique.values())[:MAX_CANDIDATES]
    return saved


# ============================================================
# 5. 读取成功记录，恢复缺失的 README 文件
# ============================================================

def load_completed(data_file, readme_dir):
    records = {}

    if data_file.exists():
        with data_file.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                    if not isinstance(record, dict):
                        raise ValueError("记录不是 JSON 对象")

                    if "repo_id" not in record:
                        raise ValueError("记录缺少 repo_id")

                    if record.get("readme_raw", "").strip():
                        # 恢复独立文档时所需的字段
                        if not record.get("full_name"):
                            raise ValueError("记录缺少 full_name")
                        if not record.get("readme_path"):
                            raise ValueError("记录缺少 readme_path")

                        records[record["repo_id"]] = record

                except (ValueError, TypeError, AttributeError) as error:
                    raise RuntimeError(
                        f"projects.jsonl 第 {line_number} 行有问题。"
                        "请先备份并检查该行；本次不会覆盖或删除旧记录。"
                    ) from error

    completed_ids = set()

    for record in records.values():
        # 即使独立文件丢失，也可以从 JSONL 正文恢复
        save_readme(record, readme_dir)
        if metadata_complete(record):
            completed_ids.add(record["repo_id"])

    return records, completed_ids


# ============================================================
# 6. 补充元数据、保存唯一记录
# ============================================================

def metadata_complete(record):
    required = set(EXTRA_FIELDS) | {
        "id", "html_url", "topics", "language_bytes", "language_percentages"
    }
    return (
        record.get("metadata_version") == METADATA_VERSION
        and required.issubset(record)
        and not any(key in record for key in REMOVED_FIELDS)
    )


def fetch_metadata(full_name, search_repo=None):
    # 字段为 null 是合法空值；只有缺少字段才补详情接口。
    required = set(EXTRA_FIELDS) | {
        "id", "full_name", "html_url", "owner", "description", "language", "topics"
    }
    details = search_repo or {}
    if not required.issubset(details):
        details = get_json(f"/repos/{full_name}")
    language_bytes = get_json(f"/repos/{full_name}/languages")
    total = sum(language_bytes.values())
    result = {key: details.get(key) for key in EXTRA_FIELDS}
    result.update({
        "id": details["id"],
        "repo_id": details["id"],
        "full_name": details["full_name"],
        "html_url": details["html_url"],
        "repo_url": details["html_url"],
        "owner": details["owner"]["login"],
        "description": details.get("description"),
        "language": details.get("language"),
        "topics": details.get("topics") or [],
        "language_bytes": language_bytes,
        "language_percentages": {
            name: round(size / total * 100, 2)
            for name, size in language_bytes.items()
        } if total else {},
        "metadata_version": METADATA_VERSION,
        "metadata_collected_at": datetime.now(timezone.utc).isoformat(),
    })
    return result


def save_records(data_file, records):
    # 按 repo_id 更新原记录，而不是追加重复行；临时文件原子替换。
    atomic_write_text(data_file, "".join(
        json.dumps(record, ensure_ascii=False) + "\n"
        for record in records.values()
    ))


# ============================================================
# 7. 下载 README，或给已有记录补充元数据
# ============================================================

def main():
    print("是否读取到 Token：", bool(token))
    if not token:
        raise RuntimeError("800 份采集需要先设置 GITHUB_TOKEN 环境变量，再运行脚本")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    search_file = OUTPUT_DIR / "search.json"
    data_file = OUTPUT_DIR / "projects.jsonl"
    error_file = OUTPUT_DIR / "errors.jsonl"
    readme_dir = OUTPUT_DIR / "readmes"
    readme_dir.mkdir(parents=True, exist_ok=True)

    records, completed_ids = load_completed(data_file, readme_dir)
    if len(completed_ids) >= TARGET_COUNT:
        print(f"已完成 {len(completed_ids)} 份，目标 {TARGET_COUNT}；无需请求 API。")
        return
    saved_search = load_or_search(search_file, data_file, readme_dir)
    collection_query = saved_search["query"]
    repos = saved_search["candidates"]
    pending = [repo for repo in repos if repo["id"] not in completed_ids]
    print(f"候选项目：{len(repos)}；已完成：{len(completed_ids)}/{TARGET_COUNT}；待处理：{len(pending)}")

    # 首次更新旧数据前，保留一份原文件（不覆盖已有备份）。
    backup = data_file.with_name("projects.before_metadata_v2.jsonl")
    if data_file.exists() and pending and not backup.exists():
        atomic_write_text(backup, data_file.read_text(encoding="utf-8"))

    ensure_final_newline(error_file)
    success_count = 0
    failure_count = 0
    with error_file.open("a", encoding="utf-8") as errors:
        try:
            for repo in pending:
                if len(completed_ids) >= TARGET_COUNT:
                    break
                full_name = repo["full_name"]
                try:
                    existing = records.get(repo["id"])
                    if existing:
                        record = dict(existing)
                    else:
                        readme = get_json(f"/repos/{full_name}/readme")
                        if readme.get("encoding") != "base64":
                            raise ValueError("README 编码不受此示例支持")
                        raw_text = base64.b64decode(readme["content"]).decode("utf-8")
                        if not raw_text.strip():
                            raise ValueError("README 正文为空")
                        record = {
                            "repo_id": repo["id"],
                            "full_name": full_name,
                            "repo_url": repo["html_url"],
                            "description": repo.get("description"),
                            "language": repo.get("language"),
                            "topics": repo.get("topics") or [],
                            "owner": repo["owner"]["login"],
                            "license": (repo.get("license") or {}).get("spdx_id"),
                            "stars": repo["stargazers_count"],
                            "created_at": repo["created_at"],
                            "pushed_at": repo["pushed_at"],
                            "readme_path": readme["path"],
                            "readme_url": readme["html_url"],
                            "readme_sha": readme["sha"],
                            "readme_raw": raw_text,
                            "collection_query": collection_query,
                            "collected_at": datetime.now(timezone.utc).isoformat(),
                        }
                        # 先保存 README 进度；后续限流时，下次不重复下载正文。
                        records[repo["id"]] = record
                        save_records(data_file, records)
                        save_readme(record, readme_dir)

                    metadata = fetch_metadata(full_name, repo)
                    if metadata["repo_id"] != repo["id"]:
                        raise ValueError("仓库 ID 已变化，请检查仓库是否被迁移或替换")
                    record.update(metadata)
                    for key in REMOVED_FIELDS:
                        record.pop(key, None)
                    records[repo["id"]] = record
                    save_records(data_file, records)
                    completed_ids.add(repo["id"])
                    path = save_readme(record, readme_dir)
                    success_count += 1
                    print(f"完成 {len(completed_ids)}/{TARGET_COUNT}：{full_name} → {path}")

                except (requests.RequestException, ValueError, KeyError, StopCollection) as error:
                    failure_count += 1
                    append_jsonl(errors, {
                        "full_name": full_name,
                        "error": str(error),
                        "failed_at": datetime.now(timezone.utc).isoformat(),
                    })
                    print(f"失败：{full_name} → {error}")
                    if isinstance(error, StopCollection):
                        print("停止本轮采集，已保存的进度保留。")
                        break
        except KeyboardInterrupt:
            print("\n已手动停止，下次使用同一目录即可继续。")

    remaining = max(0, TARGET_COUNT - len(completed_ids))
    print(f"\n本次完成/补齐：{success_count}；失败：{failure_count}；总完成：{len(completed_ids)}；距目标：{remaining}")
    if remaining:
        print("尚未达到目标。失败项目可在同一目录重跑；若候选不足，请扩大日期范围并使用新目录。")
        print("不会自动改变查询范围，也不会将部分完成的项目计入成功数量。")
    print(f"输出目录：{OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, RuntimeError, ValueError, KeyError, OSError) as error:
        print(f"采集停止：{error}")
        raise SystemExit(1)
