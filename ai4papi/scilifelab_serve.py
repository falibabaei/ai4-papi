"""
Catalog of the apps and models published on SciLifeLab Serve
(https://serve.scilifelab.se), so that they can be deployed as a PAPI tool.

Each Serve app is its own Docker image, so there is nothing to test or to load into a
shared runtime: we only need, for each app, the Docker image, the tag and the port.

Where that information lives:
* The Serve OpenAPI (`/openapi/v1/public-apps`) lists the public apps and their status.
  From the Serve release of January 2027, each app also has a `doi` and a `deployment`
  block with what Serve uses on its own cluster: image, port, `cpu_lim`, `ram_lim`,
  `gpu_lim`, `ephmem_lim`, `mounted_volume`, `user_id`, ... When an app has this block,
  we use it. Before that release, the image and port are not in this API.
  To test with an example file before the release, set the environment variable
  `SCILIFELAB_SERVE_APPS_FILE` to the path of a JSON file in the same format.
* Every public Serve app gets a DataCite DOI (prefix 10.82595). The DataCite record has
  the Docker image (relatedIdentifier `IsVariantFormOf`) and a `TechnicalInfo`
  description with the image, the port and the volume settings:
  "URL of latest version deployment: ...; Docker image: ...; Docker image port: 8080;
  Mounted volume: False; Volume mount path: None; App source code URL: ...;"
  The alternateIdentifier `scilifelab-serve:<id>` is the Serve app id (called
  `identifiers` in the DataCite list endpoint).

We join both sources on the Serve app id and keep only the apps we can run as they are.
The `deployment` block wins when present; DataCite then only adds the source code,
the publications and the concept DOI (and is optional).

This module does not import FastAPI so that it can be unit-tested on its own.
"""

from collections import defaultdict
import json
import math
import os
import re
from urllib.parse import urlparse

from cachetools import cached, TTLCache
import requests


SERVE_API = "https://serve.scilifelab.se/openapi/v1/public-apps"
DATACITE_API = "https://api.datacite.org/dois"
DATACITE_CLIENT = "wxvm.wuunvi"  # SciLifeLab Serve DataCite repository
SERVE_DOMAIN = "serve.scilifelab.se"

# Registries Serve pulls from (Docker Hub and GitHub Container Registry)
ALLOWED_REGISTRIES = {"docker.io", "ghcr.io"}
PORT_RANGE = (3000, 9999)  # ports allowed by Serve
# App types we do not deploy (TissUUmaps apps are run by Serve from its own image)
EXCLUDED_APP_TYPES = {"tissuumaps app"}
TIMEOUT = 30  # seconds

session = requests.Session()


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------


def parse_technical_info(text: str) -> dict:
    """
    Parse the DataCite `TechnicalInfo` description of a Serve record.
    Format: "Label: value; Label: value; ...;"
    Split each item on the first ": " only, since values contain colons (URLs, tags).
    """
    info = {}
    for item in (text or "").split(";"):
        label, sep, value = item.strip().partition(": ")
        if sep:
            info[label.strip()] = value.strip()
    return info


def split_image(ref: str) -> dict | None:
    """
    Split a Docker image reference into registry, image (with registry) and tag.
    Accepts "https://docker.io/user/img:1.0", "docker.io/user/img:1.0",
    "user/img:1.0" and "ghcr.io/org/img@sha256:...".
    Returns None if the reference cannot be parsed.
    """
    if not ref:
        return None
    ref = re.sub(r"^https?://", "", ref.strip()).rstrip("/")
    if not ref or ref.lower() in ("none", "null"):
        return None

    # Digest (img@sha256:...) is kept as part of the image, tag stays empty
    digest = ""
    if "@" in ref:
        ref, digest = ref.split("@", 1)

    # The tag is after the last ":" that comes after the last "/"
    name, tag = ref, ""
    last = ref.rsplit("/", 1)[-1]
    if ":" in last:
        name, tag = ref.rsplit(":", 1)

    # Docker Hub images can come without registry
    parts = name.split("/")
    if "." in parts[0] or ":" in parts[0] or parts[0] == "localhost":
        registry = parts[0].lower()
    else:
        registry = "docker.io"
        if len(parts) == 1:
            name = f"library/{name}"
        name = f"docker.io/{name}"
    if registry == "index.docker.io":
        registry = "docker.io"
        name = "docker.io/" + name.split("/", 1)[1]

    if len(name.split("/")) < 2:
        return None

    if digest:
        name = f"{name}@{digest}"
    elif not tag:
        tag = "latest"
    return {"registry": registry, "image": name, "tag": tag}


def _serve_id(attributes: dict) -> int | None:
    # Single DOI responses use `alternateIdentifiers`, while the DOI list endpoint
    # (`/dois?client-id=...`) puts the same values in `identifiers`
    candidates = [
        a.get("alternateIdentifier", "")
        for a in attributes.get("alternateIdentifiers") or []
    ] + [i.get("identifier", "") for i in attributes.get("identifiers") or []]
    for value in map(str, candidates):
        if value.startswith("scilifelab-serve:"):
            try:
                return int(value.split(":", 1)[1])
            except ValueError:
                return None
    return None


def parse_datacite_record(record: dict) -> dict | None:
    """
    Extract what we need from one DataCite record of SciLifeLab Serve.
    Returns None if the record is not a Serve app record.
    """
    attrs = record.get("attributes", record)
    serve_id = _serve_id(attrs)
    if serve_id is None:
        return None

    tech = {}
    abstract = ""
    for d in attrs.get("descriptions") or []:
        if d.get("descriptionType") == "TechnicalInfo":
            tech = parse_technical_info(d.get("description", ""))
        elif d.get("descriptionType") == "Abstract" and not abstract:
            abstract = d.get("description", "")

    related = attrs.get("relatedIdentifiers") or []
    rel = defaultdict(list)
    for r in related:
        rel[r.get("relationType", "")].append(r.get("relatedIdentifier", ""))

    # Docker image: TechnicalInfo first, relatedIdentifier as fallback
    image = split_image(tech.get("Docker image", "")) or next(
        (split_image(u) for u in rel["IsVariantFormOf"] if split_image(u)), None
    )

    port = None
    try:
        port = int(tech.get("Docker image port", ""))
    except ValueError:
        pass

    mount_path = tech.get("Volume mount path", "")
    if mount_path.lower() in ("", "none", "null"):
        mount_path = ""

    titles = attrs.get("titles") or [{}]
    doi = (attrs.get("doi") or record.get("id") or "").lower()
    return {
        "serve_id": serve_id,
        "doi": doi,
        "is_concept": bool(rel["HasVersion"]) and not rel["IsVersionOf"],
        "concept_doi": (rel["IsVersionOf"] or [""])[0].lower()
        or (doi if rel["HasVersion"] else ""),
        "title": titles[0].get("title", ""),
        "description": abstract,
        "image": image,
        "port": port,
        "mounted_volume": tech.get("Mounted volume", "").lower() == "true",
        "mount_path": mount_path,
        "deployment_url": tech.get("URL of latest version deployment", ""),
        "source_code": tech.get("App source code URL", ""),
        "publications": [
            r.get("relatedIdentifier", "")
            for r in related
            if r.get("relationType") in ("IsSupplementTo", "IsDescribedBy", "IsCitedBy")
            and r.get("relatedIdentifierType") == "DOI"
        ],
        "record_url": attrs.get("url", ""),
        "registered": attrs.get("registered") or "",
    }


def latest_records(records: list[dict]) -> dict[int, dict]:
    """
    Keep one record per Serve app: the most recently registered version DOI.
    The concept DOI ("all versions") mirrors the latest version, so it is only used
    when no version DOI is available.
    """
    by_app = defaultdict(list)
    for r in records:
        if r:
            by_app[r["serve_id"]].append(r)

    out = {}
    for serve_id, recs in by_app.items():
        versions = [r for r in recs if not r["is_concept"]] or recs
        out[serve_id] = max(versions, key=lambda r: r["registered"])
    return out


_UNITS_MIB = {
    "": 1 / 2**20,  # bytes
    "k": 1e3 / 2**20,
    "m": 1e6 / 2**20,
    "g": 1e9 / 2**20,
    "t": 1e12 / 2**20,
    "ki": 1 / 2**10,
    "mi": 1,
    "gi": 2**10,
    "ti": 2**20,
}


def parse_cpu(value) -> int | None:
    """Kubernetes CPU quantity ("2000m", "2", 2) -> number of cores, rounded up."""
    if value in (None, ""):
        return None
    text = str(value).strip().lower()
    try:
        cores = float(text[:-1]) / 1000 if text.endswith("m") else float(text)
    except ValueError:
        return None
    return max(1, math.ceil(cores))


def parse_memory_mib(value) -> int | None:
    """Kubernetes memory quantity ("4Gi", "5000Mi", "100M") -> MiB, rounded up."""
    if value in (None, ""):
        return None
    match = re.fullmatch(r"\s*([0-9.]+)\s*([a-zA-Z]*)\s*", str(value))
    if not match or match.group(2).lower() not in _UNITS_MIB:
        return None
    return math.ceil(float(match.group(1)) * _UNITS_MIB[match.group(2).lower()])


def parse_deployment(deployment: dict) -> dict:
    """
    Parse the `deployment` block of the Serve public apps API (Serve >= Jan 2027):
    the parameters Serve uses to run the app on its own cluster.
    """
    port = deployment.get("port")
    try:
        port = int(port) if port is not None else None
    except (TypeError, ValueError):
        port = None

    mounted = bool(deployment.get("mounted_volume"))
    mount_path = deployment.get("mounted_volume_path") or ""
    resources = {
        "cpu_num": parse_cpu(deployment.get("cpu_lim")),
        "ram": parse_memory_mib(deployment.get("ram_lim")),
        "disk": parse_memory_mib(deployment.get("ephmem_lim")),
        "gpu_num": deployment.get("gpu_lim"),
    }
    return {
        "image": split_image(deployment.get("image") or ""),
        "port": port,
        "mounted_volume": mounted,
        # "/" is sent when there is no volume
        "mount_path": mount_path if mounted and mount_path != "/" else "",
        "user_id": deployment.get("user_id"),
        "chart": deployment.get("chart") or "",
        "resources": {k: v for k, v in resources.items() if v is not None},
    }


def apply_app_resources(hardware: dict, resources: dict, limits: dict) -> dict:
    """
    Raise the user's hardware request to at least what the app uses on Serve, so that
    eg. an app that needs 32 GB of RAM does not start with the 4 GB default.
    Values stay within the tool's ranges (`limits`, as from quotas.limit_resources),
    so quota checks still apply. The user can always ask for more than Serve uses.
    """
    out = dict(hardware)
    for key, value in (resources or {}).items():
        if key not in out or value is None:
            continue
        new = max(out[key], value)
        allowed = (limits.get(key) or {}).get("range")
        if allowed:
            new = min(new, allowed[1])
        out[key] = new
    return out


def _app_key(url: str, serve_id: int) -> str:
    host = urlparse(url or "").hostname or ""
    if host.endswith(f".{SERVE_DOMAIN}"):
        return host[: -len(SERVE_DOMAIN) - 1]
    return f"serve-{serve_id}"


def _subpath(url: str) -> str:
    path = urlparse(url or "").path or ""
    return "" if path in ("", "/") else path


def build_catalog(
    apps: list[dict],
    records: list[dict],
) -> tuple[dict[str, dict], dict[str, str]]:
    """
    Join the Serve public apps with their DataCite records.

    Parameters:
    * apps: items of the Serve OpenAPI `/public-apps` (`data` list). When an app has a
      `deployment` block (Serve >= Jan 2027), image, port, volume and resources come
      from it; otherwise from the DataCite record.
    * records: raw DataCite records (`data` list of `/dois`); can be empty when every
      app has a `deployment` block.

    Returns:
    * catalog: {app_key: entry}, app_key being the Serve subdomain (eg. "admet-ai")
    * skipped: {app name: reason}, apps that cannot be deployed as they are
    """
    parsed = latest_records([parse_datacite_record(r) for r in records])
    empty_rec = {
        "doi": "",
        "concept_doi": "",
        "title": "",
        "description": "",
        "deployment_url": "",
        "source_code": "",
        "publications": [],
        "record_url": "",
    }

    catalog, skipped = {}, {}
    for app in apps:
        name = app.get("name") or str(app.get("id"))
        try:
            serve_id = int(app.get("id"))
        except (TypeError, ValueError):
            skipped[name] = "no Serve id"
            continue

        if app.get("access", "public") != "public":
            skipped[name] = "not public"
            continue
        if app.get("app_status") not in (None, "Running"):
            skipped[name] = f"status {app.get('app_status')}"
            continue
        if (app.get("app_type") or "").lower() in EXCLUDED_APP_TYPES:
            skipped[name] = f"app type {app.get('app_type')} not supported"
            continue

        rec = parsed.get(serve_id)
        if app.get("deployment"):
            # Serve >= Jan 2027: deployment parameters in the Serve API itself
            run = parse_deployment(app["deployment"])
            source = "serve-api"
        elif rec is not None:
            run = {
                "image": rec["image"],
                "port": rec["port"],
                "mounted_volume": rec["mounted_volume"],
                "mount_path": rec["mount_path"],
                "user_id": None,
                "chart": "",
                "resources": {},
            }
            source = "datacite"
        else:
            skipped[name] = "no deployment info and no DataCite record"
            continue
        rec = rec or empty_rec

        if run["image"] is None:
            skipped[name] = "no Docker image in metadata"
            continue
        if run["image"]["registry"] not in ALLOWED_REGISTRIES:
            skipped[name] = f"registry {run['image']['registry']} not allowed"
            continue
        if run["port"] is None or not (PORT_RANGE[0] <= run["port"] <= PORT_RANGE[1]):
            skipped[name] = f"invalid port {run['port']}"
            continue
        if run["mounted_volume"]:
            # The volume holds data uploaded by the author on Serve, we cannot get it
            skipped[name] = "needs a mounted volume"
            continue

        url = app.get("url") or rec["deployment_url"]
        key = _app_key(url, serve_id)
        if key in catalog:
            key = f"{key}-{serve_id}"

        catalog[key] = {
            "id": key,
            "serve_id": serve_id,
            "title": app.get("name") or rec["title"],
            "description": app.get("description") or rec["description"],
            "app_type": app.get("app_type", ""),
            "serve_url": url,
            "docker_image": run["image"]["image"],
            "docker_tag": run["image"]["tag"],
            "port": run["port"],
            "subpath": _subpath(url) or _subpath(rec["deployment_url"]),
            # Hardware Serve gives the app: cpu_num, ram (MiB), disk (MiB), gpu_num
            "resources": run["resources"],
            "user_id": run["user_id"],
            "serve_chart": run["chart"],
            "doi": (app.get("doi") or rec["doi"] or "").lower(),
            "concept_doi": rec["concept_doi"],
            "source_code": rec["source_code"],
            "publications": rec["publications"],
            "record_url": rec["record_url"],
            "updated_on": app.get("updated_on", ""),
            "metadata_source": source,
        }

    catalog = dict(sorted(catalog.items(), key=lambda kv: kv[1]["title"].lower()))
    return catalog, skipped


# --------------------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------------------


def fetch_public_apps() -> list[dict]:
    """
    Serve public apps. If `SCILIFELAB_SERVE_APPS_FILE` is set, read them from that
    JSON file instead (same format as the API), to test before a Serve release.
    """
    path = os.getenv("SCILIFELAB_SERVE_APPS_FILE")
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("data", [])
    r = session.get(SERVE_API, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json().get("data", [])


def fetch_datacite_records(page_size: int = 1000) -> list[dict]:
    """Retrieve all DataCite records of SciLifeLab Serve (cursor pagination)."""
    records = []
    url = DATACITE_API
    params = {
        "client-id": DATACITE_CLIENT,
        "page[size]": page_size,
        "page[cursor]": 1,
    }
    while url:
        r = session.get(url, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        payload = r.json()
        data = payload.get("data", [])
        records.extend(data)
        url = (payload.get("links") or {}).get("next") if data else None
        params = None  # the "next" link already holds the query
    return records


@cached(cache=TTLCache(maxsize=1, ttl=24 * 60 * 60))
def get_catalog() -> dict[str, dict]:
    """
    Deployable SciLifeLab Serve apps, cached for one day.
    If a needed source is down, the exception is raised and nothing is cached.
    DataCite is optional when every app has a `deployment` block.
    """
    apps = fetch_public_apps()
    try:
        records = fetch_datacite_records()
    except Exception as e:
        if not all(a.get("deployment") for a in apps):
            raise
        print(f"[warning] SciLifeLab Serve: DataCite unavailable ({e}), skipping it")
        records = []
    catalog, skipped = build_catalog(apps, records)
    if skipped:
        print(f"[info] SciLifeLab Serve: {len(catalog)} apps, {len(skipped)} skipped")
    return catalog


def get_app(app_id: str) -> dict:
    """Return a catalog entry, raise KeyError if the app is not deployable."""
    return get_catalog()[app_id]
