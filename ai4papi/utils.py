"""
Miscellaneous utils
"""

import csv
from datetime import datetime
import json
from pathlib import Path
import os
import re
from urllib.parse import quote, unquote

from cachetools import cached, TTLCache, LRUCache
from fastapi import HTTPException
import requests

import ai4papi.conf as papiconf


# Persistent requests session for faster requests
session = requests.Session()

# Retrieve tokens for better rate limit
github_token = os.environ.get("GITHUB_TOKEN", None)


def update_values_conf(submitted, reference):
    """
    Update the reference YAML values configuration with a user submitted ones.
    We also check that the submitted conf has the appropriate keys.
    """
    for k in submitted.keys():
        # Check level 1 keys
        if k not in reference.keys():
            raise HTTPException(
                status_code=400, detail=f"The key `{k}` in not a valid parameter."
            )

        # Check level 2 keys
        s1 = set(submitted[k].keys())
        s2 = set(reference[k].keys())
        subs = s1.difference(s2)
        if subs:
            raise HTTPException(
                status_code=400, detail=f"The keys `{subs}` are not a valid parameters."
            )

        # Update with user values
        reference[k].update(submitted[k])

    return reference


def validate_conf(conf):
    """
    Validate user configuration
    """
    # Check that the Dockerhub image belongs either to "deephdc" or "ai4oshub"
    # or that it points to our Harbor instance (eg. CVAT)
    image = conf.get("general", {}).get("docker_image")
    # TODO: temporal patch (arena-fl-server-llm, arena-simulation-fedllm)
    # undo when the images are stored in a valid origin
    if (
        image
        and image.split("/")[0] not in papiconf.MAIN_CONF["docker"]["valid_origins"] and image.split("/")[0] != "sainzpardo"
    ):
        raise HTTPException(
            status_code=400,
            detail=f"The docker image does not belong to a valid Docker origin: {image}",
        )

    # Check datasets_info list
    datasets = conf.get("storage", {}).get("datasets")
    if datasets:
        for d in datasets:
            # Validate DOI and URL
            # ref: https://stackoverflow.com/a/48524047/18471590
            doi_pattern = r"^10.\d{4,9}/[-._;()/:A-Z0-9]+$"
            url_pattern = r"https?:\/\/(www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b([-a-zA-Z0-9()@:%_\+.~#?&//=]*)"
            if not (
                re.match(doi_pattern, d["doi"], re.IGNORECASE)
                or re.match(url_pattern, d["doi"], re.IGNORECASE)
            ):
                raise HTTPException(status_code=400, detail="Invalid DOI or URL.")

            # Check force pull parameter
            if not isinstance(d["force_pull"], bool):
                raise HTTPException(
                    status_code=400, detail="Force pull should be bool."
                )

    return conf


@cached(cache=TTLCache(maxsize=1024, ttl=30 * 7 * 24 * 60 * 60))
def get_github_info(owner, repo):
    """
    Retrieve information from a Github repo

    We cache for a long period (1 month) because this cache will be manually expired by
    _get_metadata() each time the metadata needs to be recomputed.
    """
    # Avoid running this function if were are doing local development, because
    # repeatedly calling the Github API will otherwise get you blocked. Return mock data
    if papiconf.IS_DEV:
        print("[info] Skipping Github API info fetching (development).")
        return {
            "created": "1970-01-01",
            "updated": "1970-01-01",
            "license": "MIT",
        }

    # Retrieve information from Github API
    url = f"https://api.github.com/repos/{owner}/{repo}"
    headers = {"Authorization": f"token {github_token}"} if github_token else {}
    r = session.get(url, headers=headers)

    # Parse the information
    out = {}
    if r.ok:
        repo_data = r.json()
        out["created"] = (
            datetime.strptime(
                repo_data["created_at"],
                "%Y-%m-%dT%H:%M:%SZ",
            )
            .date()
            .strftime("%Y-%m-%d")
        )  # keep only the date
        out["updated"] = (
            datetime.strptime(
                repo_data["updated_at"],
                "%Y-%m-%dT%H:%M:%SZ",
            )
            .date()
            .strftime("%Y-%m-%d")
        )
        out["license"] = (repo_data["license"] or {}).get("spdx_id", "")
    else:
        msg = "API rate limit exceeded" if r.status_code == 403 else ""
        print(f"  [Error] Failed to parse Github repo info: {msg}")

    return out


@cached(cache=LRUCache(maxsize=20))
def retrieve_from_snapshots(
    deployment_uuid: str,
):
    """
    Retrieve the deployment info from Nomad periodic snapshots.

    This implementation is ugly as hell (iterate through all JSONs). Hopefully
    after refactoring the "ai4-accounting" repo we will implement something cleaner
    (eg. database).

    Anyway, not a big concern because this function is not meant to be called very
    frequently and latency from reading JSONs is very small.
    """
    main_dir = os.environ.get("ACCOUNTING_PTH", None)
    if not main_dir:
        raise HTTPException(
            status_code=500,
            detail="Accounting repo with snapshots not available.",
        )
    snapshot_dir = Path(main_dir) / "snapshots"

    # Iterate over snapshots, from recent to old
    for snapshot_pth in sorted(snapshot_dir.glob("**/*.json"), reverse=True):
        # Load the snapshot
        with open(snapshot_pth, "r") as f:
            snapshot = json.load(f)

        # Iterate over deployments until we find the correct one
        for namespace, jobs in snapshot.items():
            for job in jobs:
                if (job["job_ID"] == deployment_uuid) and (job["status"] == "running"):
                    job["namespace"] = namespace
                    job["alloc_end"] = (
                        f"{snapshot_pth.stem}0000Z"  # the end date is approximate (true value lies between this snapshot date and next one)
                    )
                    return job

    # If no deployment found, show error
    raise HTTPException(
        status_code=404, detail="Could not find the deployment in the database."
    )


@cached(cache=TTLCache(maxsize=1024, ttl=7 * 24 * 60 * 60))
def ai4life_catalog():
    """
    Load the AI4Life catalog, after filtering the models that AI4EOSC can support.
    """
    url = "https://raw.githubusercontent.com/ai4os/ai4os-ai4life-loader/refs/heads/main/models/filtered_models.json"
    response = session.get(url)
    return response.json()


@cached(cache=TTLCache(maxsize=1024, ttl=24 * 60 * 60))
def hf_catalog():
    """
    Load the catalogue of Hugging Face models that the HF loader supports.

    It is rebuilt weekly by the loader repository, keyed by model id; each entry
    has at least "model_id", "sha" (the checked commit) and "task".
    """
    url = "https://raw.githubusercontent.com/ai4os/ai4os-hf-loader/refs/heads/main/models/filtered_models.json"
    response = session.get(url)
    response.raise_for_status()
    return response.json()


@cached(cache=TTLCache(maxsize=1, ttl=24 * 60 * 60))
def hf_supported_model_types():
    """
    Load the architectures the HF loader's Docker image can run.

    The loader's weekly workflow publishes them, with the same transformers
    and timm versions as the image: {"transformers": version, "model_types":
    [...], "timm": version, "timm_architectures": [...]}. Returns None if
    the list cannot be read; custom models are then not checked for it
    (the loader still checks at start).
    """
    url = "https://raw.githubusercontent.com/ai4os/ai4os-hf-loader/refs/heads/main/models/supported_model_types.json"
    try:
        response = session.get(url, timeout=30)
        response.raise_for_status()
        table = response.json()
    except Exception:
        return None
    return table if isinstance(table, dict) else None


def hf_unsupported_architecture(model_id: str, library: str, model_config: dict):
    """
    Why the HF loader's image cannot run a model's architecture, or None.

    transformers and sentence-transformers models are checked by the
    "model_type" of their config.json, timm models by their architecture
    (the config's "architecture", else the name of a timm/... repository).
    None also when it cannot be told (no list, no model type).
    """
    table = hf_supported_model_types()
    if not table:
        return None
    if library in ("transformers", "sentence-transformers"):
        model_type = model_config.get("model_type")
        known = table.get("model_types")
        if model_type and known and model_type not in known:
            return (
                f"its model type '{model_type}' is not supported by "
                f"transformers {table.get('transformers')} in the loader image"
            )
    elif library == "timm":
        owner, _, name = model_id.partition("/")
        architecture = model_config.get("architecture") or (
            name.split(".", 1)[0] if owner == "timm" else None
        )
        known = table.get("timm_architectures")
        if architecture and known and architecture not in known:
            return (
                f"its timm architecture '{architecture}' is not supported by "
                f"timm {table.get('timm')} in the loader image"
            )
    return None


# Libraries the HF loader can load, and the tasks it serves for each (keep in
# sync with hfloader/backends.py and hfloader/tasks.py of ai4os/ai4os-hf-loader)
HF_LOADER_LIBRARIES = {
    "transformers": {
        "image-classification",
        "object-detection",
        "image-segmentation",
        "zero-shot-image-classification",
        "zero-shot-object-detection",
        "depth-estimation",
        "image-feature-extraction",
        "text-classification",
        "token-classification",
        "fill-mask",
        "zero-shot-classification",
        "feature-extraction",
        "automatic-speech-recognition",
        "audio-classification",
        "zero-shot-audio-classification",
        "table-question-answering",
        "document-question-answering",
        "image-text-to-text",
        "mask-generation",
        "text-to-audio",
        "video-classification",
    },
    "timm": {"image-classification", "image-feature-extraction"},
    "sentence-transformers": {"sentence-similarity", "feature-extraction"},
}

# Every task the HF loader serves, with any library
HF_LOADER_TASKS = set().union(*HF_LOADER_LIBRARIES.values())

# Hub task names that stand for a task above (as in transformers): models of
# text-to-speech are tagged "text-to-speech" on the Hub
HF_TASK_ALIASES = {"text-to-speech": "text-to-audio"}


# A version: a branch, a tag ("v1.0"), a pull request ("refs/pr/3") or a commit
_HF_REVISION_RE = re.compile(r"[\w.-]+(/[\w.-]+)*")


def parse_hf_model_ref(text: str):
    """
    Turn what a user typed or pasted into (model id, version or None).

    Accepted, besides "owner/name" itself:
    * a link to the model page, with or without "https://", "www." or the short
      domain "hf.co", e.g. https://huggingface.co/dslim/bert-base-NER
    * a link to one version of it: the "Files" tab of a branch, tag or commit
      (.../tree/v1.0, .../tree/refs%2Fpr%2F3), a file in it (.../blob/v1.0/...,
      .../resolve/v1.0/...) or a commit page (.../commit/<sha>)

    Refused with a clear message: links to datasets or Spaces, and anything that
    is not owner/name.
    """
    original = text
    text = (text or "").strip()
    text = re.split(r"[?#]", text, maxsplit=1)[0]  # drop ?query and #fragment
    text = re.sub(r"^https?://", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"^(www\.)?(huggingface\.co|hf\.co)(/|$)", "", text, flags=re.IGNORECASE
    )
    parts = [p for p in text.split("/") if p]

    if parts and parts[0] in ("datasets", "spaces"):
        kind = "a dataset" if parts[0] == "datasets" else "a Space"
        raise HTTPException(
            status_code=400,
            detail=f"'{original.strip()}' is {kind}, not a model.",
        )

    revision = None
    if len(parts) > 2 and parts[2] in ("tree", "blob", "resolve", "commit"):
        # Links encode the "/" of a version name as %2F (refs%2Fpr%2F3)
        revision = unquote(parts[3]) if len(parts) > 3 else None
        parts = parts[:2]

    model_id = "/".join(parts)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", model_id):
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{original.strip()}' is not a Hugging Face model. Give owner/name "
                "(e.g. dslim/bert-base-NER) or the link to the model page."
            ),
        )
    return model_id, revision


def normalize_hf_model_id(text: str) -> str:
    """The model id (owner/name) of what a user typed or pasted."""
    return parse_hf_model_ref(text)[0]


def _check_hf_revision(revision: str) -> str:
    revision = revision.strip()
    if (
        len(revision) > 255
        or ".." in revision
        or not _HF_REVISION_RE.fullmatch(revision)
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{revision}' is not a valid version. Give a branch, a tag "
                "(e.g. v1.0), a pull request (refs/pr/3) or a commit hash."
            ),
        )
    return revision


def check_hf_model(model_id: str, revision: str | None = None):
    """
    Check a Hugging Face model chosen by the user before deploying the HF loader.

    `revision` is an optional version: a branch, a tag, a pull request
    (refs/pr/3) or a commit. It may also come from a pasted link
    (.../tree/v1.0). Without one, the current version of the main branch is used.
    The rules are checked on that version, and its commit is returned, so the
    deployment runs exactly the version that was checked.

    This is a light check with the public Hub API: the model exists and is public,
    is made with a library the loader supports (`transformers`, `timm`,
    `sentence-transformers`), has a task the loader serves for that library, has
    safetensors weights and needs no custom code. The loader applies its full rules (licence, size,
    security scans) again before it loads the model.

    Returns {"id", "sha", "task"}, with the commit the model was checked on.
    """
    model_id, link_revision = parse_hf_model_ref(model_id)
    revision = (revision or "").strip() or None
    if revision and link_revision and revision != link_revision:
        raise HTTPException(
            status_code=400,
            detail=(
                f"The link points to the version '{link_revision}' but the "
                f"version '{revision}' was given. Give only one of them."
            ),
        )
    revision = revision or link_revision
    if revision:
        revision = _check_hf_revision(revision)

    url = f"https://huggingface.co/api/models/{model_id}"
    if revision:
        url += f"/revision/{quote(revision, safe='')}"
    shown = f"'{model_id}' (version '{revision}')" if revision else f"'{model_id}'"

    r = session.get(url, timeout=30)
    if r.status_code in (401, 403, 404):
        raise HTTPException(
            status_code=400,
            detail=f"{shown} was not found on Hugging Face, or it is private or gated.",
        )
    if not r.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Hugging Face could not be reached to check {shown}.",
        )
    info = r.json()

    reasons = []
    if info.get("private") or info.get("gated") or info.get("disabled"):
        reasons.append("it is not public")
    library = info.get("library_name")
    task = HF_TASK_ALIASES.get(info.get("pipeline_tag"), info.get("pipeline_tag"))
    if library not in HF_LOADER_LIBRARIES:
        reasons.append(
            f"its library is '{library}' (supported: "
            + ", ".join(HF_LOADER_LIBRARIES)
            + ")"
        )
    if task not in HF_LOADER_TASKS:
        reasons.append(f"its task '{task}' is not supported")
    elif library in HF_LOADER_LIBRARIES and task not in HF_LOADER_LIBRARIES[library]:
        reasons.append(f"its task '{task}' is not supported for '{library}' models")
    model_type = (info.get("config") or {}).get("model_type")
    unsupported = hf_unsupported_architecture(
        info.get("id") or model_id, library, info.get("config") or {}
    )
    if unsupported:
        reasons.append(unsupported)
    if task == "table-question-answering" and model_type not in (None, "tapas"):
        # transformers 5 removed TAPEX; its pipeline runs TAPAS models only
        reasons.append(
            f"only TAPAS models can answer questions on tables "
            f"(this is a '{model_type}' model)"
        )
    tags = info.get("tags") or []
    if "custom_code" in tags or (info.get("config") or {}).get("auto_map"):
        reasons.append("it needs custom code")
    files = [s.get("rfilename", "") for s in info.get("siblings") or []]
    if not any(f.endswith(".safetensors") for f in files):
        reasons.append("it has no safetensors weights")
    if reasons:
        raise HTTPException(
            status_code=400,
            detail=f"{shown} cannot be deployed with this tool: "
            + "; ".join(reasons)
            + ".",
        )
    return {"id": info["id"], "sha": info["sha"], "task": task}


def hf_storage_is_configured(storage: dict) -> bool:
    """
    Tell if the user filled in all the storage (rclone) fields of the HF loader
    form. Only then is their storage mounted, and the downloaded models kept there.
    """
    return all(v for k, v in storage.items() if k.startswith("rclone"))


def resolve_hf_model(general: dict):
    """
    Choose the model to deploy with the HF loader, from the "general" section of
    the user configuration.

    A custom model id, if given, wins over the dropdown and is checked now, at
    the version the user chose (if any). A dropdown model comes from the
    catalogue, where it was already checked, and is pinned to that commit.
    Returns {"id", "sha", "task"}.
    """
    custom_id = (general.get("custom_model_id") or "").strip()
    custom_revision = (general.get("custom_model_revision") or "").strip()
    if custom_id:
        return check_hf_model(custom_id, custom_revision or None)
    if custom_revision:
        raise HTTPException(
            status_code=400,
            detail=(
                "A version can only be chosen for a custom model. Give the "
                "custom model too, or leave the version empty."
            ),
        )

    entry = hf_catalog().get(general.get("model_id") or "")
    if not entry:
        raise HTTPException(
            status_code=400,
            detail="Choose a model from the list, or give a custom Hugging Face model.",
        )
    return {"id": entry["model_id"], "sha": entry["sha"], "task": entry["task"]}


@cached(cache=TTLCache(maxsize=1024, ttl=10000 * 60 * 60))
def gpu_specs():
    # Check if datacenter info file is available
    pth = papiconf.main_path.parent / "var" / "gpu_models.csv"
    if not pth.is_file():
        return {}

    # Load datacenter info
    models: dict[str, dict[str, str | int | float]] = {}
    with open(pth, "r") as f:
        reader = csv.DictReader(f, delimiter=",")
        if not reader.fieldnames:
            raise ValueError("CSV is missing fieldnames")
        dc_keys = list(reader.fieldnames)
        dc_keys.remove("name")
        for row in reader:
            for k, v in row.items():
                if k == "name":
                    name = v
                    models[name] = dict.fromkeys(dc_keys, 0)
                else:
                    models[name][k] = float(v)

    return models


@cached(cache=TTLCache(maxsize=1024, ttl=10000 * 60 * 60))
def cpu_specs():
    """
    The key os the cpu_models dict is not only the modelname but the tuple
    (modelname, datacenter) because due to virtualization, the Hypervisor can assign
    the same modelname to different processor in different datacenters.
    """

    # Check if datacenter info file is available
    pth = papiconf.main_path.parent / "var" / "cpu_models.csv"
    if not pth.is_file():
        return {}

    # Add some defaults in case a datacenter has not provided values
    defaults = {"norm_factor": 30, "tdp_per_core": 10}

    # Load datacenter info
    models: dict[str, dict[str, str | int | float]] = {}
    with open(pth, "r") as f:
        reader = csv.DictReader(f, delimiter=",")
        if not reader.fieldnames:
            raise ValueError("CSV is missing fieldnames")
        dc_keys = list(reader.fieldnames)
        dc_keys.remove("name")
        dc_keys.remove("cloud")
        dc_keys.remove("notes")
        for row in reader:
            for k, v in row.items():
                if k == "name":
                    name = v
                elif k == "cloud":
                    name = (name, v)
                    models[name] = dict.fromkeys(dc_keys, 0)
                elif k == "notes":
                    continue
                else:
                    if not v:
                        print(f"CPU model {name} is missing specifications: {k}.")
                        v = defaults.get(k, "")
                    models[name][k] = float(v)

    return models
