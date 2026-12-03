"""Tests for the Hugging Face loader tool (ai4os-hf-loader).

They need no Nomad cluster and, except the live test, no network: the
Hugging Face Hub answers are faked. Run them with

    pytest tests/unit/test_hf_loader_tool.py

and the live check against the real Hub with

    HF_LIVE=1 pytest tests/unit/test_hf_loader_tool.py -k live
"""

import os
import re
import uuid

import pytest
from fastapi import HTTPException

import ai4papi.conf as papiconf
from ai4papi import utils

TOOL = "ai4os-hf-loader"


# --- configuration -----------------------------------------------------------
def test_tool_is_loaded_and_mapped():
    assert TOOL in papiconf.TOOLS
    assert papiconf.tools_nomad2id["hfloader"] == TOOL


def test_form_fields():
    general = papiconf.TOOLS[TOOL]["user"]["values"]["general"]
    assert general["docker_image"] == "ai4oshub/ai4os-hf-loader"
    assert general["model_id"] == ""
    assert general["custom_model_id"] == ""
    assert general["custom_model_revision"] == ""
    hardware = papiconf.TOOLS[TOOL]["user"]["values"]["hardware"]
    assert {"cpu_num", "gpu_num", "gpu_type", "ram", "disk"} <= set(hardware)


def test_nomad_job_template():
    """Every user placeholder is filled and the job name maps to the tool."""
    job_uuid = str(uuid.uuid1())
    values = {
        "JOB_UUID": job_uuid,
        "NAMESPACE": "ai4eosc",
        "DATACENTER": "",
        "PRIORITY": 50,
        "OWNER": "owner",
        "OWNER_NAME": "name",
        "OWNER_EMAIL": "e@mail",
        "TITLE": "title",
        "DESCRIPTION": "desc",
        "BASE_DOMAIN": "domain",
        "HOSTNAME": job_uuid,
        "DOCKER_IMAGE": "ai4oshub/ai4os-hf-loader",
        "DOCKER_TAG": "latest",
        "HF_MODEL": "google/vit-base-patch16-224",
        "HF_REVISION": "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
        "HF_TASK": "image-classification",
        "CPU_NUM": 4,
        "RAM": 8000,
        "DISK": 20000,
        "SHARED_MEMORY": 4e9,
        "GPU_NUM": 0,
        "GPU_MODELNAME": "",
        "RCLONE_CONFIG": "/srv/.rclone/rclone.conf",
        "RCLONE_CONFIG_RSHARE_URL": "https://share.cloud.ai4eosc.eu/remote.php/dav/files/u",
        "RCLONE_CONFIG_RSHARE_VENDOR": "nextcloud",
        "RCLONE_CONFIG_RSHARE_USER": "u",
        "RCLONE_CONFIG_RSHARE_PASS": "secret",
    }
    job = papiconf.TOOLS[TOOL]["nomad"].safe_substitute(values)
    body = job.split("*/", 1)[1]  # skip the explanatory comment
    assert re.findall(r"\$\{([A-Z_]+)\}", body) == []
    assert 'MODEL_REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"' in job

    # same regex as deployments/tools.py uses to find the tool of a job
    name = re.search(r'job "([^"]+)"', job).group(1)
    match = re.search(r"tool-(.*?)-[a-f0-9-]{36}", name)
    assert papiconf.tools_nomad2id[match.group(1)] == TOOL


# --- check of a custom model id ------------------------------------------------
class FakeResponse:
    def __init__(self, status_code, data=None):
        self.status_code = status_code
        self.ok = status_code < 400
        self._data = data

    def json(self):
        return self._data


GOOD = {
    "id": "google/vit-base-patch16-224",
    "sha": "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
    "pipeline_tag": "image-classification",
    "library_name": "transformers",
    "tags": ["transformers", "license:apache-2.0"],
    "private": False,
    "gated": False,
    "config": {"model_type": "vit"},
    "siblings": [{"rfilename": "config.json"}, {"rfilename": "model.safetensors"}],
}


# the real function, before the fixture below replaces it in every test
_SUPPORTED_MODEL_TYPES = utils.hf_supported_model_types


@pytest.fixture(autouse=True)
def no_supported_list(monkeypatch):
    """No list of supported architectures, unless a test gives one."""
    monkeypatch.setattr(utils, "hf_supported_model_types", lambda: None)


@pytest.fixture
def hub(monkeypatch):
    """Fake Hub: maps a model id to a FakeResponse, records the calls."""
    answers, calls = {}, []

    def get(url, **kwargs):
        calls.append(url)
        return answers[url.rsplit("/api/models/", 1)[1]]

    monkeypatch.setattr(utils.session, "get", get)
    return answers, calls


def test_eligible_custom_model(hub):
    answers, _ = hub
    answers["google/vit-base-patch16-224"] = FakeResponse(200, GOOD)
    model = utils.check_hf_model(" google/vit-base-patch16-224 ")
    assert model == {
        "id": "google/vit-base-patch16-224",
        "sha": GOOD["sha"],
        "task": "image-classification",
    }


def test_ineligible_custom_model_lists_all_reasons(hub):
    answers, _ = hub
    answers["a/b"] = FakeResponse(
        200,
        {
            **GOOD,
            "id": "a/b",
            "gated": "auto",
            "pipeline_tag": "text-generation",
            "library_name": "keras",
            "tags": ["custom_code"],
            "siblings": [{"rfilename": "pytorch_model.bin"}],
        },
    )
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("a/b")
    assert err.value.status_code == 400
    for reason in ("not public", "text-generation", "keras", "custom code", "safetensors"):
        assert reason in err.value.detail


@pytest.mark.parametrize(
    "library, task",
    [
        ("timm", "image-classification"),
        ("timm", "image-feature-extraction"),
        ("sentence-transformers", "sentence-similarity"),
        ("sentence-transformers", "feature-extraction"),
        ("transformers", "zero-shot-image-classification"),
        ("transformers", "depth-estimation"),
    ],
)
def test_other_libraries_and_new_tasks(hub, library, task):
    answers, _ = hub
    answers["a/b"] = FakeResponse(
        200, {**GOOD, "id": "a/b", "library_name": library, "pipeline_tag": task}
    )
    assert utils.check_hf_model("a/b")["task"] == task


@pytest.mark.parametrize(
    "library, task",
    [
        ("timm", "text-classification"),
        ("transformers", "sentence-similarity"),
    ],
)
def test_task_must_be_served_for_the_library(hub, library, task):
    answers, _ = hub
    answers["a/b"] = FakeResponse(
        200, {**GOOD, "id": "a/b", "library_name": library, "pipeline_tag": task}
    )
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("a/b")
    assert f"not supported for '{library}' models" in err.value.detail


@pytest.mark.parametrize("status, expected", [(404, 400), (401, 400), (503, 502)])
def test_missing_or_unreachable(hub, status, expected):
    answers, _ = hub
    answers["x/y"] = FakeResponse(status)
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("x/y")
    assert err.value.status_code == expected


@pytest.mark.parametrize("bad", ["gpt2", "a/b/c", "../etc/passwd", "a b/c", ""])
def test_malformed_ids_never_reach_the_hub(hub, bad):
    _, calls = hub
    with pytest.raises(HTTPException):
        utils.check_hf_model(bad)
    assert calls == []


# --- against the real Hub (opt-in) ----------------------------------------------
@pytest.mark.skipif(not os.getenv("HF_LIVE"), reason="set HF_LIVE=1 to call the Hub")
@pytest.mark.parametrize(
    "model_id, eligible",
    [
        ("google/vit-base-patch16-224", True),
        ("distilbert/distilbert-base-uncased-finetuned-sst-2-english", True),
        ("openai/whisper-tiny", True),
        ("sentence-transformers/all-MiniLM-L6-v2", True),  # sentence-similarity
        ("microsoft/phi-2", False),  # text generation: not served by this tool
    ],
)
def test_live(model_id, eligible):
    if eligible:
        model = utils.check_hf_model(model_id)
        assert len(model["sha"]) == 40
    else:
        with pytest.raises(HTTPException):
            utils.check_hf_model(model_id)


# --- tool list while the tool is not yet in tools-catalog ------------------------
def test_tool_list_when_catalogue_lags_behind(monkeypatch):
    """A tool configured in PAPI but not yet in tools-catalog must not break the
    list, and catalogue tools that PAPI does not support are left out."""
    from ai4papi.routers.v1.catalog import common
    from ai4papi.routers.v1.catalog.tools import Tools

    gitmodules = """
[submodule "ai4os-llm"]
\tpath = ai4os-llm
\turl = https://github.com/ai4os/ai4os-llm
[submodule "some-future-tool"]
\tpath = some-future-tool
\turl = https://github.com/ai4os/some-future-tool.git
"""

    class Answer:
        text = gitmodules

    monkeypatch.setattr(common.session, "get", lambda url, **kw: Answer())
    # bypass the 6 h cache of get_items
    items = type(Tools).get_items.__wrapped__(Tools)

    assert TOOL in papiconf.TOOLS  # configured in PAPI ...
    assert TOOL not in items  # ... but not in the catalogue yet: no KeyError
    assert "some-future-tool" not in items  # not supported by PAPI
    assert items["ai4os-llm"]["url"] == "https://github.com/ai4os/ai4os-llm"


# --- which model is deployed: custom id or catalogue ---------------------------
CATALOGUE = {
    "google/vit-base-patch16-224": {
        "model_id": "google/vit-base-patch16-224",
        "sha": "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
        "task": "image-classification",
    }
}
NER = {
    **GOOD,
    "id": "dslim/bert-base-NER",
    "sha": "d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc",
    "pipeline_tag": "token-classification",
}


@pytest.fixture
def catalogue(monkeypatch):
    monkeypatch.setattr(utils, "hf_catalog", lambda: CATALOGUE)


def test_custom_model_outside_the_catalogue_is_used(hub, catalogue):
    answers, calls = hub
    answers["dslim/bert-base-NER"] = FakeResponse(200, NER)
    general = {
        "model_id": "google/vit-base-patch16-224",  # dropdown still has a value
        "custom_model_id": "dslim/bert-base-NER",
    }
    assert "dslim/bert-base-NER" not in CATALOGUE
    assert utils.resolve_hf_model(general) == {
        "id": "dslim/bert-base-NER",
        "sha": NER["sha"],
        "task": "token-classification",
    }
    assert len(calls) == 1  # the custom model was checked on the Hub


def test_ineligible_custom_model_is_refused_not_replaced(hub, catalogue):
    answers, _ = hub
    answers["microsoft/phi-2"] = FakeResponse(
        200, {**GOOD, "id": "microsoft/phi-2", "pipeline_tag": "text-generation"}
    )
    general = {
        "model_id": "google/vit-base-patch16-224",
        "custom_model_id": "microsoft/phi-2",
    }
    with pytest.raises(HTTPException) as err:
        utils.resolve_hf_model(general)
    assert "text-generation" in err.value.detail  # no silent fallback


def test_catalogue_model_needs_no_hub_call(hub, catalogue):
    _, calls = hub
    model = utils.resolve_hf_model(
        {"model_id": "google/vit-base-patch16-224", "custom_model_id": "  "}
    )
    assert model["sha"] == CATALOGUE["google/vit-base-patch16-224"]["sha"]
    assert calls == []


def test_no_model_chosen(hub, catalogue):
    with pytest.raises(HTTPException) as err:
        utils.resolve_hf_model({"model_id": "", "custom_model_id": ""})
    assert err.value.status_code == 400


# --- what users may type or paste ----------------------------------------------
@pytest.mark.parametrize(
    "typed",
    [
        "dslim/bert-base-NER",
        "  dslim/bert-base-NER/ ",
        "https://huggingface.co/dslim/bert-base-NER",
        "http://huggingface.co/dslim/bert-base-NER/",
        "huggingface.co/dslim/bert-base-NER",
        "https://www.huggingface.co/dslim/bert-base-NER",
        "https://hf.co/dslim/bert-base-NER",
        "HTTPS://HuggingFace.co/dslim/bert-base-NER",
        "https://huggingface.co/dslim/bert-base-NER?library=transformers",
        "https://huggingface.co/dslim/bert-base-NER#model-description",
        "https://huggingface.co/dslim/bert-base-NER/tree/main",
        "https://huggingface.co/dslim/bert-base-NER/blob/main/config.json",
        "https://huggingface.co/dslim/bert-base-NER/tree/",
    ],
)
def test_links_and_ids_are_accepted(typed):
    assert utils.normalize_hf_model_id(typed) == "dslim/bert-base-NER"


@pytest.mark.parametrize(
    "typed, revision",
    [
        ("dslim/bert-base-NER", None),
        ("https://huggingface.co/dslim/bert-base-NER/tree/v1.0", "v1.0"),
        ("https://huggingface.co/dslim/bert-base-NER/tree/refs%2Fpr%2F3", "refs/pr/3"),
        ("https://huggingface.co/dslim/bert-base-NER/blob/v2/config.json", "v2"),
        ("https://huggingface.co/dslim/bert-base-NER/resolve/main/x.json", "main"),
        ("https://huggingface.co/dslim/bert-base-NER/commit/abc123", "abc123"),
    ],
)
def test_versions_in_links(typed, revision):
    assert utils.parse_hf_model_ref(typed) == ("dslim/bert-base-NER", revision)


@pytest.mark.parametrize(
    "typed, message",
    [
        ("https://huggingface.co/datasets/stanfordnlp/imdb", "is a dataset"),
        ("https://huggingface.co/spaces/gradio/hello_world", "is a Space"),
        ("https://huggingface.co/gpt2", "not a Hugging Face model"),
        ("https://example.org/dslim/bert-base-NER", "not a Hugging Face model"),
        ("https://huggingface.co/", "not a Hugging Face model"),
    ],
)
def test_links_that_are_refused(typed, message):
    with pytest.raises(HTTPException) as err:
        utils.normalize_hf_model_id(typed)
    assert err.value.status_code == 400
    assert message in err.value.detail


def test_pasted_link_is_checked_as_its_model_id(hub):
    answers, calls = hub
    answers["dslim/bert-base-NER"] = FakeResponse(200, NER)
    model = utils.check_hf_model("https://huggingface.co/dslim/bert-base-NER")
    assert model["id"] == "dslim/bert-base-NER"
    assert calls == ["https://huggingface.co/api/models/dslim/bert-base-NER"]


# --- choosing a version of a custom model ---------------------------------------
NER_V1 = {**NER, "sha": "1111111111111111111111111111111111111111"}


def test_version_is_checked_and_pinned(hub):
    answers, calls = hub
    answers["dslim/bert-base-NER/revision/v1.0"] = FakeResponse(200, NER_V1)
    model = utils.check_hf_model("dslim/bert-base-NER", " v1.0 ")
    assert model["sha"] == NER_V1["sha"]  # the commit of that version
    assert calls == [
        "https://huggingface.co/api/models/dslim/bert-base-NER/revision/v1.0"
    ]


def test_version_from_a_link(hub):
    answers, calls = hub
    answers["dslim/bert-base-NER/revision/refs%2Fpr%2F3"] = FakeResponse(200, NER_V1)
    link = "https://huggingface.co/dslim/bert-base-NER/tree/refs%2Fpr%2F3"
    assert utils.check_hf_model(link)["sha"] == NER_V1["sha"]
    assert calls[0].endswith("/revision/refs%2Fpr%2F3")  # "/" stays encoded


def test_same_version_in_link_and_field(hub):
    answers, _ = hub
    answers["dslim/bert-base-NER/revision/v1.0"] = FakeResponse(200, NER_V1)
    link = "https://huggingface.co/dslim/bert-base-NER/tree/v1.0"
    assert utils.check_hf_model(link, "v1.0")["sha"] == NER_V1["sha"]


def test_different_versions_in_link_and_field(hub):
    _, calls = hub
    link = "https://huggingface.co/dslim/bert-base-NER/tree/v1.0"
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model(link, "v2.0")
    assert "'v1.0'" in err.value.detail and "'v2.0'" in err.value.detail
    assert calls == []


def test_unknown_version(hub):
    answers, _ = hub
    answers["dslim/bert-base-NER/revision/v9"] = FakeResponse(404)
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("dslim/bert-base-NER", "v9")
    assert err.value.status_code == 400
    assert "version 'v9'" in err.value.detail


def test_old_version_failing_the_rules_is_refused(hub):
    answers, _ = hub
    answers["dslim/bert-base-NER/revision/v0.1"] = FakeResponse(
        200, {**NER, "siblings": [{"rfilename": "pytorch_model.bin"}]}
    )
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("dslim/bert-base-NER", "v0.1")
    assert "version 'v0.1'" in err.value.detail
    assert "safetensors" in err.value.detail


@pytest.mark.parametrize("bad", ["../main", "v1 0", "a" * 256, "refs/../x", "-x?"])
def test_invalid_versions_never_reach_the_hub(hub, bad):
    _, calls = hub
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("dslim/bert-base-NER", bad)
    assert "not a valid version" in err.value.detail
    assert calls == []


def test_resolve_uses_the_version(hub, catalogue):
    answers, _ = hub
    answers["dslim/bert-base-NER/revision/v1.0"] = FakeResponse(200, NER_V1)
    model = utils.resolve_hf_model(
        {
            "model_id": "",
            "custom_model_id": "dslim/bert-base-NER",
            "custom_model_revision": "v1.0",
        }
    )
    assert model["sha"] == NER_V1["sha"]


def test_version_without_custom_model_is_refused(hub, catalogue):
    with pytest.raises(HTTPException) as err:
        utils.resolve_hf_model(
            {
                "model_id": "google/vit-base-patch16-224",
                "custom_model_id": "",
                "custom_model_revision": "v1.0",
            }
        )
    assert "custom model" in err.value.detail


def test_text_to_speech_models_are_text_to_audio(hub):
    answers, _ = hub
    answers["a/voice"] = FakeResponse(
        200, {**GOOD, "id": "a/voice", "pipeline_tag": "text-to-speech"}
    )
    assert utils.check_hf_model("a/voice")["task"] == "text-to-audio"


def test_table_models_must_be_tapas(hub):
    answers, _ = hub
    table = {**GOOD, "id": "a/b", "pipeline_tag": "table-question-answering"}
    answers["a/b"] = FakeResponse(200, {**table, "config": {"model_type": "bart"}})
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("a/b")
    assert "only TAPAS models" in err.value.detail
    answers["a/b"] = FakeResponse(200, {**table, "config": {"model_type": "tapas"}})
    assert utils.check_hf_model("a/b")["task"] == "table-question-answering"


# --- architectures the loader image can run --------------------------------------
SUPPORTED = {
    "transformers": "5.24.1",
    "model_types": ["bert", "vit", "distilbert"],
    "timm": "1.0.31",
    "timm_architectures": ["resnet50"],
}


@pytest.fixture
def supported(monkeypatch):
    monkeypatch.setattr(utils, "hf_supported_model_types", lambda: SUPPORTED)


def test_known_architecture_passes(hub, supported):
    answers, _ = hub
    vit = {**GOOD, "id": "a/b", "config": {"model_type": "vit"}}
    answers["a/b"] = FakeResponse(200, vit)
    assert utils.check_hf_model("a/b")["id"] == "a/b"


def test_unknown_model_type_is_refused(hub, supported):
    answers, _ = hub
    answers["a/b"] = FakeResponse(
        200, {**GOOD, "id": "a/b", "config": {"model_type": "brand_new_arch"}}
    )
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("a/b")
    assert (
        "model type 'brand_new_arch' is not supported by transformers 5.24.1"
        in err.value.detail
    )


def test_timm_architecture_is_checked(hub, supported):
    answers, _ = hub
    timm = {**GOOD, "library_name": "timm", "config": {}}
    answers["timm/resnet50.a1_in1k"] = FakeResponse(
        200, {**timm, "id": "timm/resnet50.a1_in1k"}
    )
    assert utils.check_hf_model("timm/resnet50.a1_in1k")["id"]
    answers["timm/fancynet.in1k"] = FakeResponse(
        200, {**timm, "id": "timm/fancynet.in1k"}
    )
    with pytest.raises(HTTPException) as err:
        utils.check_hf_model("timm/fancynet.in1k")
    assert "timm architecture 'fancynet'" in err.value.detail


def test_without_the_list_nothing_is_checked(hub):
    answers, _ = hub
    answers["a/b"] = FakeResponse(
        200, {**GOOD, "id": "a/b", "config": {"model_type": "brand_new_arch"}}
    )
    assert utils.check_hf_model("a/b")["id"] == "a/b"


def test_supported_list_errors_mean_no_check(monkeypatch):
    def fail(url, **kwargs):
        raise OSError("GitHub down")

    monkeypatch.setattr(utils.session, "get", fail)
    # without the day-long cache of cachetools
    load = getattr(_SUPPORTED_MODEL_TYPES, "__wrapped__", _SUPPORTED_MODEL_TYPES)
    assert load() is None


# --- models kept on the user's storage ------------------------------------------
def test_job_puts_the_hf_cache_on_the_storage():
    job = papiconf.TOOLS[TOOL]["nomad"].template
    assert 'task "storage_mount"' in job and 'task "storage_cleanup"' in job
    assert 'HF_HOME        = "/storage/hf-cache"' in job
    main = job.split('task "main"', 1)[1]
    assert '"/nomad-storage/${JOB_UUID}:/storage:shared"' in main


def test_form_has_the_storage_section():
    storage = papiconf.TOOLS[TOOL]["user"]["values"]["storage"]
    assert set(storage) == {
        "rclone_conf",
        "rclone_url",
        "rclone_vendor",
        "rclone_user",
        "rclone_password",
    }
    # empty by default: storage is optional
    assert not utils.hf_storage_is_configured(storage)


@pytest.mark.parametrize(
    "url, user, password, configured",
    [
        ("https://share.cloud.ai4eosc.eu/remote.php/dav/files/u", "u", "p", True),
        ("https://share.cloud.ai4eosc.eu/remote.php/dav/files/u", "u", "", False),
        ("", "u", "p", False),
    ],
)
def test_storage_is_mounted_only_with_all_credentials(url, user, password, configured):
    storage = {
        "rclone_conf": "/srv/.rclone/rclone.conf",
        "rclone_url": url,
        "rclone_vendor": "nextcloud",
        "rclone_user": user,
        "rclone_password": password,
    }
    assert utils.hf_storage_is_configured(storage) is configured
