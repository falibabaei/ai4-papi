"""
Tests for the SciLifeLab Serve catalog (no network: fixtures follow the format of
the Serve OpenAPI and of the DataCite records of SciLifeLab Serve).
"""

from ai4papi import scilifelab_serve as serve


def datacite_record(
    suffix,
    serve_id,
    image="docker.io/long2406/ths-admet-ai:1.0.0",
    port="8080",
    mounted="False",
    mount_path="None",
    deployment="https://admet-ai.serve.scilifelab.se",
    relations=(),
    registered="2026-10-08T15:03:59.000Z",
):
    tech = (
        f"URL of latest version deployment: {deployment}; "
        f"Docker image: {image}; Docker image port: {port}; "
        f"Mounted volume: {mounted}; Volume mount path: {mount_path}; "
        "App source code URL: https://github.com/pharmbio/ths-models;"
    )
    related = [
        {
            "relatedIdentifier": f"https://{image}",
            "relatedIdentifierType": "URL",
            "relationType": "IsVariantFormOf",
            "resourceTypeGeneral": "Software",
        },
        {
            "relatedIdentifier": "10.1093/bioinformatics/btae416",
            "relatedIdentifierType": "DOI",
            "relationType": "IsSupplementTo",
            "resourceTypeGeneral": "JournalArticle",
        },
    ] + [
        {
            "relatedIdentifier": doi,
            "relatedIdentifierType": "DOI",
            "relationType": rel,
        }
        for rel, doi in relations
    ]
    return {
        "id": f"10.82595/scilifelab.{suffix}",
        "type": "dois",
        "attributes": {
            "doi": f"10.82595/scilifelab.{suffix}",
            "titles": [{"title": "ADMET-ai"}],
            "descriptions": [
                {
                    "description": "Hosted instance of ADMET-ai predictive models",
                    "descriptionType": "Abstract",
                },
                {"description": tech, "descriptionType": "TechnicalInfo"},
            ],
            "relatedIdentifiers": related,
            "alternateIdentifiers": [
                {
                    "alternateIdentifier": f"oai:serve.scilifelab.se:{suffix}",
                    "alternateIdentifierType": "oai",
                },
                {
                    "alternateIdentifier": f"scilifelab-serve:{serve_id}",
                    "alternateIdentifierType": "Other",
                },
            ],
            "url": f"https://serve.scilifelab.se/records/{suffix}",
            "registered": registered,
        },
    }


def serve_app(serve_id, url, name="ADMET-ai predictive models", **kw):
    app = {
        "id": serve_id,
        "name": name,
        "url": url,
        "description": "ADMET predictions",
        "access": "public",
        "app_status": "Running",
        "app_type": "Custom App",
        "updated_on": "2026-10-08T15:03:59Z",
    }
    app.update(kw)
    return app


def test_parse_technical_info():
    info = serve.parse_technical_info(
        "URL of latest version deployment: https://x.serve.scilifelab.se/start; "
        "Docker image: ghcr.io/org/img:2.0; Docker image port: 7860; "
        "Mounted volume: False; Volume mount path: None;"
    )
    assert info["URL of latest version deployment"] == (
        "https://x.serve.scilifelab.se/start"
    )
    assert info["Docker image"] == "ghcr.io/org/img:2.0"
    assert info["Docker image port"] == "7860"
    assert info["Volume mount path"] == "None"


def test_split_image():
    s = serve.split_image
    assert s("https://docker.io/long2406/ths-admet-ai:1.0.0") == {
        "registry": "docker.io",
        "image": "docker.io/long2406/ths-admet-ai",
        "tag": "1.0.0",
    }
    assert s("user/img")["image"] == "docker.io/user/img"
    assert s("user/img")["tag"] == "latest"
    assert s("ghcr.io/org/img:v1")["registry"] == "ghcr.io"
    assert s("registry.example.org:5000/org/img")["tag"] == "latest"
    assert s("registry.example.org:5000/org/img")["registry"] == (
        "registry.example.org:5000"
    )
    digest = s("ghcr.io/org/img@sha256:abc")
    assert digest["image"] == "ghcr.io/org/img@sha256:abc"
    assert digest["tag"] == ""
    assert s("") is None
    assert s("None") is None


def test_parse_datacite_record():
    rec = serve.parse_datacite_record(
        datacite_record(
            "xa7v0-fk605",
            5684,
            relations=[("IsVersionOf", "10.82595/SCILIFELAB.zraf6-gep95")],
        )
    )
    assert rec["serve_id"] == 5684
    assert rec["image"]["image"] == "docker.io/long2406/ths-admet-ai"
    assert rec["image"]["tag"] == "1.0.0"
    assert rec["port"] == 8080
    assert rec["mounted_volume"] is False
    assert rec["mount_path"] == ""
    assert rec["is_concept"] is False
    assert rec["concept_doi"] == "10.82595/scilifelab.zraf6-gep95"
    assert rec["source_code"] == "https://github.com/pharmbio/ths-models"
    assert rec["publications"] == ["10.1093/bioinformatics/btae416"]


def test_serve_id_from_list_endpoint():
    # The DataCite list endpoint names the field `identifiers`, not
    # `alternateIdentifiers`
    r = datacite_record("abc", 1919)
    r["attributes"]["identifiers"] = [
        {
            "identifier": i["alternateIdentifier"],
            "identifierType": i["alternateIdentifierType"],
        }
        for i in r["attributes"].pop("alternateIdentifiers")
    ]
    assert serve.parse_datacite_record(r)["serve_id"] == 1919


def test_record_without_serve_id_is_ignored():
    r = datacite_record("abc", 1)
    r["attributes"]["alternateIdentifiers"] = []
    assert serve.parse_datacite_record(r) is None


def test_latest_version_is_kept():
    concept = datacite_record(
        "concept",
        10,
        image="docker.io/u/app:2.0",
        relations=[("HasVersion", "10.82595/scilifelab.v1")],
        registered="2026-12-01T00:00:00.000Z",
    )
    v1 = datacite_record(
        "v1",
        10,
        image="docker.io/u/app:1.0",
        relations=[("IsVersionOf", "10.82595/scilifelab.concept")],
        registered="2026-01-01T00:00:00.000Z",
    )
    v2 = datacite_record(
        "v2",
        10,
        image="docker.io/u/app:2.0",
        relations=[("IsVersionOf", "10.82595/scilifelab.concept")],
        registered="2026-06-01T00:00:00.000Z",
    )
    parsed = serve.latest_records(
        [serve.parse_datacite_record(r) for r in (concept, v1, v2)]
    )
    assert parsed[10]["doi"] == "10.82595/scilifelab.v2"
    assert parsed[10]["image"]["tag"] == "2.0"


def test_build_catalog():
    apps = [
        serve_app(5684, "https://admet-ai.serve.scilifelab.se/redoc"),
        serve_app(1, "https://stopped.serve.scilifelab.se", app_status="Deleted"),
        serve_app(2, "https://volume.serve.scilifelab.se", name="Volume app"),
        serve_app(3, "https://quay.serve.scilifelab.se", name="Quay app"),
        serve_app(4, "https://badport.serve.scilifelab.se", name="Bad port"),
        serve_app(5, "https://nodoi.serve.scilifelab.se", name="No DOI"),
    ]
    records = [
        datacite_record("a", 5684),
        datacite_record("b", 1),
        datacite_record("c", 2, mounted="True", mount_path="/home/user/data"),
        datacite_record("d", 3, image="quay.io/org/img:1"),
        datacite_record("e", 4, port="80"),
    ]
    catalog, skipped = serve.build_catalog(apps, records)

    assert list(catalog) == ["admet-ai"]
    app = catalog["admet-ai"]
    assert app["docker_image"] == "docker.io/long2406/ths-admet-ai"
    assert app["docker_tag"] == "1.0.0"
    assert app["port"] == 8080
    assert app["subpath"] == "/redoc"
    assert app["doi"] == "10.82595/scilifelab.a"

    assert skipped["Volume app"] == "needs a mounted volume"
    assert skipped["Quay app"].startswith("registry quay.io")
    assert skipped["Bad port"] == "invalid port 80"
    assert skipped["No DOI"] == "no deployment info and no DataCite record"
    assert len(skipped) == 5
    assert app["metadata_source"] == "datacite"
    assert app["resources"] == {}


def test_duplicate_subdomains_get_unique_keys():
    apps = [
        serve_app(7, "https://same.serve.scilifelab.se", name="A"),
        serve_app(8, "https://same.serve.scilifelab.se", name="B"),
    ]
    records = [datacite_record("a", 7), datacite_record("b", 8)]
    catalog, _ = serve.build_catalog(apps, records)
    assert set(catalog) == {"same", "same-8"}


# --------------------------------------------------------------------------------------
# Serve API with `deployment` block (Serve >= Jan 2027), values from the example JSON
# sent by SciLifeLab Serve in Dec 2026
# --------------------------------------------------------------------------------------


def serve_app_v2(serve_id, subdomain, app_type, doi, **deployment):
    dep = {
        "cpu_lim": "2000m",
        "ram_lim": "4Gi",
        "gpu_lim": 0,
        "ephmem_lim": "5000Mi",
        "chart": "ghcr.io/scilifelabdatacentre/serve-charts/custom-app:1.1.11",
        "image": None,
        "port": None,
        "user_id": 1000,
        "mounted_volume_path": "/",
        "upload_size": "100M",
        "mounted_volume": False,
    }
    dep.update(deployment)
    return {
        "id": serve_id,
        "name": subdomain.title(),
        "url": f"https://{subdomain}.serve.scilifelab.se",
        "description": "",
        "access": "public",
        "doi": doi,
        "deployment": dep,
        "app_status": "Running",
        "app_type": app_type,
    }


EXAMPLE_V2 = [
    serve_app_v2(
        6023,
        "breast-cell-expression-explorer",
        "ShinyProxy App",
        "10.82595/scilifelab.567a8-xy048",
        image="docker.io/dfnacer/breast-cell-expression-explorer:20261207-1058",
        port=3838,
        user_id=None,
        chart="ghcr.io/scilifelabdatacentre/serve-charts/shinyproxy:1.4.17",
    ),
    serve_app_v2(
        3176,
        "repuragent",
        "Gradio App",
        "10.82595/scilifelab.8tmrq-c4367",
        image="docker.io/long2406/repuragent:v12.0.0",
        port=7860,
        mounted_volume=True,
        mounted_volume_path="/home/data",
    ),
    serve_app_v2(
        2927,
        "prats2026",
        "TissUUmaps App",
        None,
        mounted_volume=True,
        mounted_volume_path=None,
        user_id=None,
    ),
    serve_app_v2(
        1552,
        "mmatt-dta",
        "Gradio App",
        "10.82595/SCILIFELAB.fhfh1-y2292",
        image="aleksaia/gradio-app:v15",
        port=7860,
        cpu_lim="12000m",
        ram_lim="48Gi",
        ephmem_lim="10000Mi",
    ),
]


def test_parse_quantities():
    assert serve.parse_cpu("2000m") == 2
    assert serve.parse_cpu("500m") == 1
    assert serve.parse_cpu("12000m") == 12
    assert serve.parse_cpu(4) == 4
    assert serve.parse_cpu(None) is None
    assert serve.parse_memory_mib("4Gi") == 4096
    assert serve.parse_memory_mib("48Gi") == 49152
    assert serve.parse_memory_mib("5000Mi") == 5000
    assert serve.parse_memory_mib("100M") == 96
    assert serve.parse_memory_mib("lots") is None


def test_parse_deployment():
    run = serve.parse_deployment(EXAMPLE_V2[3]["deployment"])
    assert run["image"]["image"] == "docker.io/aleksaia/gradio-app"
    assert run["image"]["tag"] == "v15"
    assert run["port"] == 7860
    assert run["mount_path"] == ""  # "/" means no volume
    assert run["resources"] == {
        "cpu_num": 12,
        "ram": 49152,
        "disk": 10000,
        "gpu_num": 0,
    }


def test_build_catalog_from_deployment_block():
    # No DataCite records at all: the deployment block is enough
    catalog, skipped = serve.build_catalog(EXAMPLE_V2, [])

    assert set(catalog) == {"breast-cell-expression-explorer", "mmatt-dta"}
    shiny = catalog["breast-cell-expression-explorer"]
    assert shiny["docker_image"] == (
        "docker.io/dfnacer/breast-cell-expression-explorer"
    )
    assert shiny["docker_tag"] == "20261207-1058"
    assert shiny["port"] == 3838
    assert shiny["user_id"] is None
    assert shiny["metadata_source"] == "serve-api"
    assert catalog["mmatt-dta"]["doi"] == "10.82595/scilifelab.fhfh1-y2292"

    assert skipped["Repuragent"] == "needs a mounted volume"
    assert skipped["Prats2026"] == "app type TissUUmaps App not supported"


def test_deployment_block_wins_over_datacite():
    app = serve_app_v2(
        5684,
        "admet-ai",
        "Custom App",
        "10.82595/scilifelab.new",
        image="docker.io/long2406/ths-admet-ai:2.0.0",
        port=8080,
    )
    catalog, _ = serve.build_catalog([app], [datacite_record("old", 5684)])
    entry = catalog["admet-ai"]
    assert entry["docker_tag"] == "2.0.0"  # DataCite fixture says 1.0.0
    assert entry["doi"] == "10.82595/scilifelab.new"
    # DataCite still adds what the Serve API does not have
    assert entry["source_code"] == "https://github.com/pharmbio/ths-models"


def test_apply_app_resources():
    limits = {
        "cpu_num": {"range": [1, 12]},
        "ram": {"range": [2000, 40000]},
        "disk": {"range": [1000, 50000]},
        "gpu_num": {"range": [0, 1]},
    }
    user = {"cpu_num": 2, "ram": 4000, "disk": 10000, "gpu_num": 0, "gpu_type": ""}

    # MMAtt-DTA: 12 CPUs, 48 Gi on Serve -> RAM capped at the tool's maximum
    out = serve.apply_app_resources(
        user, {"cpu_num": 12, "ram": 49152, "disk": 10000, "gpu_num": 0}, limits
    )
    assert out == {
        "cpu_num": 12,
        "ram": 40000,
        "disk": 10000,
        "gpu_num": 0,
        "gpu_type": "",
    }

    # A user asking for more than Serve uses keeps their values
    big = dict(user, cpu_num=8, ram=16000)
    out = serve.apply_app_resources(big, {"cpu_num": 2, "ram": 4096}, limits)
    assert (out["cpu_num"], out["ram"]) == (8, 16000)

    # DataCite-only apps have no resources: nothing changes
    assert serve.apply_app_resources(user, {}, limits) == user


def test_fetch_public_apps_from_file(tmp_path, monkeypatch):
    path = tmp_path / "apps.json"
    path.write_text('{"data": [{"id": 1}]}', encoding="utf-8")
    monkeypatch.setenv("SCILIFELAB_SERVE_APPS_FILE", str(path))
    assert serve.fetch_public_apps() == [{"id": 1}]
