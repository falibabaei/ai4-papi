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
    assert skipped["No DOI"] == "no DataCite record"
    assert len(skipped) == 5


def test_duplicate_subdomains_get_unique_keys():
    apps = [
        serve_app(7, "https://same.serve.scilifelab.se", name="A"),
        serve_app(8, "https://same.serve.scilifelab.se", name="B"),
    ]
    records = [datacite_record("a", 7), datacite_record("b", 8)]
    catalog, _ = serve.build_catalog(apps, records)
    assert set(catalog) == {"same", "same-8"}
