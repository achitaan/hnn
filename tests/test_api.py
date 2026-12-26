"""FastAPI endpoint tests for NeuroGenesis Brain Studio."""

from __future__ import annotations

from fastapi.testclient import TestClient

from neurogenesis.server.app import create_app


def test_api_end_to_end_lifecycle() -> None:
    app = create_app()
    client = TestClient(app)

    page = client.get("/")
    assert page.status_code == 200
    for asset in ("/static/app.js", "/static/styles.css"):
        assert asset in page.text
        response = client.get(asset)
        assert response.status_code == 200 and response.content

    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["dales_law_verified"] is True

    info = client.get("/api/info").json()
    assert len(info["stages"]) == 6
    assert info["summary"]["n_neurons"] == 1028

    concepts = client.get("/api/concepts").json()
    assert len(concepts["core_concepts"]) == 24
    assert len(concepts["novel_concepts"]) == 6

    # Perception by concept (Vision only)
    p = client.post("/api/perceive", json={"concept": "apple", "modalities": ["vision"]})
    assert p.status_code == 200
    pdata = p.json()
    assert pdata["strictly_sequential"] is True
    assert pdata["simultaneous_count"] == 0
    assert pdata["total_spikes"] > 0
    assert len(pdata["events"]) == pdata["total_spikes"]

    # Perception by novel compositional phrase
    p_phr = client.post("/api/perceive", json={"words": ["cold", "sweet"]})
    assert p_phr.status_code == 200
    assert p_phr.json()["strictly_sequential"] is True

    # Lesion simulation and reset
    les = client.post("/api/lesion", json={"fraction": 0.15, "seed": 7})
    assert les.status_code == 200
    assert les.json()["lesioned_count"] > 0

    rst = client.post("/api/reset")
    assert rst.status_code == 200
    assert rst.json()["lesioned_count"] == 0

    # Live teaching + sleep
    teach = client.post("/api/teach", json={"word": "orange", "from_novel": "orange", "n_exposures": 4, "sleep_after": False})
    assert teach.status_code == 200
    assert teach.json()["teach"]["word"] == "orange"

    slp = client.post("/api/sleep", json={"cycles": 1})
    assert slp.status_code == 200
    assert slp.json()["sleep"]["sleep_cycles"] >= 1


def test_serve_uses_selected_checkpoints_and_results(tmp_path, monkeypatch):
    import uvicorn
    from neurogenesis import cli

    ckpt, results = tmp_path / "new", tmp_path / "results"
    results.mkdir()
    (results / "benchmark_report.json").write_text('{"example": 42}')
    started = []

    def run(app, **kwargs):
        started.append(kwargs["port"])
        assert app.state.runtime.checkpoint_dir == ckpt
        assert app.state.runtime.results_dir == results
        assert TestClient(app).get("/api/benchmarks").json()["report"] == {"example": 42}

    monkeypatch.setattr(uvicorn, "run", run)
    assert cli.main(["--checkpoint-dir", str(ckpt), "--results-dir", str(results), "serve", "--port", "8123"]) == 0
    assert started == [8123]
