from fastapi.testclient import TestClient

from dermamap_acnefusion.api import create_app
from dermamap_acnefusion.api.settings import Settings


def test_health_and_model_status_make_no_model_claim() -> None:
    client = TestClient(create_app(Settings(enable_analysis=True)))
    assert client.get("/health").json() == {
        "status": "ok",
        "model_status": "release_not_configured",
    }
    model = client.get("/v1/model").json()
    assert model["release_loaded"] is False
    assert model["analysis_enabled"] is False
    assert model["clinical_accuracy_established"] is False
    assert model["physical_depth_supported"] is False


def test_analyze_fails_closed_even_if_environment_flag_is_true() -> None:
    client = TestClient(create_app(Settings(enable_analysis=True)))
    response = client.post(
        "/v1/analyze",
        files={"image": ("fixture.png", b"not-opened-by-null-runtime", "image/png")},
    )
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "release_not_configured"
    assert detail["findings"] == []
    assert detail["physical_depth_mm"] is None
