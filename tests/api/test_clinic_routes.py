from __future__ import annotations

import tempfile
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from dermamap_acnefusion.api.app import create_app
from dermamap_acnefusion.api.settings import Settings

CAPTURE = {
    "mean_luma": 130.0,
    "estimated_ita_degrees": 35.0,
    "face_width_px": 900.0,
    "focus_laplacian_variance": 90.0,
}
CADI = {
    "aggression_or_embarrassment": 3,
    "social_interference": 2,
    "public_avoidance": 2,
    "mood_about_skin": 3,
    "self_rated_severity": 2,
}


@pytest.fixture
def client() -> Iterator[TestClient]:
    with tempfile.TemporaryDirectory() as directory:
        yield TestClient(create_app(Settings(clinic_store_path=directory)))


@pytest.fixture
def patient_id(client: TestClient) -> str:
    response = client.post(
        "/v1/clinic/patients",
        json={
            "display_name": "Test Patient",
            "age_years": 24,
            "sex": "female",
            "fitzpatrick_type": "iv",
            "consent_given": True,
        },
    )
    assert response.status_code == 201
    return response.json()["patient"]["patient_id"]


def _add_visit(client: TestClient, patient_id: str, **overrides) -> dict:
    payload = {"patient_id": patient_id, "lesion_counts": {"papule": 10}, "capture": CAPTURE}
    payload.update(overrides)
    response = client.post("/v1/clinic/visits", json=payload)
    assert response.status_code == 201
    return response.json()


class TestClinicRoutesAreOptional:
    def test_absent_store_leaves_the_api_stateless(self) -> None:
        stateless = TestClient(create_app(Settings()))
        assert stateless.get("/v1/clinic/patients").status_code == 404
        # The analyser itself must still be reachable.
        assert stateless.get("/health").status_code == 200


class TestPatientIntake:
    def test_consent_is_required_to_create_a_record(self, client: TestClient) -> None:
        response = client.post(
            "/v1/clinic/patients",
            json={"display_name": "No Consent", "consent_given": False},
        )
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "consent_required"

    def test_teratogen_precaution_is_surfaced_at_intake(self, client: TestClient) -> None:
        # Unknown childbearing potential must return True, not be inferred away.
        response = client.post(
            "/v1/clinic/patients",
            json={"age_years": 24, "sex": "female", "consent_given": True},
        )
        assert response.json()["teratogen_precaution_required"] is True

    def test_male_patients_do_not_raise_the_precaution(self, client: TestClient) -> None:
        response = client.post(
            "/v1/clinic/patients",
            json={"age_years": 24, "sex": "male", "consent_given": True},
        )
        assert response.json()["teratogen_precaution_required"] is False


class TestVisitsAndProgress:
    def test_a_visit_requires_a_known_patient(self, client: TestClient) -> None:
        response = client.post(
            "/v1/clinic/visits",
            json={"patient_id": "p-missing", "lesion_counts": {"papule": 1}},
        )
        assert response.status_code == 404

    def test_progress_needs_two_visits(self, client: TestClient, patient_id: str) -> None:
        _add_visit(client, patient_id)
        body = client.get(f"/v1/clinic/patients/{patient_id}/progress").json()
        assert body["comparable"] is False
        assert body["visit_count"] == 1

    def test_matched_captures_yield_a_quantified_change(
        self, client: TestClient, patient_id: str
    ) -> None:
        _add_visit(client, patient_id, lesion_counts={"papule": 22}, iga_grade=3, cadi=CADI)
        _add_visit(client, patient_id, lesion_counts={"papule": 9}, iga_grade=2, cadi=CADI)
        body = client.get(f"/v1/clinic/patients/{patient_id}/progress").json()
        assert body["comparable"] is True
        assert body["inflammatory_change"] == -13
        assert body["iga_change"] == -1

    def test_a_lighting_change_suppresses_the_change_figure(
        self, client: TestClient, patient_id: str
    ) -> None:
        _add_visit(client, patient_id, lesion_counts={"papule": 22})
        _add_visit(
            client,
            patient_id,
            lesion_counts={"papule": 3},
            capture={**CAPTURE, "estimated_ita_degrees": 62.0},
        )
        body = client.get(f"/v1/clinic/patients/{patient_id}/progress").json()
        assert body["comparable"] is False
        assert body["verdict"] == "not_comparable"
        assert "cannot be quantified" in body["summary"]
        # Both counts remain visible so the clinician can still judge.
        papule = next(c for c in body["class_changes"] if c["lesion_class"] == "papule")
        assert (papule["baseline_count"], papule["current_count"]) == (22, 3)


class TestErasure:
    def test_deleting_a_patient_removes_their_visits(
        self, client: TestClient, patient_id: str
    ) -> None:
        _add_visit(client, patient_id)
        _add_visit(client, patient_id)
        deleted = client.delete(f"/v1/clinic/patients/{patient_id}").json()["deleted_records"]
        assert deleted == 3
        assert client.get(f"/v1/clinic/patients/{patient_id}").status_code == 404

    def test_deleting_an_unknown_patient_is_a_404(self, client: TestClient) -> None:
        assert client.delete("/v1/clinic/patients/p-missing").status_code == 404


class TestLearningStatus:
    def test_empty_pool_reports_its_blocker(self, client: TestClient) -> None:
        body = client.get("/v1/clinic/learning").json()
        assert body["ready_for_training"] is False
        assert body["review_count"] == 0

    def test_a_review_updates_the_pool_and_keeps_training_gated(self, client: TestClient) -> None:
        response = client.post(
            "/v1/clinic/reviews",
            json={
                "review_id": "rev-1",
                "analysis_id": "analysis-1",
                "reviewer_id": "derm_a",
                "reviewed_at": "2026-07-28T10:00:00Z",
                "image_sha256": "a" * 64,
                "model_release_id": "deterministic-image-analysis-v1",
                "finding_reviews": [{"finding_id": "ia-0001", "verdict": "confirmed"}],
                "missed_lesions": [
                    {"x_normalised": 0.4, "y_normalised": 0.5, "lesion_class": "papule"}
                ],
                "review_complete": True,
            },
        )
        assert response.status_code == 201
        pool = response.json()["pool"]
        assert pool["review_count"] == 1
        # One reviewer and one review is nowhere near enough to retrain.
        assert pool["ready_for_training"] is False


class TestApiPrefixNormalisation:
    """The frontend targets /api; the API must answer there too.

    Vite proxies /api to the backend and strips the prefix, but when the API
    serves the built SPA itself there is no proxy. Without normalisation every
    call from the browser 404s in exactly the deployment we ship.
    """

    def test_routes_answer_under_both_prefixes(self, client: TestClient) -> None:
        assert client.get("/v1/model").status_code == 200
        assert client.get("/api/v1/model").status_code == 200

    def test_clinic_routes_answer_under_the_api_prefix(self, client: TestClient) -> None:
        assert client.get("/api/v1/clinic/patients").status_code == 200

    def test_a_genuinely_unknown_path_still_404s(self, client: TestClient) -> None:
        assert client.get("/api/v1/nonexistent").status_code == 404
