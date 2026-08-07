"""Runtime settings that cannot turn an unapproved model into a release."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dermamap_acnefusion.inference.intake import HARD_MAX_ENCODED_BYTES
from dermamap_acnefusion.releases import ReleaseRole


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DERMAMAP_", extra="ignore")

    env: str = "development"
    approved_model_package: str = ""
    enable_analysis: bool = False
    research_pilot_trust: bool = Field(
        default=False,
        description=(
            "RESEARCH PILOT ONLY. When true, the local package receipt digest is "
            "treated as an explicit trust root so analysis can run without an "
            "external approval verifier. Never enable for production claims."
        ),
    )
    runtime_role: ReleaseRole = ReleaseRole.RESEARCH_EVIDENCE
    log_level: str = "INFO"
    # Deterministic image-analysis detector. It is not a trained model and has
    # no validated accuracy, so it is opt-in and always labels its own output.
    enable_image_analysis: bool = False
    # Optional path to a clinic store directory. Setting it turns a stateless
    # analyser into a system holding patient identifiers, which brings
    # retention and erasure obligations. Left empty, nothing is persisted.
    clinic_store_path: str = ""
    # Optional path to the built frontend. When set, the API also serves the
    # single-page app, so one container answers both the UI and the API on one
    # origin — no CORS, and no second service to deploy.
    web_root: str = ""
    max_upload_bytes: int = Field(
        default=HARD_MAX_ENCODED_BYTES,
        # The runtime policy refuses anything below 1 KiB, so accepting a
        # smaller value here would only surface as a startup crash.
        ge=1_024,
        le=HARD_MAX_ENCODED_BYTES,
    )
