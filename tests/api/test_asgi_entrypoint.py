from fastapi import FastAPI

from dermamap_acnefusion.api import app


def test_package_exports_fastapi_application_for_uvicorn() -> None:
    assert isinstance(app, FastAPI)
