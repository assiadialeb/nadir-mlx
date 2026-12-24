"""Serve locally stored generated images through the gateway."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import FileResponse

from orchestrator.fastapi_openapi import OPENAPI_NOT_FOUND
from orchestrator.gateway.auth import SentKeys, find_callers
from orchestrator.image_assets import image_owner, resolve_image_png_path

router = APIRouter()


def _person(authorization: str | None, x_api_key: str | None) -> str:
    """The number of the person of this key, as it is written beside the image."""
    [caller] = find_callers([SentKeys(authorization, x_api_key)])
    return str(caller.person_id) if caller and caller.person_id else ""


@router.get("/v1/images/files/{file_id}", responses=OPENAPI_NOT_FOUND)
def serve_generated_image(
    file_id: str,
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> FileResponse:
    """Serve a PNG generated with response_format=url (local-only, no CDN).

    The link is enough for an image of the administrator. An image of a person needs a key of this person.
    """
    path, owner = resolve_image_png_path(file_id), image_owner(file_id)
    if path is None or (owner and owner != _person(authorization, x_api_key)):
        raise HTTPException(status_code=404, detail="Image not found or expired.")
    return FileResponse(path, media_type="image/png", filename=f"{file_id}.png")
