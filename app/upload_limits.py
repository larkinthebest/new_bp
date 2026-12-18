"""Bound incoming upload bytes before Starlette's multipart parser sees them."""

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

MULTIPART_OVERHEAD_BYTES = 64 * 1024


class UploadBodyLimitMiddleware:
    def __init__(self, app, settings):
        self.app, self.settings = app, settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/contents":
            return await self.app(scope, receive, send)
        limit = self.settings.max_upload_mb * 1024 * 1024 + MULTIPART_OVERHEAD_BYTES
        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    oversized = int(value) > limit
                except ValueError:
                    oversized = False
                if oversized:
                    response = JSONResponse(
                        {"detail": "The upload body exceeds the upload limit"}, status_code=413
                    )
                    return await response(scope, receive, send)
        total = 0

        async def bounded_receive():
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    # The installed multipart parser closes spooled files on stream failure.
                    # HTTPException passes through Request.form and retains the 413 status.
                    raise HTTPException(413, "The upload body exceeds the upload limit")
            return message

        await self.app(scope, bounded_receive, send)
