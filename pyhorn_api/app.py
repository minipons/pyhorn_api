"""FastAPI application — imports all route modules and mounts the combined router."""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response, JSONResponse

from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse

from pyhorn_api.routes import api_router

app = FastAPI(
    title="pyhorn API",
    description="Headless acoustic horn loudspeaker simulator",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OptionsFallbackMiddleware(BaseHTTPMiddleware):
    """Catch-all middleware that intercepts OPTIONS requests before the router.

    Without this, OPTIONS requests to routes that only allow specific methods
    (POST/GET) get a 405 from the routing layer *before* CORSMiddleware can
    handle the preflight.  This middleware returns a 200 with appropriate CORS
    headers for any OPTIONS request, letting CORSMiddleware's response-middleware
    phase add the rest of the headers.
    """

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            # Return 200 with CORS headers; CORSMiddleware adds Vary and other headers
            # on the way back out.
            return Response(status_code=200, headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "*",
                "Access-Control-Allow-Headers": "*",
                "Access-Control-Allow-Credentials": "false",
            })
        return await call_next(request)


app.add_middleware(OptionsFallbackMiddleware)

# Global catch-all: ensure any unhandled exception returns JSON, never HTML.
@app.exception_handler(Exception)
async def _global_exception_handler(request: FastAPIRequest, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc) if str(exc) else "Internal server error"},
    )


app.include_router(api_router)
