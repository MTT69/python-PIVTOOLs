"""A Flask test app that mounts blueprints as the GUI server does: under ``/backend``,
with the app's JSON error handlers (``pivtools_gui.errors``), which answer only there.

Its client sends each path under ``/backend``, so a test names a route as its blueprint
does (``client.post("/calibration/global/save", ...)``) and still gets the app's answer
to an error no route answers (a request field refusal as 400, a fault as 500).

Import as ``from fixtures.backend_app import backend_client``.
"""

from __future__ import annotations

from typing import Any

from flask import Blueprint, Flask
from flask.testing import FlaskClient

from pivtools_gui.errors import API_PREFIX, register_json_error_handlers

_MOUNT = API_PREFIX.rstrip("/")


class _BackendClient(FlaskClient):
    """A test client that sends each path under ``/backend``."""

    def open(self, *args: Any, **kwargs: Any):
        if args and isinstance(args[0], str):
            args = (_MOUNT + args[0], *args[1:])
        return super().open(*args, **kwargs)


def backend_client(*blueprints: Blueprint) -> FlaskClient:
    """A test client of an app serving ``blueprints`` under ``/backend`` with the app's
    JSON error handlers."""
    app = Flask(__name__)
    for blueprint in blueprints:
        app.register_blueprint(blueprint, url_prefix=_MOUNT)
    register_json_error_handlers(app)
    app.test_client_class = _BackendClient
    return app.test_client()
