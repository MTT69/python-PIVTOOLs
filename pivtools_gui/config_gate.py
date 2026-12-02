"""Read config.yaml before a blueprint's route runs, so a refused file is answered
once, by the app's refusal handler.

A config.yaml the schema refuses raises ``ConfigRefused`` (a ``ValueError``) at
read. Read inside a route, it is caught by whichever broad ``except`` the read
sits in and answered with that route's own envelope. Read here first, it raises
before any route body runs and reaches the app's JSON error handlers, which answer
the CONFIG_REFUSED body.

The guarantee is that a file refused when the request arrives is answered before
the route body runs. It does not cover the rest of the request: ``get_config``
reads config.yaml again whenever the file changed on disk, so a file edited into
a refused one while the route runs raises at the route's next read, inside
whatever ``except`` that read sits in. A route that re-reads on purpose
(``reload_config``, ``get_config(refresh=True)``) re-raises ``ConfigRefused``
itself.

Each gated blueprint calls :func:`gate_blueprint` once. A route that reads no
config and must answer while config.yaml is refused is marked with
:func:`answers_on_a_refused_config` and is not gated.
"""

from __future__ import annotations

from typing import Callable, TypeVar

from flask import Blueprint, current_app, request

# A CORS preflight. The browser sends it before a cross-origin JSON request and
# needs a 2xx answer to send the request itself; a refusal here would block the
# request whose answer carries the refusal, and the GUI would see no backend.
PREFLIGHT_METHOD = "OPTIONS"

ViewFunction = TypeVar("ViewFunction", bound=Callable[..., object])

# Set on a view function that is not gated.
_UNGATED_ATTRIBUTE = "answers_on_a_refused_config"


def answers_on_a_refused_config(view: ViewFunction) -> ViewFunction:
    """Mark ``view`` as answering without the config read before the route.

    Only for a route that reads no config and must work while config.yaml is
    refused: a job's poll and its cancel. A job started on a valid file keeps
    running when the file is refused later (a refused read clears the cached
    config, so every gated route answers 503 from then on); its poll is how the
    GUI learns how it ended, and its cancel must still stop it.
    """
    setattr(view, _UNGATED_ATTRIBUTE, True)
    return view


def answers_without_the_gate(view: Callable[..., object]) -> bool:
    """Whether ``view`` was marked with :func:`answers_on_a_refused_config`."""
    return getattr(view, _UNGATED_ATTRIBUTE, False) is True


def gate_blueprint(blueprint: Blueprint, read_config: Callable[[], object]) -> None:
    """Read the config before each route of ``blueprint``, unless the request is exempt.

    Exempt: a CORS preflight, and a route marked with
    :func:`answers_on_a_refused_config`. Called once per gated blueprint, where
    it is made.

    The hook raises, and the app's handlers answer, ``ConfigRefused`` when
    config.yaml fails the schema (``ConfigSyntaxError`` when it is not YAML) and
    ``FileNotFoundError`` when there is no config.yaml in the working directory.

    Parameters
    ----------
    blueprint : Blueprint
        The blueprint to gate, before the app registers it.
    read_config : callable
        Reads the config the blueprint's routes read. Called on every request, so
        pass ``lambda: get_config()``: the module's ``get_config`` is looked up when
        the request arrives, and the gate reads whatever the routes read even
        after the name is rebound (a test's stand-in config).
    """

    def read_config_before_the_route() -> None:
        if request.method == PREFLIGHT_METHOD:
            return
        if answers_without_the_gate(current_app.view_functions[request.endpoint]):
            return
        read_config()

    blueprint.before_request(read_config_before_the_route)
