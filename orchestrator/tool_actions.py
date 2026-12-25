"""The actions that Nadir runs for the apps: who, which tool, how long, and whether it worked (MLX-255).

Never what was sent or received.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from django.db import DatabaseError
from django.utils import timezone

from orchestrator.models import Person, ToolAction

if TYPE_CHECKING:
    from orchestrator.gateway.caller import Caller
    from orchestrator.playground_tools import Usable

logger = logging.getLogger(__name__)

MOST_KEPT = 1000


def note_action(caller: Caller, model: str, usable: Usable, seconds: float, *, has_failed: bool) -> None:
    """Keep an action, and forget the oldest ones. A problem here does not stop the answer."""
    try:
        action = ToolAction.objects.create(
            at=timezone.now(), person=caller.person_id, key=caller.key_id, model=model, server=usable.server.name,
            tool=usable.tool.name[:255], milliseconds=round(seconds * 1000), has_failed=has_failed,
        )
        ToolAction.objects.filter(pk__lte=action.pk - MOST_KEPT).delete()
    except DatabaseError as error:
        logger.error("An action of %s is not in Activity: %s", usable.server.name, type(error).__name__)


def last_actions(count: int = 25) -> list[tuple[ToolAction, str]]:
    """The actions, with who asked."""
    actions = list(ToolAction.objects.order_by("-pk")[:count])
    names = dict(Person.objects.filter(pk__in={action.person for action in actions}).values_list("pk", "name"))
    return [
        (action, "Administrator" if action.person is None else names.get(action.person, "Removed person"))
        for action in actions
    ]
