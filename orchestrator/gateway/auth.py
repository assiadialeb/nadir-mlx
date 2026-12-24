"""Who can use the Nadir gateway: the administrator with the key of the gateway, and the people with theirs."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

from fastapi import Header, Query
from starlette.concurrency import run_in_threadpool

from orchestrator.budgets import read_accounts
from orchestrator.env_utils import env_str
from orchestrator.gateway.caller import ADMINISTRATOR, UNCOUNTED, Caller, caller_for_person, callers_with_keys, set_caller
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.gateway_client_auth import PERSON_HEADER
from orchestrator.gateway_client_auth import UNCOUNTED as UNCOUNTED_MARK
from orchestrator.people import people_exist
from orchestrator.secret_store import GATEWAY_KEY_NAME, expected_key
from orchestrator.security_utils import api_keys_match, extract_bearer_token, is_loopback_bind_host


def _sent_key(authorization: str | None, x_api_key: str | None) -> str:
    return extract_bearer_token(authorization) or (x_api_key or "").strip()


def _invalid_key() -> GatewayRouteError:
    return GatewayRouteError(status_code=401, code="invalid_api_key", message="Invalid API key.")


def verify_gateway_api_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Require the key of the administrator (NADIR_GATEWAY_API_KEY) when configured."""
    expected = expected_key(GATEWAY_KEY_NAME)
    # Without a key, only a gateway limited to this machine is open.
    if not expected and is_loopback_bind_host(env_str("NADIR_GATEWAY_HOST", "127.0.0.1")):
        return

    if not expected or not api_keys_match(_sent_key(authorization, x_api_key), expected):
        raise _invalid_key()


@dataclass(frozen=True)
class SentKeys:
    """What a request says of who sends it."""

    authorization: str | None = field(repr=False)
    x_api_key: str | None = field(repr=False)
    # Nadir runs the overnight job of somebody. Only the administrator can say it.
    person: str | None = None
    # Nadir measures a model. The same rule.
    is_counted: bool = True

    @property
    def key(self) -> str:
        return _sent_key(self.authorization, self.x_api_key)


def find_callers(requests: list[SentKeys]) -> list[Caller | None]:
    """For each request, the administrator or the person of the key. None: refused."""
    are_administrator = [_is_administrator(sent) for sent in requests]
    people = callers_with_keys(sent.key for sent, is_one in zip(requests, are_administrator, strict=True) if not is_one)
    return [
        _for_administrator(sent) if is_one else people.get(sent.key)
        for sent, is_one in zip(requests, are_administrator, strict=True)
    ]


def _for_administrator(sent: SentKeys) -> Caller | None:
    if sent.person:
        return caller_for_person(sent.person)
    read_accounts()  # What the administrator uses has a price too.
    return ADMINISTRATOR if sent.is_counted else UNCOUNTED


def _is_administrator(sent: SentKeys) -> bool:
    try:
        verify_gateway_api_key(sent.authorization, sent.x_api_key)
    except GatewayRouteError:
        return False
    # Without a key, everybody would be the administrator: closed when there are people to tell apart.
    return bool(expected_key(GATEWAY_KEY_NAME)) or not people_exist()


class _Desk:
    """Reads the keys that arrive during a reading together, in the next one. Nothing is remembered."""

    def __init__(self) -> None:
        self._waiting: list[tuple[SentKeys, asyncio.Future[Caller | None]]] = []
        self._reading: asyncio.Task[None] | None = None

    async def ask(self, sent: SentKeys) -> Caller | None:
        answer = asyncio.get_running_loop().create_future()
        self._waiting.append((sent, answer))
        if self._reading is None:
            self._reading = asyncio.create_task(self._read())
        return await answer

    async def _read(self) -> None:
        try:
            while self._waiting:
                asked, self._waiting = self._waiting, []
                await self._answer(asked)
        finally:
            self._reading = None

    @staticmethod
    async def _answer(asked: list[tuple[SentKeys, asyncio.Future[Caller | None]]]) -> None:
        try:
            callers = await run_in_threadpool(find_callers, [sent for sent, _answer in asked])
        except Exception as error:
            # Each request fails: nobody comes in without an answer.
            for _sent, answer in asked:
                if not answer.done():
                    answer.set_exception(error)
            return
        for (_sent, answer), caller in zip(asked, callers, strict=True):
            if not answer.done():  # An app can leave before the answer.
                answer.set_result(caller)


_desks: WeakKeyDictionary[asyncio.AbstractEventLoop, _Desk] = WeakKeyDictionary()


async def identify_caller(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    person: str | None = Header(default=None, alias=PERSON_HEADER, include_in_schema=False),
    uncounted: str | None = Query(default=None, alias=UNCOUNTED_MARK, include_in_schema=False),
) -> None:
    """For every route: refuse an unknown key, and remember who calls."""
    desk = _desks.setdefault(asyncio.get_running_loop(), _Desk())
    caller = await desk.ask(SentKeys(authorization, x_api_key, person, is_counted=uncounted is None))
    if caller is None:
        raise _invalid_key()
    set_caller(caller)
