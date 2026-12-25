"""Choose the best Mac for each request (MLX-227)."""

from __future__ import annotations

import asyncio
import json
from collections import Counter

import httpx
import pytest

from orchestrator.gateway import upstream_concurrency
from orchestrator.gateway.gpu_scheduler import PRIORITY_BATCH, PRIORITY_INTERACTIVE, GatewayUpstreamScheduler, Seat
from orchestrator.gateway.upstream_concurrency import engine_load, requests_in_progress
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.macs.choice import Asked, Choice, asked_by
from orchestrator.models import InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-227"), pytest.mark.django_db(transaction=True)]

STUDIO, LAPTOP = Seat(1, 4), Seat(2, 4, is_here=False)
LONG = [{"role": "system", "content": "Be kind. " * 600}, {"role": "user", "content": "Hello"}]


# --- The choice ---


def one_by_one(choice, times):
    """All at once: nobody finishes."""
    busy = Counter()
    for _ in range(times):
        busy[choice.best([STUDIO, LAPTOP], busy, Asked()).instance_id] += 1
    return dict(busy)


def measured(times):
    """``times``: for each Mac, the seconds of an answer by number of requests at once."""
    choice = Choice()
    for engine, loads in times.items():
        for at_once, seconds in loads.items():
            choice.measure(Asked(), engine, seconds, 1000, at_once)
    return choice


@pytest.mark.ac("AC2")
def test_ac2_a_slow_mac_receives_less():
    """The times of a Mac Studio and of a MacBook Pro."""
    choice = measured({1: {1: 1.1, 4: 1.4, 8: 2.2}, 2: {1: 2, 2: 2.1, 4: 5.4}})
    assert one_by_one(choice, 7) == {1: 7}
    assert one_by_one(choice, 10) == {1: 7, 2: 3}
    for _ in range(40):
        choice.measure(Asked(), 2, 0.5, 1000, 1)
    assert one_by_one(choice, 3) == {1: 2, 2: 1}  # The speed follows the Mac.


@pytest.mark.ac("AC2")
def test_ac2_two_equal_macs_share_the_requests():
    same = {1: 1, 2: 1.3, 4: 1.9}
    assert one_by_one(measured({1: same, 2: same}), 6) == {1: 3, 2: 3}


@pytest.mark.ac("AC2")
def test_ac2_a_mac_never_seen_busy_does_not_receive_everything():
    shared = one_by_one(measured({1: {1: 1, 2: 1.2, 4: 1.6}, 2: {1: 1}}), 8)
    assert min(shared.values()) >= 3


@pytest.mark.ac("AC2")
def test_ac2_a_new_mac_is_tried_soon_and_streams_are_measured_apart():
    assert one_by_one(Choice(), 6) == {1: 3, 2: 3}
    choice = measured({1: {1: 1}})
    assert choice.best([STUDIO, LAPTOP], {}, Asked()) == LAPTOP
    assert choice.best([STUDIO, LAPTOP], {2: 1}, Asked()) == STUDIO
    choice.measure(Asked(), 2, 9, 1000, 8)  # Only known when it is busy.
    assert choice.best([STUDIO, LAPTOP], {}, Asked()) == STUDIO
    choice.measure(Asked(is_streamed=True), 2, 1, 1000, 1)
    assert choice.best([STUDIO, LAPTOP], {}, Asked(is_streamed=True)) == STUDIO


@pytest.mark.ticket("MLX-241")
@pytest.mark.ac("MLX-241:AC4")
def test_a_mac_that_was_slow_is_tried_again_later(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("orchestrator.macs.choice.time.monotonic", lambda: now)
    choice = measured({1: {1: 1}, 2: {1: 5}})
    assert choice.best([STUDIO, LAPTOP], {}, Asked()) == STUDIO
    now += 300
    choice.measure(Asked(), 1, 1, 1000, 1)
    assert choice.best([STUDIO, LAPTOP], {}, Asked()) == LAPTOP
    choice.measure(Asked(), 2, 5, 1000, 1)  # Still slow.
    assert choice.best([STUDIO, LAPTOP], {}, Asked()) == STUDIO


@pytest.mark.ac("AC3")
def test_ac3_a_conversation_goes_back_to_its_mac_while_it_has_a_place():
    choice, talk = measured({1: {1: 1}, 2: {1: 2}}), Asked(b"talk")
    choice.remember(talk, 2)
    assert choice.best([STUDIO, LAPTOP], {2: 3}, talk) == LAPTOP
    assert choice.best([STUDIO, LAPTOP], {2: 3}, Asked()) == STUDIO
    assert choice.best([STUDIO], {}, talk) == STUDIO


def test_the_memory_of_the_conversations_has_an_end(monkeypatch):
    monkeypatch.setattr("orchestrator.macs.choice._MOST_TALKS", 2)
    choice = Choice()
    for talk in (b"a", b"b", b"a", b"c"):
        choice.remember(Asked(talk), 2)
    assert list(choice._talks) == [b"a", b"c"]


def asked(messages, person=None, **body):
    return asked_by(json.dumps({"model": "chat", "messages": messages, **body}).encode(), person)


@pytest.mark.ac("AC3")
def test_ac3_a_conversation_is_known_by_its_beginning():
    first = asked(LONG)
    assert first.talk
    assert asked([*LONG, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "More"}]).talk == first.talk
    others = [asked(LONG, 3), asked(LONG, model="other"), asked([LONG[0], {"role": "user", "content": "Bye"}])]
    assert len({first.talk, *(other.talk for other in others)}) == 4
    assert b"kind" not in first.talk


@pytest.mark.parametrize("content", [
    b"not json", json.dumps({"messages": "x" * 5000}).encode(), json.dumps({"messages": ["x" * 5000]}).encode(),
    json.dumps({"input": "x" * 5000}).encode(), json.dumps({"messages": [LONG[0]]}).encode(),
])
def test_what_is_not_a_conversation_moves_freely(content):
    assert asked_by(content, None) == Asked()


def test_a_short_conversation_moves_freely():
    assert asked([{"role": "user", "content": "Hello"}], stream=True) == Asked(is_streamed=True)


# --- One queue ---


@pytest.mark.anyio
@pytest.mark.ac("AC4")
async def test_ac4_all_the_requests_wait_in_one_queue():
    queue = GatewayUpstreamScheduler(1, batch_max_share=1.0)
    here, there = Seat(1, None), Seat(2, 1, is_here=False)
    order = []

    async def ask(name, seats, priority=PRIORITY_INTERACTIVE):
        seat = await queue.acquire(seats, priority=priority, timeout_seconds=5)
        order.append((name, seat.instance_id))
        return seat

    first, second = await ask("a", [here, there]), await ask("b", [here, there])
    waiting = [asyncio.create_task(ask(*given)) for given in (
        ("night", [here, there], PRIORITY_BATCH), ("c", [here, there]), ("local", [here]), ("d", [here, there]),
    )]
    await asyncio.sleep(0)
    assert order == [("a", 1), ("b", 2)]
    queue.release(second, priority=PRIORITY_INTERACTIVE)
    queue.release(first, priority=PRIORITY_INTERACTIVE)
    await asyncio.gather(*waiting[1:3])
    assert order[2:] == [("c", 2), ("local", 1)]
    for number, given in ((2, there), (1, here)):
        queue.release(given, priority=PRIORITY_INTERACTIVE)
        await asyncio.sleep(0)
        assert order[-1] == (("d", 2) if number == 2 else ("night", 1))
    await asyncio.gather(*waiting)


@pytest.mark.anyio
@pytest.mark.parametrize("has_its_place", [False, True])
async def test_a_request_that_leaves_gives_its_place_to_the_next(has_its_place):
    queue, seat = GatewayUpstreamScheduler(None), Seat(1, 1)
    given = {"priority": PRIORITY_INTERACTIVE, "timeout_seconds": 5}
    await queue.acquire([seat], **given)
    leaves, stays = (asyncio.create_task(queue.acquire([seat], **given)) for _ in range(2))
    await asyncio.sleep(0)
    steps = [leaves.cancel, lambda: queue.release(seat, priority=PRIORITY_INTERACTIVE)]
    for step in reversed(steps) if has_its_place else steps:
        step()
    assert await stays == seat
    assert leaves.cancelled()
    assert queue.instance_in_use == {1: 1}


# --- The road ---


def hosts(macs):
    return [request.url.host for request in macs.sent]


@pytest.mark.anyio
@pytest.mark.ac("AC4")
async def test_ac4_a_request_waits_when_all_the_macs_are_busy(two_macs):
    two_macs.hold = asyncio.Event()
    async with httpx.AsyncClient(transport=two_macs.fleet) as client:
        asks = [asyncio.create_task(client.post(f"{two_macs.address}/v1/chat/completions", json={})) for _ in range(4)]
        while len(two_macs.sent) < 2:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert sorted(hosts(two_macs)) == ["10.0.0.2", "127.0.0.1"]
        assert requests_in_progress(two_macs.here.pk)
        two_macs.hold.set()
        answers = await asyncio.gather(*asks)
    assert [answer.status_code for answer in answers] == [200] * 4
    assert len(two_macs.sent) == 4
    assert not requests_in_progress(two_macs.here.pk)
    assert (engine_load(two_macs.here.pk), engine_load(two_macs.there.pk)) == (0, 0)


@pytest.mark.anyio
@pytest.mark.ac("AC4")
async def test_ac4_the_wait_has_the_limit_of_today(two_macs, monkeypatch):
    monkeypatch.setattr(upstream_concurrency, "queue_timeout_seconds", lambda: 0.05)
    two_macs.hold = asyncio.Event()
    async with httpx.AsyncClient(transport=two_macs.fleet) as client:
        asks = [asyncio.create_task(client.post(f"{two_macs.address}/v1/chat/completions", json={})) for _ in range(3)]
        done, _ = await asyncio.wait(asks, return_when=asyncio.FIRST_COMPLETED)
        [late] = done
        assert (late.result().status_code, late.result().json()["error"]["code"]) == (503, "upstream_queue_timeout")
        two_macs.hold.set()
        await asyncio.gather(*asks)


@pytest.mark.anyio
@pytest.mark.ac("AC2")
async def test_ac2_only_good_answers_are_measured(two_macs):
    async with httpx.AsyncClient(transport=two_macs.fleet) as client:
        two_macs.status = 500
        await client.post(f"{two_macs.address}/v1/chat/completions", json={})
        assert not two_macs.fleet.choice._times
        two_macs.status = 200
        two_macs.fleet.choice.warm.update((two_macs.here.pk, two_macs.there.pk))
        for _ in range(2):
            await client.post(f"{two_macs.address}/v1/chat/completions", json={})
    assert set(two_macs.fleet.choice._times) == {(two_macs.here.pk, False), (two_macs.there.pk, False)}
    await asyncio.to_thread(two_macs.here.refresh_from_db)
    assert two_macs.here.last_used_at


@pytest.mark.anyio
@pytest.mark.ticket("MLX-241")
@pytest.mark.ac("MLX-241:AC3")
async def test_the_answers_that_began_before_the_first_end_are_not_measured(two_macs):
    choice, two_macs.hold = two_macs.fleet.choice, asyncio.Event()
    await asyncio.to_thread(two_macs.here.delete)
    async with httpx.AsyncClient(transport=two_macs.fleet) as client:

        async def ask():
            await client.post(f"https://macs/{two_macs.there.pk}/v1/chat/completions", json={})

        cold = asyncio.create_task(ask())
        await asyncio.sleep(0.05)
        two_macs.hold.set()
        await cold
        assert (choice.warm, choice._times) == ({two_macs.there.pk}, {})
        await ask()
        assert set(choice._times) == {(two_macs.there.pk, False)}


@pytest.mark.anyio
@pytest.mark.ac("AC3")
async def test_ac3_the_next_question_goes_to_the_same_mac(two_macs):
    async with httpx.AsyncClient(transport=two_macs.fleet) as client:
        for _ in range(4):
            await client.post(f"{two_macs.address}/v1/chat/completions", json={"model": "chat", "messages": LONG})
    assert len(set(hosts(two_macs))) == 1


@pytest.mark.ac("AC1")
def test_ac1_a_ready_mac_comes_before_one_that_sleeps(two_macs):
    from orchestrator.gateway.selectors import engines_of

    def macs():
        return [target.instance_id for target in engines_of(two_macs.here.pk)]

    here, there = two_macs.here.pk, two_macs.there.pk
    assert macs() == [here, there]
    InferenceInstance.anywhere.filter(pk=there).update(status="STOPPED")
    assert macs() == [here]
    assert ensure_instance_ready("chat").helper == ""
    InferenceInstance.anywhere.filter(pk=here).update(status="STOPPED")
    assert macs() == [there]
    InferenceInstance.anywhere.filter(pk=there).update(status="RUNNING")
    assert macs() == [there]


@pytest.mark.anyio
async def test_a_mac_that_left_is_an_error(two_macs):
    two_macs.fleet.helpers.clear()
    await asyncio.to_thread(InferenceInstance.objects.filter(pk=two_macs.here.pk).update, status="STOPPED")
    async with httpx.AsyncClient(transport=two_macs.fleet) as client:
        with pytest.raises(httpx.ConnectError):
            await client.post(f"{two_macs.address}/v1/chat/completions", json={})
    assert engine_load(two_macs.there.pk) == 0
