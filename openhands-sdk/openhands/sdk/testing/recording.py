"""Record a multi-agent run once, then replay it with only some agents live::

    recording = LLMRecording.replay("recordings/review", live={"critic"})
    writer = Agent(llm=recording.wrap(writer_llm), tools=[...])
    critic = Agent(llm=recording.wrap(critic_llm), tools=[...])

An agent is named by its LLM's ``usage_id``; each reply is one JSON file,
``<folder>/<agent>/<turn>.json``, holding the assistant message; edit a file's
``message`` to try an edge case. Call ``recording.check()`` after the run: SDK
code that catches every exception (hooks, titles) can hide a replay error.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import threading
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Self

from pydantic import Field, PrivateAttr, SerializeAsAny

from openhands.sdk.llm.call_context import resolve_llm_call_context
from openhands.sdk.llm.llm import LLM
from openhands.sdk.llm.llm_response import LLMResponse
from openhands.sdk.llm.message import Message
from openhands.sdk.llm.router.base import RouterLLM
from openhands.sdk.testing.test_llm import TestLLM


if TYPE_CHECKING:
    from openhands.sdk.llm.llm import LLMCallContext


__all__ = [
    "LLMRecording",
    "LLMReplayError",
    "RecordReplayLLM",
]

_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]")


class LLMReplayError(Exception):
    """Raised when the recording or a replayed agent's turn is missing."""


class LLMRecording:
    """A folder of recorded model replies, shared by every LLM it wraps.

    Build one with :meth:`record` or :meth:`replay`, then pass each agent's LLM
    through :meth:`wrap`. In replay mode an agent named in ``live`` calls its
    real LLM; every other agent answers turn by turn from the recording,
    whatever it is asked. A router's agents are its routes' ``usage_id`` values.
    Every call on an agent's LLM takes its next turn, side calls such as
    ``generate_title`` and ``ask_agent`` included. Only model replies are
    replayed: tools run again, so start the workspace in its recorded state.

    Conversations whose LLMs share a ``usage_id`` (task-tool sub-agents inherit
    their parent's LLM) are named ``agent``, ``agent-2``, ... in the order they
    first call the model. That order is deterministic only when they run one at
    a time: parallel siblings need distinct ``usage_id`` values, or
    ``tool_concurrency_limit=1``, to replay their own replies.

    Local conversations only: turn counters live in memory, so neither an agent
    server nor a conversation resumed in another process is covered.
    """

    def __init__(
        self,
        path: str | Path,
        mode: Literal["record", "replay"],
        live: Collection[str] = (),
    ) -> None:
        self.path = Path(path)
        self.mode = mode
        self.live = frozenset(live)
        self._lock = threading.Lock()
        self._agents: dict[tuple[str, str | None], str] = {}
        self._turns: dict[str, int] = {}
        self._agent_locks: dict[str, threading.Lock] = {}
        self._error: LLMReplayError | None = None

    @classmethod
    def record(cls, path: str | Path) -> LLMRecording:
        """Call every wrapped LLM for real and save each reply under ``path``."""
        if any(Path(path).glob("*/*.json")):
            raise FileExistsError(
                f"{path} already holds a recording; delete it or record to a new folder"
            )
        return cls(path, "record")

    @classmethod
    def replay(cls, path: str | Path, *, live: Collection[str] = ()) -> LLMRecording:
        """Answer from the recording at ``path``, except the agents in ``live``."""
        recording = cls(path, "replay", live)
        if not recording.path.is_dir():
            raise LLMReplayError(f"No recording at {path}")
        return recording

    def check(self) -> None:
        """Raise the first replay error, in case the code it reached swallowed it,
        or name the ``live`` agents that never called the model."""
        if self._error is not None:
            raise self._error
        if unused := self.live - set(self._agents.values()):
            raise LLMReplayError(f"No agent named {sorted(unused)} called the model")

    def wrap(self, llm: LLM) -> LLM:
        """Return an LLM with ``llm``'s configuration that records or replays.

        A ``RouterLLM`` stays a router: each route is wrapped and records under
        its own ``usage_id``.
        """
        if isinstance(llm, RouterLLM):
            routes = {name: self.wrap(r) for name, r in llm.llms_for_routing.items()}
            return llm.model_copy(update={"llms_for_routing": routes})
        if isinstance(llm, RecordReplayLLM):
            raise ValueError(f"{llm.usage_id!r} is already wrapped")
        config = {
            name: value
            for name, value in llm
            if name in llm.model_fields_set and name in LLM.model_fields
        }
        config["model"] = llm.model
        config["usage_id"] = llm.usage_id
        wrapped = RecordReplayLLM(**config, wrapped=llm)
        wrapped._recording = self
        wrapped._session = llm.session
        return wrapped

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        # Deep copies share the recording; its lock cannot be deep-copied.
        return self

    def _start_turn(self, usage_id: str, call_context: LLMCallContext | None) -> _Turn:
        key = (usage_id, resolve_llm_call_context(call_context).session_id)
        with self._lock:
            agent = self._agents.get(key)
            if agent is None:
                agent = self._name(usage_id)
                self._agents[key] = agent
                self._agent_locks[agent] = threading.Lock()
        return _Turn(self, agent, self._agent_locks[agent])

    def _name(self, usage_id: str) -> str:
        base = _UNSAFE_NAME.sub("_", usage_id).lstrip(".") or "_"
        seen = sum(1 for used, _ in self._agents if used == usage_id)
        agent = base if seen == 0 else f"{base}-{seen + 1}"
        if agent.casefold() in {used.casefold() for used in self._agents.values()}:
            raise ValueError(
                f"usage_id {usage_id!r} would be recorded as {agent!r}, which "
                "another usage_id already uses; give the agents distinct "
                "usage_ids"
            )
        return agent


class _Turn:
    """One call of an agent; calls of one agent wait for each other in turn."""

    index: int
    live: bool

    def __init__(
        self, recording: LLMRecording, agent: str, lock: threading.Lock
    ) -> None:
        self.recording = recording
        self.agent = agent
        self.lock = lock

    def _begin(self) -> _Turn:
        recording = self.recording
        self.index = recording._turns.get(self.agent, 0) + 1
        self.live = recording.mode == "record" or self.agent in recording.live
        return self

    def __enter__(self) -> _Turn:
        self.lock.acquire()
        return self._begin()

    async def __aenter__(self) -> _Turn:
        # Polled, as sync threads share the lock: the event loop runs on and a
        # cancelled wait holds nothing.
        while not self.lock.acquire(blocking=False):  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        return self._begin()

    def __exit__(self, exc_type: object, *_: object) -> None:
        if exc_type is None:
            self.recording._turns[self.agent] = self.index
        self.lock.release()

    async def __aexit__(self, *exc: Any) -> None:
        self.__exit__(*exc)

    @property
    def file(self) -> Path:
        return self.recording.path / self.agent / f"{self.index:03d}.json"

    def _fail(self, problem: str) -> NoReturn:
        error = LLMReplayError(f"Agent {self.agent!r} {problem}")
        self.recording._error = self.recording._error or error
        raise error

    def replay(self, model: str) -> LLMResponse:
        if not self.file.is_file():
            self._fail(
                f"has no recorded reply at {self.file}; "
                "add it, make it live, or record again"
            )
        try:
            data = json.loads(self.file.read_text(encoding="utf-8"))
            message = Message.model_validate(data["message"])
        except (ValueError, KeyError, TypeError) as e:
            self._fail(f"has an unreadable reply at {self.file}: {e}")
        reply = TestLLM.from_messages([message], model=model).completion([])
        # A distinct ID per turn, so the stuck detector counts each attempt.
        update: dict[str, Any] = {"id": f"{self.agent}-{self.index:03d}"}
        if data.get("end_turn") is False:
            update["end_turn"] = False
        raw = reply.raw_response.model_copy(update=update)
        return reply.model_copy(update={"raw_response": raw})

    def finish(self, response: LLMResponse) -> LLMResponse:
        if self.recording.mode != "record":
            return response
        data: dict[str, Any] = {
            "message": response.message.model_dump(
                mode="json",
                exclude_none=True,
                exclude_defaults=True,
                exclude={"attempt_id"},
            ),
        }
        if response.continues_turn:
            data["end_turn"] = False
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return response


class RecordReplayLLM(LLM):
    """An LLM that records the replies of ``wrapped`` or replays them.

    Made by :meth:`LLMRecording.wrap`; not meant to be built directly. Copies
    made with ``model_copy`` (the task tool makes one per sub-agent) keep the
    recording and pass configuration changes on to ``wrapped``, which records its
    spend in the wrapper's ``metrics``. The recording is not serialized, so a
    forked conversation gets a plain LLM.
    """

    wrapped: SerializeAsAny[LLM] = Field(description="The LLM live calls go to.")
    _recording: LLMRecording = PrivateAttr()

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        update = dict(update or {})
        if "wrapped" not in update:
            config = {k: v for k, v in update.items() if k in LLM.model_fields}
            update["wrapped"] = self.wrapped.model_copy(update=config, deep=deep)
        return super().model_copy(update=update, deep=deep)

    def _turn(self, method: Callable[..., Any], args: Any, kwargs: Any) -> _Turn:
        # Bind, because call_context may be passed by position.
        call = inspect.signature(method).bind(self, *args, **kwargs).arguments
        return self._recording._start_turn(self.usage_id, call.get("call_context"))

    @property
    def _live(self) -> LLM:
        # Copies and reset_metrics give this wrapper a new session; follow it.
        self.wrapped._session = self.session
        return self.wrapped

    # The wrapped LLM's generate picks the API, as a subclass may override it.
    def generate(self, *args: Any, **kwargs: Any) -> LLMResponse:
        with self._turn(LLM.generate, args, kwargs) as turn:
            if turn.live:
                return turn.finish(self._live.generate(*args, **kwargs))
            return turn.replay(self.model)

    async def agenerate(self, *args: Any, **kwargs: Any) -> LLMResponse:
        async with self._turn(LLM.agenerate, args, kwargs) as turn:
            if turn.live:
                return turn.finish(await self._live.agenerate(*args, **kwargs))
            return turn.replay(self.model)

    def completion(self, *args: Any, **kwargs: Any) -> LLMResponse:
        with self._turn(LLM.completion, args, kwargs) as turn:
            if turn.live:
                return turn.finish(self._live.completion(*args, **kwargs))
            return turn.replay(self.model)

    async def acompletion(self, *args: Any, **kwargs: Any) -> LLMResponse:
        async with self._turn(LLM.acompletion, args, kwargs) as turn:
            if turn.live:
                return turn.finish(await self._live.acompletion(*args, **kwargs))
            return turn.replay(self.model)

    def responses(self, *args: Any, **kwargs: Any) -> LLMResponse:
        with self._turn(LLM.responses, args, kwargs) as turn:
            if turn.live:
                return turn.finish(self._live.responses(*args, **kwargs))
            return turn.replay(self.model)

    async def aresponses(self, *args: Any, **kwargs: Any) -> LLMResponse:
        async with self._turn(LLM.aresponses, args, kwargs) as turn:
            if turn.live:
                return turn.finish(await self._live.aresponses(*args, **kwargs))
            return turn.replay(self.model)
