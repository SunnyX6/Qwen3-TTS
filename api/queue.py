from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
from typing import Any, Callable

from api.exceptions import (
    ConflictException,
    NotFoundException,
    RequestCanceledException,
    ServiceUnavailableException,
)
from api.logging import emit_log


@dataclass(slots=True)
class QueuedRequest:
    request_id: str
    execute: Callable[[Callable[[], None]], Any]
    future: Future[Any] = field(default_factory=Future)
    canceled: Event = field(default_factory=Event)

    def ensure_active(self) -> None:
        if self.canceled.is_set():
            raise RequestCanceledException("Request canceled")


class RequestQueue:
    def __init__(self, max_size: int):
        self.max_size = int(max_size)
        if self.max_size <= 0:
            raise ValueError("Request queue capacity must be greater than zero")
        self._condition = Condition()
        self._pending: deque[QueuedRequest] = deque()
        self._requests: dict[str, QueuedRequest] = {}
        self._known_ids: set[str] = set()
        self._active: QueuedRequest | None = None
        self._closed = False
        self._worker = Thread(target=self._run, name="qwen3-tts-queue", daemon=True)
        self._worker.start()

    def submit(self, request_id: str, execute: Callable[[Callable[[], None]], Any]) -> Any:
        request = QueuedRequest(request_id=request_id, execute=execute)
        with self._condition:
            self._accept(request)
            self._pending.append(request)
            self._condition.notify()
        emit_log("queue", "Request queued", requestId=request_id)
        return request.future.result()

    def cancel(self, request_id: str) -> None:
        with self._condition:
            request = self._requests.get(request_id)
            if request is None:
                raise NotFoundException(f"Request not found: {request_id}")
            if not request.canceled.is_set():
                request.canceled.set()
                if request is not self._active:
                    self._pending.remove(request)
                    self._requests.pop(request_id, None)
                    request.future.set_exception(RequestCanceledException("请求已取消"))
        try:
            request.future.result()
        except RequestCanceledException:
            pass
        emit_log("queue", "Cancellation requested", requestId=request_id)

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending)
            self._pending.clear()
            for request in pending:
                self._requests.pop(request.request_id, None)
                request.future.set_exception(ServiceUnavailableException("Request queue closed"))
            if self._active is not None:
                self._active.canceled.set()
            self._condition.notify_all()
        self._worker.join()

    def _accept(self, request: QueuedRequest) -> None:
        if self._closed:
            raise ServiceUnavailableException("Request queue closed")
        if request.request_id in self._known_ids:
            raise ConflictException(f"requestId already exists: {request.request_id}")
        if len(self._pending) >= self.max_size:
            raise ServiceUnavailableException(
                f"Request queue is full; at most {self.max_size} requests may wait"
            )
        self._known_ids.add(request.request_id)
        self._requests[request.request_id] = request

    def _run(self) -> None:
        while True:
            request = self._next()
            if request is None:
                return
            self._execute(request)

    def _next(self) -> QueuedRequest | None:
        with self._condition:
            while not self._pending and not self._closed:
                self._condition.wait()
            if self._closed and not self._pending:
                return None
            request = self._pending.popleft()
            self._active = request
            return request

    def _execute(self, request: QueuedRequest) -> None:
        emit_log("queue", "Request started", requestId=request.request_id)
        try:
            request.ensure_active()
            result = request.execute(request.ensure_active)
        except Exception as exception:
            self._finish(request, exception=exception)
            return
        self._finish(request, result=result)

    def _finish(
        self,
        request: QueuedRequest,
        *,
        result: Any = None,
        exception: Exception | None = None,
    ) -> None:
        with self._condition:
            self._active = None
            self._requests.pop(request.request_id, None)
        # 执行函数负责检查取消；已经完成的结果不能在收尾时改成取消。
        if exception is not None:
            request.future.set_exception(exception)
            return
        request.future.set_result(result)
        emit_log("queue", "Request completed", requestId=request.request_id)
