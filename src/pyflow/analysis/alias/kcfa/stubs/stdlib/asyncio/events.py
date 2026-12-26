"""Bundled stub for ``asyncio.events``."""

from asyncio.futures import Future, _noop_callback
from asyncio.tasks import Task


class Handle:
    def __init__(self, callback, args):
        self._callback = callback
        self._args = args

    def cancel(self):
        return None

    def cancelled(self):
        return False


class TimerHandle(Handle):
    pass


class AbstractEventLoop:
    def run_until_complete(self, future):
        return getattr(future, "_result", None)

    def run_forever(self):
        return None

    def stop(self):
        return None

    def close(self):
        return None

    def is_running(self):
        return False

    def is_closed(self):
        return False

    def create_future(self):
        # Bind classes locally so kcfa's object.__new__ subscription key stays context-sensitive.
        cls = Future
        fut = object.__new__(cls)
        fut._loop = self
        fut._result = None
        fut._exception = None
        fut._done = False
        fut._cancelled = False
        fut._callbacks = [_noop_callback]
        return fut

    def create_task(self, coro, *, name=None, context=None):
        cls = Task
        task = object.__new__(cls)
        task._loop = self
        task._result = None
        task._exception = None
        task._done = False
        task._cancelled = False
        task._callbacks = [_noop_callback]
        task._coro = coro
        task._name = name
        return task

    def call_soon(self, callback, *args, context=None):
        callback(*args)
        cls = Handle
        handle = object.__new__(cls)
        handle._callback = callback
        handle._args = args
        return handle

    def call_soon_threadsafe(self, callback, *args, context=None):
        callback(*args)
        cls = Handle
        handle = object.__new__(cls)
        handle._callback = callback
        handle._args = args
        return handle

    def call_later(self, delay, callback, *args, context=None):
        callback(*args)
        cls = TimerHandle
        handle = object.__new__(cls)
        handle._callback = callback
        handle._args = args
        return handle

    def call_at(self, when, callback, *args, context=None):
        callback(*args)
        cls = TimerHandle
        handle = object.__new__(cls)
        handle._callback = callback
        handle._args = args
        return handle

    async def run_in_executor(self, executor, func, *args):
        if executor is not None and hasattr(executor, "submit"):
            return executor.submit(func, *args).result()
        else:
            return func(*args)

    def time(self):
        return 0.0

    def set_exception_handler(self, handler):
        return None


class BaseEventLoop(AbstractEventLoop):
    pass


_DEFAULT_LOOP = BaseEventLoop()


def get_event_loop():
    return _DEFAULT_LOOP


def get_running_loop():
    return _DEFAULT_LOOP


def new_event_loop():
    return BaseEventLoop()


def set_event_loop(loop):
    return None
