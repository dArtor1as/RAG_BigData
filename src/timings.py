"""Заміри часу етапів запиту: answer() повертає їх у result["timings"]."""
from contextlib import contextmanager
from time import perf_counter


class Timings(dict):
    """Словник «етап → секунди», який заповнює контекстний менеджер stage()."""

    @contextmanager
    def stage(self, name: str):
        start = perf_counter()
        try:
            yield
        finally:
            self[name] = self.get(name, 0.0) + perf_counter() - start

    def total(self) -> float:
        return sum(self.values())
