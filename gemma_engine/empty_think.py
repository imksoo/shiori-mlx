"""Remove literal empty thought blocks from visible assistant text."""

import re


_OPEN = "<think>"
_CLOSE = "</think>"
_WHITESPACE = re.compile(r"\s*")


class EmptyThinkFilter:
    def __init__(self):
        self.removed = 0
        self._pending_marker = ""
        self._whitespace = None

    def feed(self, text: str) -> str:
        text = self._pending_marker + text
        self._pending_marker = ""
        chunks = []
        pos = 0
        while pos < len(text):
            if self._whitespace is not None:
                end = _WHITESPACE.match(text, pos).end()
                if end > pos:
                    self._whitespace.append(text[pos:end])
                    pos = end
                if text.startswith(_CLOSE, pos):
                    self.removed += 1
                    self._whitespace = None
                    pos += len(_CLOSE)
                    continue
                if len(text) - pos < len(_CLOSE) and _CLOSE.startswith(text[pos:]):
                    self._pending_marker = text[pos:]
                    break
                chunks.append(_OPEN)
                chunks.extend(self._whitespace)
                self._whitespace = None

            opening = text.find(_OPEN, pos)
            if opening != -1:
                chunks.append(text[pos:opening])
                pos = opening + len(_OPEN)
                self._whitespace = []
                continue

            for width in range(min(len(text) - pos, len(_OPEN) - 1), 0, -1):
                if text.endswith(_OPEN[:width]):
                    self._pending_marker = text[-width:]
                    break
            chunks.append(text[pos:len(text) - len(self._pending_marker)])
            break
        return "".join(chunks)

    def finish(self) -> str:
        text = self._pending_marker
        if self._whitespace is not None:
            text = _OPEN + "".join(self._whitespace) + text
        self._pending_marker = ""
        self._whitespace = None
        return text
