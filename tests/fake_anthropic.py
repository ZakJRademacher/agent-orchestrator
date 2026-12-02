"""A stand-in for anthropic.Anthropic: tests never call a real model.

Queue replies with .reply_tools(...) or .reply_verdict(...); every request is
kept in .requests so tests can check what would have been sent.
"""

from types import SimpleNamespace as NS


def usage(input_tokens=1000, output_tokens=500):
    return NS(input_tokens=input_tokens, output_tokens=output_tokens)


class FakeMessages:
    def __init__(self):
        self.replies, self.requests = [], []

    def _next(self, kind, kwargs):
        self.requests.append((kind, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):  # a timeout, or a reply the SDK couldn't parse
            raise reply
        return reply

    def create(self, **kwargs):
        return self._next("create", kwargs)

    def parse(self, **kwargs):
        return self._next("parse", kwargs)


class FakeClient:
    def __init__(self):
        self.messages = FakeMessages()

    def reply_tools(self, *calls, text=None, stop_reason=None, tokens=(1000, 500)):
        content = [NS(type="text", text=text)] if text else []
        content += [NS(type="tool_use", id=f"t{i}", name=name, input=args)
                    for i, (name, args) in enumerate(calls)]
        self.messages.replies.append(NS(
            content=content, usage=usage(*tokens),
            stop_reason=stop_reason or ("tool_use" if calls else "end_turn")))
        return self

    def reply_verdict(self, verdict, stop_reason="end_turn", tokens=(1000, 500)):
        self.messages.replies.append(NS(
            content=[], parsed_output=NS(verdict=verdict, reason="because"),
            usage=usage(*tokens), stop_reason=stop_reason))
        return self
