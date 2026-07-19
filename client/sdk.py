"""Python client SDK for the deployed Document Analyst (Task 3.1).

A small, dependency-light client that any downstream app can use to call the
Model Serving endpoint: authenticates, retries transient failures, handles
timeouts, and wraps HTTP errors in a clear exception type.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator

import httpx


class AnalystClientError(Exception):
    """Raised when the endpoint returns an HTTP error.

    Carries the status code, the server message, and the Databricks request id
    (from the `x-request-id` response header) so failures are debuggable.
    """

    def __init__(self, message: str, status_code=None, request_id=None):
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


class DocumentAnalystClient:
    def __init__(
        self,
        endpoint_name: str,
        host: str | None = None,
        token: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        # Fall back to environment variables when host/token aren't passed in.
        self.endpoint_name = endpoint_name
        self.host = (host or os.environ.get("DATABRICKS_HOST", "")).rstrip("/")
        self.token = token or os.environ.get("DATABRICKS_TOKEN", "")
        self.timeout = timeout
        self.max_retries = max_retries

        if not self.host:
            raise ValueError("No host provided and DATABRICKS_HOST is not set.")
        if not self.token:
            raise ValueError("No token provided and DATABRICKS_TOKEN is not set.")

        # The invocations endpoint for chat-style serving.
        self.invocations_url = (
            f"{self.host}/serving-endpoints/{self.endpoint_name}/invocations"
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

    def ask(self, question: str) -> str:
        """Send a question to the endpoint and return the synthesized answer.

        Retries 429 (rate limit) and 503 (endpoint scaling) with exponential
        backoff. Raises TimeoutError (with elapsed time) if the request exceeds
        the timeout, and AnalystClientError for other HTTP errors.
        """
        payload = {"messages": [{"role": "user", "content": question}]}

        start = time.time()
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = httpx.post(
                    self.invocations_url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout,
                )
            except httpx.ConnectTimeout as exc:
                # Couldn't even reach the server — retryable network condition.
                last_error = exc
                self._sleep_backoff(attempt)
                continue
            except httpx.TimeoutException as exc:
                # Read/write timeout — the server was reached but was too slow.
                elapsed = time.time() - start
                raise TimeoutError(
                    f"Request to '{self.endpoint_name}' timed out after {elapsed:.2f}s"
                ) from exc
            except httpx.RequestError as exc:
                # Other network-level error (DNS, connection reset, etc.) — retryable.
                last_error = exc
                self._sleep_backoff(attempt)
                continue

            # Transient server states: back off and retry.
            if resp.status_code in (429, 503):
                last_error = AnalystClientError(
                    f"Transient {resp.status_code} from endpoint",
                    status_code=resp.status_code,
                    request_id=resp.headers.get("x-request-id"),
                )
                self._sleep_backoff(attempt)
                continue

            # Any other non-2xx is a hard error — wrap and raise immediately.
            if resp.status_code >= 400:
                raise AnalystClientError(
                    f"Endpoint returned {resp.status_code}: {resp.text[:500]}",
                    status_code=resp.status_code,
                    request_id=resp.headers.get("x-request-id"),
                )

            # Success — parse the answer out of the graph state.
            try:
                data = resp.json()
            except ValueError as exc:
                raise AnalystClientError(
                    f"Endpoint returned non-JSON response: {resp.text[:300]}",
                    status_code=resp.status_code,
                    request_id=resp.headers.get("x-request-id"),
                ) from exc
            return self._extract_answer(data)

        # Exhausted all retries.
        raise AnalystClientError(
            f"Failed after {self.max_retries} retries: {last_error}",
            status_code=getattr(last_error, "status_code", None),
            request_id=getattr(last_error, "request_id", None),
        )

    def _sleep_backoff(self, attempt: int) -> None:
        """Exponential backoff: 1s, 2s, 4s, ... between retries."""
        wait = 2 ** attempt
        time.sleep(wait)

    def _extract_answer(self, data) -> str:
        """Pull the final answer out of the endpoint's returned graph state.

        The deployed LangChain graph returns its full state (as a single-element
        list). We read the last message's content (the messages-in/messages-out
        contract), falling back to final_answer.
        """
        # The endpoint returns a list-wrapped state: [ { ... } ].
        if isinstance(data, list):
            data = data[0] if data else {}

        messages = data.get("messages")
        if messages:
            last = messages[-1]
            content = last.get("content") if isinstance(last, dict) else None
            if content:
                return content

        final = data.get("final_answer")
        if final:
            return final

        raise AnalystClientError("Endpoint response contained no answer.")

    def ask_streaming(self, question: str) -> Iterator[str]:
        """Yield answer text as it arrives from the endpoint.

        Attempts a real SSE stream. Many models-from-code LangChain endpoints do
        not support streaming at all — they either return a single completion or
        reject the `stream` flag outright. In both cases we fall back to yielding
        the full answer once, which the spec treats as a valid outcome. Retries
        429/503 with backoff.
        """
        payload = {
            "messages": [{"role": "user", "content": question}],
            "stream": True,
        }

        start = time.time()

        for attempt in range(self.max_retries + 1):
            try:
                with httpx.stream(
                    "POST",
                    self.invocations_url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout,
                ) as resp:
                    if resp.status_code in (429, 503):
                        resp.close()
                        self._sleep_backoff(attempt)
                        continue

                    # Endpoint doesn't support streaming — fall back to a normal
                    # request and yield the whole answer as one chunk.
                    if resp.status_code == 400:
                        body = resp.read().decode("utf-8", errors="replace")
                        if "does not support streaming" in body:
                            yield self.ask(question)
                            return
                        raise AnalystClientError(
                            f"Endpoint returned 400: {body[:500]}",
                            status_code=400,
                            request_id=resp.headers.get("x-request-id"),
                        )

                    if resp.status_code >= 400:
                        body = resp.read().decode("utf-8", errors="replace")
                        raise AnalystClientError(
                            f"Endpoint returned {resp.status_code}: {body[:500]}",
                            status_code=resp.status_code,
                            request_id=resp.headers.get("x-request-id"),
                        )

                    content_type = resp.headers.get("content-type", "")

                    # Case 1: real SSE stream — parse `data:` lines as they arrive.
                    if "text/event-stream" in content_type:
                        yielded_any = False
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[len("data:"):].strip()
                            if data_str == "[DONE]":
                                break
                            chunk = self._parse_sse_chunk(data_str)
                            if chunk:
                                yielded_any = True
                                yield chunk
                        if yielded_any:
                            return

                    # Case 2: non-streaming JSON response — yield full answer once.
                    import json as _json
                    body = resp.read()
                    yield self._extract_answer(_json.loads(body))
                    return

            except httpx.ConnectTimeout:
                # Couldn't even reach the server — retryable network condition.
                self._sleep_backoff(attempt)
                continue
            except httpx.TimeoutException as exc:
                # Read/write timeout — the server was reached but was too slow.
                elapsed = time.time() - start
                raise TimeoutError(
                    f"Streaming request to '{self.endpoint_name}' timed out "
                    f"after {elapsed:.2f}s"
                ) from exc
            except httpx.RequestError:
                # Other network-level error (DNS, connection reset, etc.) — retryable.
                self._sleep_backoff(attempt)
                continue

        raise AnalystClientError(
            f"Streaming failed after {self.max_retries} retries.",
        )

    def health_check(self) -> bool:
        """Return True only if the serving endpoint is in READY state.

        Queries the serving-endpoints management API (not the invocations URL)
        and checks state.ready. Any error or non-READY state returns False so
        callers can decide whether to proceed.
        """
        status_url = f"{self.host}/api/2.0/serving-endpoints/{self.endpoint_name}"
        try:
            resp = httpx.get(status_url, headers=self._headers(), timeout=self.timeout)
        except httpx.RequestError:
            return False

        if resp.status_code != 200:
            return False

        state = resp.json().get("state", {})
        return state.get("ready") == "READY"

    def _parse_sse_chunk(self, data_str: str) -> str | None:
        """Extract text from one SSE `data:` payload.

        Handles both OpenAI-style delta chunks (choices[].delta.content) and a
        raw graph-state payload, returning None when there's nothing to yield.
        """
        import json as _json

        try:
            obj = _json.loads(data_str)
        except _json.JSONDecodeError:
            # Not JSON — treat the raw string as a text chunk.
            return data_str or None

        # OpenAI-style streaming delta.
        choices = obj.get("choices")
        if choices:
            delta = choices[0].get("delta", {})
            return delta.get("content")

        # Otherwise it may be a full state payload.
        try:
            return self._extract_answer(obj)
        except AnalystClientError:
            return None