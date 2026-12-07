"""extract(): schema-constrained output, validation and repair. (Phase 3)

Turns a piece of unstructured text (e.g. one WhatsApp message body) into a
validated Pydantic object, using the model only for the understanding step:

    1. Prompt = instructions (incl. 2-3 examples) + text
    2. Call the model with the JSON schema (Ollama constrains the output)
    3. Validate with Pydantic
    4. On failure, send the error back and ask for a fix
    5. Return value, attempts, and whether it needed repair
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from sitediary.core.llm import LLMClient, Message, Response

REPAIR_PROMPT = (
    "Your previous answer did not match the required schema.\n"
    "Validation errors:\n{errors}\n\n"
    "Reply again with corrected JSON only."
)


@dataclass
class ExtractResult[T: BaseModel]:
    value: T | None  # None if every attempt failed validation
    attempts: int  # number of model calls made
    errors: list[str] = field(default_factory=list)  # one per failed attempt
    responses: list[Response] = field(default_factory=list, repr=False)  # for tracing

    @property
    def ok(self) -> bool:
        return self.value is not None

    @property
    def needed_repair(self) -> bool:
        """True if the first answer was invalid. Feeds the `extraction_needed_repair` flag."""
        return self.attempts > 1


def extract[T: BaseModel](
    llm: LLMClient,
    schema: type[T],
    instructions: str,
    text: str,
    max_retries: int = 2,
) -> ExtractResult[T]:
    """Extract `schema` from `text`. Never raises on bad model output: check `.ok`.

    Total model calls are at most `1 + max_retries`. A failed extraction is returned
    (not raised) so the caller can send it to the review queue.
    """
    json_schema = schema.model_json_schema()
    messages = [
        Message(role="system", content=instructions),
        Message(role="user", content=text),
    ]
    result: ExtractResult[T] = ExtractResult(value=None, attempts=0)

    for _ in range(1 + max_retries):
        resp = llm.chat(messages, schema=json_schema, temperature=0.0)
        result.attempts += 1
        result.responses.append(resp)
        try:
            result.value = schema.model_validate_json(resp.text)
            return result
        except ValidationError as e:
            err = _format_errors(e)
            result.errors.append(err)
            messages += [
                Message(role="assistant", content=resp.text),
                Message(role="user", content=REPAIR_PROMPT.format(errors=err)),
            ]

    return result


def _format_errors(e: ValidationError) -> str:
    """Short, model-readable errors (Pydantic's default str includes URLs and noise)."""
    lines = []
    for err in e.errors(include_url=False):
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        lines.append(f"- {loc}: {err['msg']}")
    return "\n".join(lines)
