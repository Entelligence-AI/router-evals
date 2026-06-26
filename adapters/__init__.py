"""Provider translation adapters for the eval harnesses.

Only ``openai_translate`` lives here — the Anthropic↔OpenAI translation layer the OpenRouter
proxy uses (``from adapters import openai_translate``). It is pure stdlib and has no other
intra-package dependencies, so this package carries just that module plus its unit tests
(``test_openai_translate.py``).
"""
