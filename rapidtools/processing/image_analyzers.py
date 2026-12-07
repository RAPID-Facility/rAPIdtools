# Copyright (c) 2025 The University of Washington
#
# This file is part of rapidtools.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors
# may be used to endorse or promote products derived from this software without
# specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
# You should have received a copy of the BSD 3-Clause License along with
# rapidtools. If not, see <http://www.opensource.org/licenses/>.
#
# Contributors:
# Barbaros Cetiner
#
# Last updated:
# 09-22-2026

"""
Pipeline components that describe assets with vision-language models.

:class:`AssetAnalyzer` is the single analysis step: give it any model from
:mod:`rapidtools.models` (hosted API or local checkpoint) and a prompt, and it
sends each asset's images to the model, parses the reply into key/value
attributes (``<prefix>_<key>``) and returns the mutated collection. Hosted
models run in a thread pool with a shared rate-limit cooldown; local models
run sequentially or in batches to protect GPU memory.

An analyzer can hold a second, stronger model for the answers the first one
is not sure of (``fallback_model``). :class:`FallbackRule` says what makes an
answer unsure.

The provider-specific classes (``GeminiAssetAnalyzer``, ``Gemma4AssetAnalyzer``,
...) remain as thin, deprecated wrappers that build the model for you.

Example:
    >>> from rapidtools import Pipeline
    >>> from rapidtools.models import load
    >>> from rapidtools.processing import AssetAnalyzer
    >>> analyzer = AssetAnalyzer(
    ...     load('gemini', api_key='AIza...'), prompt='Rate the damage 0-5 as JSON.'
    ... )
    >>> collection = Pipeline([analyzer]).run(collection)
    >>> collection.get('bldg_01').attributes['gemini_damage']
    '3'
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from rapidtools.core import (
    ImageAsset,
    PhysicalAsset,
    PhysicalAssetCollection,
    is_canceled,
    raise_if_canceled,
)
from rapidtools.models import GenerationConfig
from rapidtools.models.base import BaseInferenceModel, resolve_prompt_text
from rapidtools.models.catalogs import (
    ANTHROPIC_DEFAULT_MODEL,
    DEFAULT_OPEN_VLM,
    GEMINI_DEFAULT_LITE_MODEL,
    GEMMA4_DEFAULT_MODEL,
    LLAMA_DEFAULT_MODEL,
    MUSE_GLIMMER_DEFAULT_MODEL,
    MUSE_SPARK_DEFAULT_MODEL,
    OPENAI_DEFAULT_MODEL,
    QWEN_DEFAULT_MODEL,
    QWEN_VL_DEFAULT_MODEL,
)
from rapidtools.models.local_base import BaseLocalInferenceModel

from .step import Stage

logger = logging.getLogger(__name__)

# The model wrappers behind the deprecated provider-specific analyzers. They
# are looked up on first use, so importing this module (and with it
# ``Pipeline`` and every extractor) does not load PyTorch and Transformers.
_MODEL_WRAPPERS = frozenset(
    {
        'ClaudeInference',
        'GeminiInference',
        'Gemma4Inference',
        'HFVisionInference',
        'LlamaVisionInference',
        'MuseGlimmerInference',
        'MuseSparkInference',
        'OpenAIInference',
        'QwenInference',
        'QwenVisionInference',
    }
)


def __getattr__(name: str) -> Any:
    """Resolve a model wrapper class from :mod:`rapidtools.models` on first use."""
    if name in _MODEL_WRAPPERS:
        import rapidtools.models as models

        value = getattr(models, name)
        globals()[name] = value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def _model_class(spec: Any) -> Any:
    """A wrapper class given the class itself or its name in this module."""
    if isinstance(spec, str):
        return globals().get(spec) or __getattr__(spec)
    return spec


# Analyzers default to the cheapest current Gemini tier because they may run
# over thousands of assets; pass ``model_id`` for a stronger model.
GEMINI_ANALYZER_DEFAULT_MODEL = GEMINI_DEFAULT_LITE_MODEL


def parse_structured_results(text: str) -> dict[str, Any]:
    """
    Extract key-value pairs from a vision-language model response.

    Attempts to parse a JSON block (wrapped in ```json ... ``` or bare). If no
    JSON object is found, falls back to line-by-line ``Key: Value`` parsing,
    normalizing keys to ``snake_case``.

    Args:
        text: The raw text generated by the model.

    Returns:
        dict[str, Any]: The parsed attributes (empty if nothing matched).

    Example:
        >>> parse_structured_results('```json\\n{"level": 3}\\n```')
        {'level': 3}
        >>> parse_structured_results('CHS Level: 3\\nNote - fine')
        {'chs_level': '3', 'note': 'fine'}
    """
    results: dict[str, Any] = {}

    json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
    json_text = json_match.group(1) if json_match else text
    try:
        parsed = json.loads(json_text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    for line in text.split('\n'):
        match = re.match(r'^([\w\s]+)[:\-]\s*(.*)$', line.strip())
        if match:
            key = match.group(1).strip().lower().replace(' ', '_')
            results[key] = match.group(2).strip()
    return results


@dataclass
class RateLimitPolicy:
    """
    Shared back-off applied by :class:`AssetAnalyzer` to hosted APIs.

    When a request fails (rate limit, transient error, safety block), every
    worker pauses for ``cooldown_seconds`` multiplied by the number of
    consecutive failures; the first success resets the multiplier.

    Assets whose request failed are retried in additional passes once the
    first pass is complete (``max_asset_retries``), so a burst of 429s or
    timeouts does not leave holes in the results.

    Attributes:
        cooldown_seconds: Base pause after a failure. ``0`` disables pausing.
        max_asset_retries: Extra passes over the assets that failed.
            ``0`` disables retries.

    Example:
        >>> RateLimitPolicy(cooldown_seconds=10).wait_for(3)
        30
        >>> RateLimitPolicy(max_asset_retries=1).max_asset_retries
        1
    """

    cooldown_seconds: float = 30.0
    max_asset_retries: int = 2

    def wait_for(self, consecutive_errors: int) -> float:
        """Return the pause (seconds) after ``consecutive_errors`` failures."""
        return self.cooldown_seconds * consecutive_errors


#: Attributes an analyzer with a fallback model adds to the assets it asked
#: the fallback model about (next to ``<prefix>_first_pass_<key>``).
_FALLBACK_ATTRIBUTES = frozenset(
    {'fallback_reason', 'fallback_unresolved', 'first_pass_model_used'}
)

#: Confidence words a model may answer with, ranked from least to most sure.
CONFIDENCE_LEVELS: dict[str, int] = {
    'none': 0,
    'very low': 0,
    'low': 1,
    'medium': 2,
    'moderate': 2,
    'high': 3,
    'very high': 4,
    'certain': 4,
}

_CONFIDENCE_WORD = re.compile(
    '|'.join(sorted(map(re.escape, CONFIDENCE_LEVELS), key=len, reverse=True))
)


def _answer_key(key: Any) -> str:
    """An answer key as the analyzer writes it: lower case, underscores."""
    return str(key).strip().lower().replace(' ', '_')


def _answer_value(value: Any) -> str:
    """An answer value for comparison: text, trimmed, lower case."""
    return str(value).strip().strip('.').strip().lower()


def _confidence_level(value: Any) -> int | None:
    """The rank of a confidence word (``'High.'`` -> 3), ``None`` if it has none."""
    match = _CONFIDENCE_WORD.match(_answer_value(value))
    return CONFIDENCE_LEVELS[match.group(0)] if match else None


def _confidence_number(value: Any) -> float | None:
    """A confidence given as a number (``'85%'`` -> 0.85), ``None`` if it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    percent = text.endswith('%')
    try:
        number = float(text.rstrip('%').strip())
    except ValueError:
        return None
    return number / 100.0 if percent else number


@dataclass(frozen=True)
class FallbackRule:
    """
    What makes an answer unsure, so the fallback model is asked as well.

    :class:`AssetAnalyzer` checks every answer of its first model against
    this rule and sends the assets that trip it to ``fallback_model``. Any
    one of the conditions is enough:

    - the first model gave no answer at all (``no_answer``);
    - the answer states a confidence below ``min_confidence``;
    - a field of the answer holds one of the values listed in ``answers``;
    - a field named in ``expected`` is missing or holds another value;
    - ``check`` says so, which is the place for anything else, such as an
      answer that contradicts what the asset already says.

    Fields are named as the model answers them, without the analyzer's
    attribute prefix and in any case (``'Class'``, ``'class'`` and
    ``'CLASS'`` are the same field). Values are compared as text, ignoring
    case and surrounding spaces.

    Attributes:
        no_answer (bool):
            Ask the fallback model when the first model returned nothing:
            the request failed after its retries, the provider refused the
            images, or the reply was empty. Defaults to ``True``.
        min_confidence (str | float | None):
            The lowest confidence the first model may state without being
            second-guessed. A word (``'low'``, ``'medium'``, ``'high'``,
            ``'very high'``) is compared with confidence words, and a
            number with numeric confidences (``0.8`` also matches an
            answer of ``'80%'``). Answers that state no confidence, or
            state it the other way (a number against a word), do not trip
            this condition. ``None`` switches it off. Defaults to
            ``'high'``.
        confidence_field (str):
            The field that holds the confidence. Defaults to
            ``'confidence'``.
        answers (Mapping[str, Sequence[Any]] | None):
            Values that are unsure by themselves, per field, e.g.
            ``{'class': ['No Data', 'Unclear']}``.
        expected (Mapping[str, Sequence[Any]] | None):
            The only values a field may hold, per field. A missing field
            or any other value trips the rule, which catches replies that
            did not follow the requested format.
        check (Callable[[PhysicalAsset, dict], str | bool | None] | None):
            A function called with the asset and the parsed answer. A
            true result trips the rule; a string is recorded as the
            reason. It is not called when there is no answer.

    Example:
        >>> rule = FallbackRule(answers={'class': ['No Data']})
        >>> rule.reason(None, {'Class': 'Burned Vehicle', 'Confidence': 'High'})
        >>> rule.reason(None, {'Class': 'Burned Vehicle', 'Confidence': 'Medium'})
        'confidence is medium, below high'
        >>> rule.reason(None, {'class': 'no data', 'confidence': 'high'})
        'class is no data'
        >>> rule.reason(None, None)
        'no answer'

        Ask again when the model contradicts an earlier survey:

        >>> def contradicts_survey(asset, answer):
        ...     if asset.attributes.get('survey') == 'burned':
        ...         if 'burned' not in str(answer.get('class', '')).lower():
        ...             return 'the survey says burned'
        >>> rule = FallbackRule(check=contradicts_survey)
    """

    no_answer: bool = True
    min_confidence: str | float | None = 'high'
    confidence_field: str = 'confidence'
    answers: Mapping[str, Sequence[Any]] | None = None
    expected: Mapping[str, Sequence[Any]] | None = None
    check: Callable[[PhysicalAsset, dict[str, Any]], str | bool | None] | None = None

    def __post_init__(self) -> None:
        """Reject a confidence threshold that could never be compared."""
        threshold = self.min_confidence
        if isinstance(threshold, bool) or (
            isinstance(threshold, str) and _confidence_level(threshold) is None
        ):
            raise ValueError(
                f'min_confidence must be a number, None or one of '
                f'{", ".join(repr(w) for w in CONFIDENCE_LEVELS)}; got {threshold!r}.'
            )
        for name in ('answers', 'expected'):
            table = getattr(self, name)
            if table is None:
                continue
            for values in table.values():
                if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                    raise TypeError(
                        f'{name} maps each field to a list of values, e.g. '
                        f"{{'class': ['No Data']}}; got {values!r}."
                    )

    def _confidence_reason(self, answer: Mapping[str, Any]) -> str | None:
        """Why the stated confidence is too low, or ``None``."""
        threshold = self.min_confidence
        field = _answer_key(self.confidence_field)
        if threshold is None or field not in answer:
            return None
        stated = answer[field]
        if isinstance(threshold, str):
            level, floor = _confidence_level(stated), _confidence_level(threshold)
            too_low = level is not None and floor is not None and level < floor
        else:
            number = _confidence_number(stated)
            # A model asked for 0-1 sometimes answers 0-100, and the reverse:
            if number is not None and number > 1.0 >= threshold:
                number /= 100.0
            too_low = number is not None and number < threshold
        if not too_low:
            return None
        return f'{field} is {_answer_value(stated)}, below {threshold}'

    def reason(
        self, asset: PhysicalAsset, answer: Mapping[str, Any] | None
    ) -> str | None:
        """
        Say why an answer is unsure.

        Args:
            asset: The asset the answer is about. Only ``check`` looks at
                it, so a rule without one can be tried out with ``None``.
            answer: The parsed answer of the model, ``None`` or empty when
                it gave none.

        Returns:
            str | None: The reasons, joined by ``'; '``, or ``None`` when
            the answer stands.
        """
        if not answer:
            return 'no answer' if self.no_answer else None
        fields = {_answer_key(key): value for key, value in answer.items()}
        reasons: list[str] = []

        confidence = self._confidence_reason(fields)
        if confidence:
            reasons.append(confidence)

        for field, unsure_values in (self.answers or {}).items():
            key = _answer_key(field)
            if key in fields and _answer_value(fields[key]) in {
                _answer_value(v) for v in unsure_values
            }:
                reasons.append(f'{key} is {_answer_value(fields[key])}')

        for field, allowed in (self.expected or {}).items():
            key = _answer_key(field)
            if key not in fields:
                reasons.append(f'{key} is missing')
            elif _answer_value(fields[key]) not in {_answer_value(v) for v in allowed}:
                reasons.append(
                    f'{key} is {_answer_value(fields[key])}, not an expected answer'
                )

        if self.check is not None:
            verdict = self.check(asset, dict(answer))
            if isinstance(verdict, str) and verdict.strip():
                reasons.append(verdict.strip())
            elif verdict and not isinstance(verdict, str):
                reasons.append('custom check')

        return '; '.join(reasons) or None


class AssetAnalyzer:
    """
    Describe every asset in a collection with a vision-language model.

    Args:
        model (BaseInferenceModel | str):
            A rapidtools model wrapper, or the name of a provider
            (``'gemini'``, ``'claude'``, ``'gemma4'``, ...; see
            :func:`rapidtools.models.list_providers`), in which case the
            model is built with :func:`rapidtools.models.load` from
            ``model_options``.
        prompt (str | Path):
            Prompt text or path to a prompt file applied to every asset.
        attribute_prefix (str | None):
            Prefix of the attributes written to each asset. Defaults to the
            provider's prefix (``'gemini'``, ``'qwen_vl'``, ...).
        max_workers (int | None):
            Concurrent requests for hosted models. Defaults to 5 for APIs and
            1 for local models (local inference is never threaded).
        batch_size (int):
            Assets per batch when the model offers ``run_inference_batch``.
            Defaults to 4.
        max_images_per_asset (int | None):
            Cap on the images sent per asset; ``None`` sends them all.
        image_filter (Callable[[ImageAsset], bool] | None):
            Optional predicate selecting which images to analyze.
        cancel_event (threading.Event | None):
            Cooperative cancellation flag checked between assets/batches.
        rate_limit (RateLimitPolicy | None):
            Back-off and retry policy for hosted models; ``None`` uses a
            30-second cooldown with two retry passes for APIs and no cooldown
            for local models.
        generation (GenerationConfig | None):
            Per-call generation options (``json_mode``, ``temperature``, ...)
            forwarded to the model.
        mode (str | None):
            Force ``'api'`` (threaded) or ``'local'`` (sequential/batched)
            execution; inferred from the model when ``None``.
        fallback_model (BaseInferenceModel | str | None):
            A second model that is asked about the assets the first one is
            not sure of: a loaded model wrapper of any provider, or, when
            ``model`` is a provider name, the name of another model of that
            provider (built with the same ``model_options``). It gets the
            same images and prompt. ``None`` (default) asks one model only.
        fallback_when (FallbackRule | Callable | None):
            What makes an answer unsure. ``None`` uses
            :class:`FallbackRule` as it comes: no answer, or a stated
            confidence below ``'high'``. A function ``(asset, answer)`` is
            short for ``FallbackRule(min_confidence=None, check=function)``.
        **model_options:
            With a provider name as ``model``, the arguments of
            :func:`rapidtools.models.load` for it (``api_key``, ``model_id``,
            ``device``, ...). Hosted providers read their key from the
            environment when ``api_key`` is left out.

    Example:
        >>> from rapidtools.models import GenerationConfig, load
        >>> from rapidtools.processing import AssetAnalyzer
        >>> analyzer = AssetAnalyzer(
        ...     load('qwen_vl', model_id='Qwen/Qwen3.5-9B', load_in_4bit=True),
        ...     prompt='Return JSON with a damage_level key.',
        ...     batch_size=4,
        ...     generation=GenerationConfig(json_mode=True, temperature=0.0),
        ... )
        >>> collection = analyzer(collection)
        >>> collection.get('bldg_01').attributes['qwen_vl_damage_level']
        'moderate'

        A fast model first, a stronger one for what it is not sure of:

        >>> analyzer = AssetAnalyzer(
        ...     'gemini',
        ...     model_id='gemini-3.8-flash',
        ...     prompt='Answer with Class and Confidence (High, Medium or Low).',
        ...     fallback_model='gemini-4-carbon',
        ...     fallback_when=FallbackRule(answers={'class': ['No Data']}),
        ... )
        >>> collection = analyzer(collection)
        >>> asset = collection.get('vehicle_07')
        >>> asset.attributes['ai_model_used'], asset.attributes['fallback_reason']
        ('gemini-4-carbon', 'confidence is medium, below high')
        >>> asset.attributes['gemini_first_pass_class']
        'Intact Vehicle'

    The answer of the fallback model replaces the first one under the same
    attribute names, and ``ai_model_used`` names the model that gave it.
    An asset that went to the fallback model also carries
    ``fallback_reason`` (why), ``first_pass_model_used`` and the first
    answer under ``<prefix>_first_pass_<key>``. ``fallback_unresolved``
    is set when the fallback model's answer trips the rule as well, or
    when it gave none (the first answer is then kept): those are the
    assets left for a person to look at.
    """

    stage = Stage.ANALYZE

    #: Default attribute prefix when neither the model nor the caller gives one.
    ATTRIBUTE_PREFIX: str | None = None
    PROVIDER_NAME: str | None = None

    def __init__(
        self,
        model: BaseInferenceModel | str,
        prompt: str | Path = '',
        attribute_prefix: str | None = None,
        max_workers: int | None = None,
        batch_size: int = 4,
        max_images_per_asset: int | None = None,
        image_filter: Callable[[ImageAsset], bool] | None = None,
        cancel_event: threading.Event | None = None,
        rate_limit: RateLimitPolicy | None = None,
        generation: GenerationConfig | None = None,
        mode: str | None = None,
        fallback_model: BaseInferenceModel | str | None = None,
        fallback_when: FallbackRule
        | Callable[[PhysicalAsset, dict[str, Any]], str | bool | None]
        | None = None,
        **model_options: Any,
    ) -> None:
        """Wrap ``model`` for use as the analysis step of a pipeline."""
        if fallback_model is None and fallback_when is not None:
            raise ValueError(
                'fallback_when says when to ask a second model, so it needs '
                'fallback_model as well.'
            )
        if isinstance(model, str):
            from rapidtools.models import load

            provider = model
            model = load(provider, **model_options)
            if isinstance(fallback_model, str):
                fallback_model = load(
                    provider, **{**model_options, 'model_id': fallback_model}
                )
        elif isinstance(fallback_model, str):
            raise TypeError(
                f'fallback_model={fallback_model!r} names a model of the same '
                'provider, which only works when the first model is given by '
                "provider name, as in AssetAnalyzer('gemini', model_id=..., "
                'fallback_model=...). With a loaded model, pass a loaded '
                'fallback model as well: rapidtools.models.load(...).'
            )
        elif model_options:
            raise TypeError(
                'Model options ('
                + ', '.join(sorted(model_options))
                + ') can only be given with a provider name such as '
                "AssetAnalyzer('gemini', ...); configure a loaded model where it "
                'is built.'
            )
        self.model = model
        self.prompt = resolve_prompt_text(prompt)
        self.image_filter = image_filter
        self.cancel_event = cancel_event
        self.generation = generation
        self.max_images_per_asset = max_images_per_asset
        self.batch_size = max(1, batch_size)

        info = getattr(model, 'INFO', None)
        if mode is None:
            if info is not None and info.kind in ('api', 'local'):
                mode = info.kind
            elif isinstance(model, BaseLocalInferenceModel):
                mode = 'local'
            else:
                mode = 'api'
        if mode not in ('api', 'local'):
            raise ValueError(f"mode must be 'api' or 'local', got {mode!r}.")
        self.mode = mode

        prefix = attribute_prefix or type(self).ATTRIBUTE_PREFIX
        if not prefix:
            prefix = info.attribute_prefix if info is not None else 'vlm'
        self.ATTRIBUTE_PREFIX = prefix or 'vlm'
        self.PROVIDER_NAME = type(self).PROVIDER_NAME or (
            info.label if info is not None else 'VLM'
        )

        # As given, for the fallback model, which may be of the other kind:
        max_workers_given, rate_limit_given = max_workers, rate_limit
        if max_workers is None:
            max_workers = 5 if self.mode == 'api' else 1
        self.max_workers = max(1, max_workers)

        if rate_limit is None:
            rate_limit = RateLimitPolicy() if self.mode == 'api' else RateLimitPolicy(0)
        self.rate_limit = rate_limit
        self._lock = threading.Lock()
        self._global_cooldown_until = 0.0
        self._consecutive_error_count = 0
        # IDs of assets the provider rejected outright (refusal, 4xx, safety
        # block): they are reported as failed but neither pause the workers
        # nor get another pass.
        self._permanent_failures: set[str] = set()

        self.model_id = getattr(model, 'model_id', None)

        # The parsed answer of every asset of the current run, by asset id:
        # what the fallback rule looks at.
        self._answers: dict[str, dict[str, Any]] = {}
        self.fallback_when: FallbackRule | None = None
        self.fallback: AssetAnalyzer | None = None
        if fallback_model is not None:
            if fallback_when is None:
                fallback_when = FallbackRule()
            elif not isinstance(fallback_when, FallbackRule):
                if not callable(fallback_when):
                    raise TypeError(
                        'fallback_when must be a FallbackRule or a function '
                        f'(asset, answer); got {type(fallback_when).__name__}.'
                    )
                fallback_when = FallbackRule(min_confidence=None, check=fallback_when)
            self.fallback_when = fallback_when
            # The second model runs through an analyzer of its own, so it
            # gets the threading, batching and back-off its kind needs. It
            # writes under this analyzer's prefix: one set of attributes
            # whichever model answered.
            self.fallback = AssetAnalyzer(
                fallback_model,
                prompt=self.prompt,
                attribute_prefix=self.attribute_prefix,
                max_workers=max_workers_given,
                batch_size=batch_size,
                max_images_per_asset=max_images_per_asset,
                image_filter=image_filter,
                cancel_event=cancel_event,
                rate_limit=rate_limit_given,
                generation=generation,
            )

    # ------------------------------------------------------------ properties
    @property
    def attribute_prefix(self) -> str:
        """Prefix of the attributes written to each asset."""
        # ``__init__`` always stores a non-empty prefix; the class attribute
        # is Optional only so subclasses may leave it unset.
        return self.ATTRIBUTE_PREFIX or 'vlm'

    @property
    def answer_attributes(self) -> list[str]:
        """
        Attribute names the last run wrote, in the order of the answers.

        They follow the output format of the prompt, so the first one is its
        leading field. When answers differ in their fields, the most common
        set is returned. The list is empty before a run and when no asset
        was answered.

        Example:
            >>> analyzer(collection)  # prompt asks for "Level" then "Justification"
            >>> analyzer.answer_attributes
            ['gemini_level', 'gemini_justification']
        """
        layouts = Counter(tuple(answer) for answer in self._answers.values() if answer)
        if not layouts:
            return []
        [(keys, _)] = layouts.most_common(1)
        return [f'{self.attribute_prefix}_{key}' for key in keys]

    @property
    def fallback_model(self) -> BaseInferenceModel | None:
        """The model asked about unsure answers, ``None`` without one."""
        return self.fallback.model if self.fallback is not None else None

    @property
    def cooldown_duration(self) -> float:
        """Base cooldown in seconds (from :attr:`rate_limit`)."""
        return self.rate_limit.cooldown_seconds

    # --------------------------------------------------------------- helpers
    def _parse_structured_results(self, text: str) -> dict[str, Any]:
        """Extract key-value pairs from the model response."""
        return parse_structured_results(text)

    def _image_paths(self, asset: PhysicalAsset) -> list[Path]:
        """Return the downloaded image paths of an asset after filtering/capping."""
        target_images = asset.image_assets
        if self.image_filter is not None:
            target_images = target_images.filter(self.image_filter)
        paths = [img.path for img in target_images if img.is_downloaded]
        if self.max_images_per_asset is not None:
            paths = paths[: self.max_images_per_asset]
        return paths

    def _infer(self, image_paths: list[Path], prompt: str) -> Any:
        """Call the model, forwarding the generation config when one is set."""
        if self.generation is not None:
            return self.model.run_inference(
                image_inputs=image_paths, prompt=prompt, config=self.generation
            )
        return self.model.run_inference(image_inputs=image_paths, prompt=prompt)

    def _apply_result(self, asset: PhysicalAsset, img_paths: list, result: Any) -> bool:
        """Write a model response onto the asset; return ``True`` on success."""
        if result is None or not result.text:
            return False
        structured_data = self._parse_structured_results(result.text)
        prefix = self.ATTRIBUTE_PREFIX
        if not structured_data:
            structured_data = {'analysis_raw': result.text}
        for key, val in structured_data.items():
            asset.attributes[f'{prefix}_{key}'] = val
        asset.attributes['ai_model_used'] = getattr(self.model, 'model_id', None)
        asset.attributes['images_analyzed_count'] = len(img_paths)
        self._answers[asset.id] = dict(structured_data)
        return True

    # ------------------------------------------------------------- API mode
    def _process_single_asset(self, asset: PhysicalAsset) -> bool:
        """
        Analyze one asset, honoring the shared rate-limit cooldown.

        Returns:
            bool: ``True`` when attributes were written.
        """
        if is_canceled(self.cancel_event):
            return False

        with self._lock:
            wait_time = self._global_cooldown_until - time.time()
        if wait_time > 0:
            logger.debug(
                f'Asset {asset.id} delayed: global cooldown active for '
                f'{int(wait_time)}s...'
            )
            time.sleep(wait_time)

        image_paths = self._image_paths(asset)
        if not image_paths:
            return False

        result = self._infer(image_paths, self.prompt)

        if (
            result is not None
            and getattr(result, 'failed', False)
            and not getattr(result, 'retryable', True)
        ):
            # A rejection is not a rate limit: do not stall the other workers
            # or re-send the same request later.
            logger.error(
                f'Asset {asset.id} was rejected by the provider ({result.error}); '
                'it will not be retried.'
            )
            with self._lock:
                self._permanent_failures.add(asset.id)
            return False

        if result is None or not result.text:
            with self._lock:
                self._consecutive_error_count += 1
                dynamic_wait = self.rate_limit.wait_for(self._consecutive_error_count)
                if dynamic_wait > 0:
                    self._global_cooldown_until = time.time() + dynamic_wait
                logger.warning(
                    f'Request failed for asset {asset.id} (consecutive failures: '
                    f'{self._consecutive_error_count}); pausing all workers for '
                    f'{dynamic_wait:g}s. The asset will be retried later.'
                )
            return False

        with self._lock:
            if self._consecutive_error_count > 0:
                logger.info('Successful response received. Resetting error multiplier.')
                self._consecutive_error_count = 0

        return self._apply_result(asset, image_paths, result)

    def _run_pass(
        self, assets: list[PhysicalAsset], description: str
    ) -> list[PhysicalAsset]:
        """Analyze ``assets`` concurrently and return the ones that failed."""
        workers = min(self.max_workers, max(1, len(assets)))
        failed: list[PhysicalAsset] = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_asset = {
                executor.submit(self._process_single_asset, asset): asset
                for asset in assets
            }
            for future in tqdm(
                as_completed(future_to_asset), total=len(assets), desc=description
            ):
                asset = future_to_asset[future]
                if is_canceled(self.cancel_event):
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                try:
                    if not future.result() and asset.id not in self._permanent_failures:
                        failed.append(asset)
                except Exception as e:  # noqa: BLE001 - reported per asset
                    logger.error(f'Error on asset {asset.id}: {e}')
                    failed.append(asset)
        return failed

    def _run_api(self, assets: list[PhysicalAsset]) -> int:
        """
        Analyze assets concurrently with retry passes; return the failures.

        Assets without downloaded images are skipped up front. Assets whose
        request failed transiently (rate limit, timeout, network error) are
        retried in up to ``rate_limit.max_asset_retries`` further passes;
        assets the provider rejected (refusal, safety block, 4xx) are counted
        as failed without a retry.
        """
        self._permanent_failures = set()
        pending = [asset for asset in assets if self._image_paths(asset)]
        skipped = len(assets) - len(pending)
        if skipped:
            logger.info(f'{skipped} assets have no downloaded images and are skipped.')
        workers = min(self.max_workers, max(1, len(pending)))
        logger.info(
            f'{self.PROVIDER_NAME}: analyzing {len(pending)} assets with {workers} '
            f'workers (base cooldown: {self.cooldown_duration:g}s, up to '
            f'{self.rate_limit.max_asset_retries} retry passes).'
        )
        failed: list[PhysicalAsset] = []
        for attempt in range(1 + max(0, self.rate_limit.max_asset_retries)):
            if not pending or is_canceled(self.cancel_event):
                break
            description = (
                'Analyzing Assets' if attempt == 0 else f'Retry pass {attempt}'
            )
            if attempt > 0:
                logger.info(
                    f'Retrying {len(pending)} assets that failed (pass {attempt} of '
                    f'{self.rate_limit.max_asset_retries})...'
                )
            failed = self._run_pass(pending, description)
            pending = failed
        if failed:
            logger.error(
                f'{len(failed)} assets still failed after all retries: '
                f'{", ".join(a.id for a in failed[:10])}'
                f'{"..." if len(failed) > 10 else ""}'
            )
        if self._permanent_failures:
            logger.error(
                f'{len(self._permanent_failures)} assets were rejected by the '
                'provider and not retried.'
            )
        return len(failed) + len(self._permanent_failures) + skipped

    # ----------------------------------------------------------- local mode
    def _run_local(self, assets: list[PhysicalAsset]) -> int:
        """Analyze assets sequentially or in batches; return the failures."""
        run_inference_batch = getattr(self.model, 'run_inference_batch', None)
        batched = run_inference_batch is not None
        batch_size = self.batch_size if batched else 1
        total_batches = math.ceil(len(assets) / batch_size)
        logger.info(
            f'{self.PROVIDER_NAME}: analyzing {len(assets)} assets in batches of '
            f'{batch_size}...'
        )
        failed = 0
        for i in tqdm(
            range(0, len(assets), batch_size),
            total=total_batches,
            desc='Batch Analysis',
        ):
            raise_if_canceled(self.cancel_event, f'{self.PROVIDER_NAME} analysis')
            batch_assets = assets[i : i + batch_size]
            batch_images = [self._image_paths(a) for a in batch_assets]

            if run_inference_batch is not None:
                kwargs = {'config': self.generation} if self.generation else {}
                results = run_inference_batch(
                    batch_images, [self.prompt] * len(batch_assets), **kwargs
                )
            else:
                results = [
                    self._infer(paths, self.prompt) if paths else None
                    for paths in batch_images
                ]

            for asset, img_paths, result in zip(
                batch_assets, batch_images, results, strict=True
            ):
                if not self._apply_result(asset, img_paths, result):
                    failed += 1

            self._release_gpu_memory()
        return failed

    @staticmethod
    def _release_gpu_memory() -> None:
        """Clear the CUDA cache between batches when PyTorch is available."""
        try:
            import torch
        except ImportError:  # pragma: no cover - torch is a dependency
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -------------------------------------------------------------- fallback
    def _run(self, assets: list[PhysicalAsset]) -> int:
        """Analyze ``assets`` with this analyzer's model; return the failures."""
        self._answers = {}
        if self.mode == 'api':
            return self._run_api(assets)
        return self._run_local(assets)

    def _clear_fallback_attributes(self, asset: PhysicalAsset) -> None:
        """Drop what an earlier run with a fallback model left on an asset."""
        first_pass = f'{self.attribute_prefix}_first_pass_'
        for key in list(asset.attributes):
            if key in _FALLBACK_ATTRIBUTES or key.startswith(first_pass):
                del asset.attributes[key]

    def _run_fallback(self, assets: list[PhysicalAsset]) -> int:
        """
        Ask the fallback model about the assets whose answer is unsure.

        Args:
            assets: The assets the first model was asked about.

        Returns:
            int: How many of ``assets`` have no answer from either model.
        """
        fallback, rule = self.fallback, self.fallback_when
        assert fallback is not None and rule is not None
        prefix = self.attribute_prefix
        with_images = [asset for asset in assets if self._image_paths(asset)]
        unsure: dict[str, str] = {}
        for asset in with_images:
            reason = rule.reason(asset, self._answers.get(asset.id))
            if reason:
                unsure[asset.id] = reason
        unanswered = sum(1 for a in with_images if a.id not in self._answers)
        if not unsure:
            logger.info(
                f'{self.PROVIDER_NAME}: no answer was unsure, so the fallback '
                f'model ({fallback.model_id}) was not asked.'
            )
            return unanswered + len(assets) - len(with_images)

        tally: dict[str, int] = {}
        for reason in unsure.values():
            for part in reason.split('; '):
                tally[part] = tally.get(part, 0) + 1
        most = sorted(tally.items(), key=lambda item: -item[1])[:5]
        logger.info(
            f'{self.PROVIDER_NAME}: {len(unsure)} of {len(with_images)} answers '
            f'are unsure ({", ".join(f"{n} x {why}" for why, n in most)}'
            f'{", ..." if len(tally) > len(most) else ""}); asking '
            f'{fallback.model_id}.'
        )

        # Take the first answers off the assets, so that a field the second
        # model leaves out is not mistaken for part of its answer:
        again = [asset for asset in with_images if asset.id in unsure]
        first_model = {a.id: a.attributes.get('ai_model_used') for a in again}
        for asset in again:
            for key in self._answers.get(asset.id, {}):
                asset.attributes.pop(f'{prefix}_{key}', None)

        # Options may have been changed on this analyzer since it was built:
        fallback.prompt = self.prompt
        fallback.image_filter = self.image_filter
        fallback.cancel_event = self.cancel_event
        fallback.generation = self.generation
        fallback.max_images_per_asset = self.max_images_per_asset
        fallback._run(again)

        answered = unresolved = 0
        for asset in again:
            first = self._answers.get(asset.id, {})
            second = fallback._answers.get(asset.id)
            asset.attributes['fallback_reason'] = unsure[asset.id]
            if second is None:
                # Nothing better came back: the first answer stands.
                for key, value in first.items():
                    asset.attributes[f'{prefix}_{key}'] = value
                if first:
                    asset.attributes['ai_model_used'] = first_model[asset.id]
                asset.attributes['fallback_unresolved'] = (
                    'the fallback model gave no answer'
                )
                unresolved += 1
                continue
            answered += 1
            asset.attributes['first_pass_model_used'] = self.model_id
            for key, value in first.items():
                asset.attributes[f'{prefix}_first_pass_{key}'] = value
            still = rule.reason(asset, second)
            if still:
                asset.attributes['fallback_unresolved'] = still
                unresolved += 1
        logger.info(
            f'{fallback.PROVIDER_NAME}: {fallback.model_id} answered {answered} of '
            f'{len(again)} unsure assets; {unresolved} are still unsure '
            "(see the 'fallback_unresolved' attribute)."
        )
        without_answer = sum(
            1
            for asset in with_images
            if asset.id not in self._answers and asset.id not in fallback._answers
        )
        return without_answer + len(assets) - len(with_images)

    # -------------------------------------------------------------- __call__
    def __call__(
        self, asset_collection: PhysicalAssetCollection
    ) -> PhysicalAssetCollection:
        """
        Analyze every asset that has downloaded images.

        Args:
            asset_collection: The assets to describe.

        Returns:
            PhysicalAssetCollection: The same collection with new attributes.

        Raises:
            OperationCanceled: If ``cancel_event`` is set during the run.
        """
        assets_with_images = [a for a in asset_collection if len(a.image_assets) > 0]
        if not assets_with_images:
            logger.warning('No assets with images found to analyze. Skipping.')
            return asset_collection

        if not self.prompt.strip():
            raise ValueError(
                'AssetAnalyzer has no prompt: pass prompt="..." (or a path to a '
                'prompt file) when creating it, or set analyzer.prompt.'
            )

        if self.fallback is not None:
            for asset in assets_with_images:
                self._clear_fallback_attributes(asset)

        failed = self._run(assets_with_images)

        raise_if_canceled(self.cancel_event, f'{self.PROVIDER_NAME} analysis')

        if self.fallback is not None:
            failed = self._run_fallback(assets_with_images)
            raise_if_canceled(self.cancel_event, f'{self.PROVIDER_NAME} analysis')

        if failed > 0:
            logger.error(f'{self.PROVIDER_NAME}: {failed} assets failed to process.')
        else:
            logger.info(f'{self.PROVIDER_NAME}: All assets processed successfully.')
        return asset_collection


# ======================================================================
# Deprecated provider-specific wrappers (kept for backward compatibility)
# ======================================================================


def _warn_deprecated(old: str, provider: str) -> None:
    """Emit the standard deprecation warning for a provider-specific analyzer."""
    warnings.warn(
        f'{old} is deprecated and will be removed in a future release; use '
        f"AssetAnalyzer(rapidtools.models.load('{provider}', ...), prompt=...) "
        'instead.',
        DeprecationWarning,
        stacklevel=3,
    )


class BaseAPIAssetAnalyzer(AssetAnalyzer):
    """
    Deprecated base for hosted-API analyzers; builds the model from ``MODEL_CLASS``.

    Prefer :class:`AssetAnalyzer` with :func:`rapidtools.models.load`.

    Example:
        >>> analyzer = GeminiAssetAnalyzer(api_key='...', prompt='Rate it 0-5.')
        >>> collection = analyzer(collection)
    """

    MODEL_CLASS: Any = 'GeminiInference'
    ATTRIBUTE_PREFIX = 'gemini'
    PROVIDER_NAME = 'Gemini API'
    DEFAULT_MODEL_ID: str | None = None

    def __init__(
        self,
        api_key: str | Path | None = None,
        prompt: str | Path = '',
        model_id: str | None = None,
        max_workers: int | None = 5,
        max_retries: int | None = 3,
        cooldown_duration: int | None = 30,
        system_instruction: str | None = None,
        temperature: float = 0.4,
        max_tokens: int | None = None,
        image_filter: Callable[[ImageAsset], bool] | None = None,
        cancel_event: threading.Event | None = None,
    ):
        """
        Build the provider model and wrap it in an :class:`AssetAnalyzer`.

        Args:
            api_key: Provider API key (or path to a file containing it).
            prompt: Text prompt or path to a prompt file.
            model_id: Provider model ID. Defaults to the provider's default.
            max_workers: Concurrent threads. Defaults to 5.
            max_retries: Retries per individual request. Defaults to 3.
            cooldown_duration: Base seconds to wait on rate limit. Defaults to 30.
            system_instruction: Optional model persona/constraints.
            temperature: Randomness (0.0 to 2.0).
            max_tokens: Maximum output length; ``None`` uses the model's
                default (2,048 for most models).
            image_filter: Optional function to filter ImageAssets.
            cancel_event: Optional ``threading.Event``; when set, the analyzer
                stops submitting requests and raises ``OperationCanceled``.
        """
        _warn_deprecated(type(self).__name__, type(self).ATTRIBUTE_PREFIX)
        self.max_retries = max_retries
        model_kwargs: dict[str, Any] = dict(
            api_key=api_key,
            max_workers=max_workers,
            max_retries=max_retries,
            system_instruction=system_instruction,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        chosen = model_id or self.DEFAULT_MODEL_ID
        if chosen:
            model_kwargs['model_id'] = chosen
        model = _model_class(self.MODEL_CLASS)(**model_kwargs)
        super().__init__(
            model,
            prompt=prompt,
            attribute_prefix=type(self).ATTRIBUTE_PREFIX,
            max_workers=max_workers,
            image_filter=image_filter,
            cancel_event=cancel_event,
            rate_limit=RateLimitPolicy(cooldown_duration or 0),
            mode='api',
        )


class GeminiAssetAnalyzer(BaseAPIAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('gemini', ...))``. Prefix ``gemini_``."""

    MODEL_CLASS = 'GeminiInference'
    ATTRIBUTE_PREFIX = 'gemini'
    PROVIDER_NAME = 'Gemini API'
    DEFAULT_MODEL_ID = GEMINI_ANALYZER_DEFAULT_MODEL


class ClaudeAssetAnalyzer(BaseAPIAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('claude', ...))``. Prefix ``claude_``."""

    MODEL_CLASS = 'ClaudeInference'
    ATTRIBUTE_PREFIX = 'claude'
    PROVIDER_NAME = 'Claude API'
    DEFAULT_MODEL_ID = ANTHROPIC_DEFAULT_MODEL


class OpenAIAssetAnalyzer(BaseAPIAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('openai', ...))``. Prefix ``openai_``."""

    MODEL_CLASS = 'OpenAIInference'
    ATTRIBUTE_PREFIX = 'openai'
    PROVIDER_NAME = 'OpenAI API'
    DEFAULT_MODEL_ID = OPENAI_DEFAULT_MODEL


class MuseSparkAssetAnalyzer(BaseAPIAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('muse_spark', ...))``."""

    MODEL_CLASS = 'MuseSparkInference'
    ATTRIBUTE_PREFIX = 'muse_spark'
    PROVIDER_NAME = 'Meta Model API'
    DEFAULT_MODEL_ID = MUSE_SPARK_DEFAULT_MODEL


class QwenAssetAnalyzer(BaseAPIAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('qwen', ...))``. Prefix ``qwen_``."""

    MODEL_CLASS = 'QwenInference'
    ATTRIBUTE_PREFIX = 'qwen'
    PROVIDER_NAME = 'Qwen API'
    DEFAULT_MODEL_ID = QWEN_DEFAULT_MODEL


class BaseLocalAssetAnalyzer(AssetAnalyzer):
    """
    Compatibility alias for :class:`AssetAnalyzer` in local (sequential) mode.

    Example:
        >>> analyzer = BaseLocalAssetAnalyzer(Gemma4Inference(), prompt='Rate it.')
        >>> collection = analyzer(collection)
    """

    ATTRIBUTE_PREFIX = 'vlm'
    PROVIDER_NAME = 'Local VLM'

    def __init__(
        self,
        model: Any,
        prompt: str | Path = '',
        max_images_per_asset: int = 2,
        batch_size: int = 4,
        image_filter: Callable[[ImageAsset], bool] | None = None,
        cancel_event: threading.Event | None = None,
        attribute_prefix: str | None = None,
    ) -> None:
        """
        Wrap an already-loaded local model.

        Args:
            model: A local inference model exposing ``run_inference`` (and
                optionally ``run_inference_batch``) plus a ``model_id``.
            prompt: Text instruction or path to a prompt file.
            max_images_per_asset: Safeguard limit on images passed per asset.
            batch_size: Assets processed simultaneously when the model
                supports batching.
            image_filter: Optional function to filter ``ImageAsset`` objects.
            cancel_event: Optional ``threading.Event`` checked between batches.
            attribute_prefix: Overrides the class-level ``ATTRIBUTE_PREFIX``.
        """
        super().__init__(
            model,
            prompt=prompt,
            attribute_prefix=attribute_prefix or type(self).ATTRIBUTE_PREFIX,
            batch_size=batch_size,
            max_images_per_asset=max_images_per_asset,
            image_filter=image_filter,
            cancel_event=cancel_event,
            mode='local',
        )


class Gemma4AssetAnalyzer(BaseLocalAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('gemma4', ...))``. Prefix ``gemma4_``."""

    ATTRIBUTE_PREFIX = 'gemma4'
    PROVIDER_NAME = 'Gemma-4'

    def __init__(
        self,
        prompt: str | Path = '',
        model_id: str = GEMMA4_DEFAULT_MODEL,
        device: str = 'auto',
        temperature: float = 0.4,
        max_tokens: int = 512,
        max_images_per_asset: int = 2,
        batch_size: int = 4,
        image_filter: Callable[[ImageAsset], bool] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Build a :class:`~rapidtools.models.Gemma4Inference` and wrap it."""
        _warn_deprecated('Gemma4AssetAnalyzer', 'gemma4')
        model = _model_class('Gemma4Inference')(
            model_id=model_id,
            device=device,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        super().__init__(
            model,
            prompt=prompt,
            max_images_per_asset=max_images_per_asset,
            batch_size=batch_size,
            image_filter=image_filter,
            cancel_event=cancel_event,
        )


class LlamaVisionAssetAnalyzer(BaseLocalAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('llama', ...))``. Prefix ``llama_``."""

    ATTRIBUTE_PREFIX = 'llama'
    PROVIDER_NAME = 'Llama Vision'

    def __init__(
        self,
        prompt: str | Path = '',
        model_id: str = LLAMA_DEFAULT_MODEL,
        device: str = 'auto',
        load_in_4bit: bool = True,
        temperature: float = 0.4,
        max_tokens: int = 512,
        max_images_per_asset: int = 2,
        image_filter: Callable[[ImageAsset], bool] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Build a :class:`~rapidtools.models.LlamaVisionInference` and wrap it."""
        _warn_deprecated('LlamaVisionAssetAnalyzer', 'llama')
        model = _model_class('LlamaVisionInference')(
            model_id=model_id,
            device=device,
            load_in_4bit=load_in_4bit,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        super().__init__(
            model,
            prompt=prompt,
            max_images_per_asset=max_images_per_asset,
            batch_size=1,
            image_filter=image_filter,
            cancel_event=cancel_event,
        )


class HFVisionAssetAnalyzer(BaseLocalAssetAnalyzer):
    """
    Deprecated: use ``AssetAnalyzer(load('hf', ...))``. Prefix ``vlm_``.

    Subclasses swap ``MODEL_CLASS`` for a family-specific wrapper.
    """

    MODEL_CLASS: Any = 'HFVisionInference'
    ATTRIBUTE_PREFIX = 'vlm'
    PROVIDER_NAME = 'Hugging Face VLM'

    def __init__(
        self,
        prompt: str | Path = '',
        model_id: str | None = DEFAULT_OPEN_VLM,
        device: str = 'auto',
        load_in_4bit: bool = False,
        temperature: float = 0.4,
        max_tokens: int = 512,
        max_images_per_asset: int = 2,
        batch_size: int = 1,
        image_filter: Callable[[ImageAsset], bool] | None = None,
        cancel_event: threading.Event | None = None,
        attribute_prefix: str | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        """Build ``MODEL_CLASS`` and wrap it."""
        model_class = _model_class(self.MODEL_CLASS)
        info = getattr(model_class, 'INFO', None)
        _warn_deprecated(type(self).__name__, info.key if info else 'hf')
        model = model_class(
            model_id=model_id or model_class.DEFAULT_MODEL,
            device=device,
            load_in_4bit=load_in_4bit,
            temperature=temperature,
            max_tokens=max_tokens,
            trust_remote_code=trust_remote_code,
        )
        super().__init__(
            model,
            prompt=prompt,
            max_images_per_asset=max_images_per_asset,
            batch_size=batch_size,
            image_filter=image_filter,
            cancel_event=cancel_event,
            attribute_prefix=attribute_prefix,
        )


class MuseGlimmerAssetAnalyzer(HFVisionAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('muse_glimmer', ...))``."""

    MODEL_CLASS = 'MuseGlimmerInference'
    ATTRIBUTE_PREFIX = 'muse_glimmer'
    PROVIDER_NAME = 'Muse Glimmer'

    def __init__(
        self,
        prompt: str | Path = '',
        model_id: str = MUSE_GLIMMER_DEFAULT_MODEL,
        device: str = 'auto',
        load_in_4bit: bool = True,
        temperature: float = 0.4,
        max_tokens: int = 512,
        max_images_per_asset: int = 2,
        batch_size: int = 1,
        image_filter: Callable[[ImageAsset], bool] | None = None,
        cancel_event: threading.Event | None = None,
        attribute_prefix: str | None = None,
    ) -> None:
        """Build a :class:`~rapidtools.models.MuseGlimmerInference` and wrap it."""
        super().__init__(
            prompt=prompt,
            model_id=model_id,
            device=device,
            load_in_4bit=load_in_4bit,
            temperature=temperature,
            max_tokens=max_tokens,
            max_images_per_asset=max_images_per_asset,
            batch_size=batch_size,
            image_filter=image_filter,
            cancel_event=cancel_event,
            attribute_prefix=attribute_prefix,
        )


class QwenVisionAssetAnalyzer(HFVisionAssetAnalyzer):
    """Deprecated: use ``AssetAnalyzer(load('qwen_vl', ...))``. Prefix ``qwen_vl_``."""

    MODEL_CLASS = 'QwenVisionInference'
    ATTRIBUTE_PREFIX = 'qwen_vl'
    PROVIDER_NAME = 'Qwen (local)'

    def __init__(
        self,
        prompt: str | Path = '',
        model_id: str = QWEN_VL_DEFAULT_MODEL,
        device: str = 'auto',
        load_in_4bit: bool = False,
        temperature: float = 0.4,
        max_tokens: int = 512,
        max_images_per_asset: int = 2,
        batch_size: int = 1,
        image_filter: Callable[[ImageAsset], bool] | None = None,
        cancel_event: threading.Event | None = None,
        attribute_prefix: str | None = None,
    ) -> None:
        """Build a :class:`~rapidtools.models.QwenVisionInference` and wrap it."""
        super().__init__(
            prompt=prompt,
            model_id=model_id,
            device=device,
            load_in_4bit=load_in_4bit,
            temperature=temperature,
            max_tokens=max_tokens,
            max_images_per_asset=max_images_per_asset,
            batch_size=batch_size,
            image_filter=image_filter,
            cancel_event=cancel_event,
            attribute_prefix=attribute_prefix,
        )
