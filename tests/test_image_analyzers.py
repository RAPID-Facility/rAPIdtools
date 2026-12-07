"""Tests for the API, local, and family-specific asset analyzers."""

from pathlib import Path

import pytest
from shapely.geometry import box

from rapidtools.core import ImageAsset, PhysicalAsset, PhysicalAssetCollection
from rapidtools.models.base import ModelOutput
from rapidtools.processing import image_analyzers as ia


class FakeModel:
    """Stands in for any rapidtools inference model."""

    created: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model_id = kwargs.get('model_id', 'fake-default')
        self.calls = []
        FakeModel.created.append(self)

    def run_inference(self, image_inputs, prompt, **kwargs):
        self.calls.append((list(image_inputs), prompt))
        if any('bad' in str(p) for p in image_inputs):
            return None
        return ModelOutput(text='CHS Level: 3\nJustification: roof gone')


def _collection(tmp_path: Path) -> PhysicalAssetCollection:
    col = PhysicalAssetCollection()
    for name in ('good', 'bad', 'noimage'):
        asset = PhysicalAsset(id=name, geometry=box(0, 0, 1, 1))
        if name != 'noimage':
            img = tmp_path / f'{name}.jpg'
            img.write_bytes(b'\xff\xd8\xff\xd9')
            asset.add_image_assets(ImageAsset(id=f'{name}_img', path=img))
        col.add(asset)
    return col


@pytest.fixture(autouse=True)
def _reset_fake():
    FakeModel.created.clear()


def test_parse_structured_results_json_and_lines():
    assert ia.parse_structured_results('```json\n{"a": 1}\n```') == {'a': 1}
    assert ia.parse_structured_results('{"level": "2"}') == {'level': '2'}
    assert ia.parse_structured_results('CHS Level: 3\nNote - fine\nnoise') == {
        'chs_level': '3',
        'note': 'fine',
    }
    assert ia.parse_structured_results('no structure here') == {}


@pytest.mark.parametrize(
    ('analyzer_class', 'prefix', 'default_model'),
    [
        (ia.GeminiAssetAnalyzer, 'gemini', ia.GEMINI_ANALYZER_DEFAULT_MODEL),
        (ia.ClaudeAssetAnalyzer, 'claude', ia.ANTHROPIC_DEFAULT_MODEL),
        (ia.OpenAIAssetAnalyzer, 'openai', ia.OPENAI_DEFAULT_MODEL),
        (ia.MuseSparkAssetAnalyzer, 'muse_spark', ia.MUSE_SPARK_DEFAULT_MODEL),
        (ia.QwenAssetAnalyzer, 'qwen', ia.QWEN_DEFAULT_MODEL),
    ],
)
def test_api_analyzers_share_behavior(
    monkeypatch, tmp_path, analyzer_class, prefix, default_model
):
    monkeypatch.setattr(analyzer_class, 'MODEL_CLASS', FakeModel)
    analyzer = analyzer_class(
        api_key='k', prompt='Rate it', max_workers=2, cooldown_duration=0
    )
    model = FakeModel.created[0]
    assert model.kwargs['api_key'] == 'k'
    assert model.kwargs['model_id'] == default_model
    assert model.kwargs['max_workers'] == 2

    collection = analyzer(_collection(tmp_path))
    good = collection.get('good')
    assert good.attributes[f'{prefix}_chs_level'] == '3'
    assert good.attributes[f'{prefix}_justification'] == 'roof gone'
    assert good.attributes['ai_model_used'] == default_model
    assert good.attributes['images_analyzed_count'] == 1
    # Failed and image-less assets receive nothing:
    assert collection.get('bad').attributes == {}
    assert collection.get('noimage').attributes == {}
    # Only assets with images reach the model; the failing one is retried
    # twice more by the default rate-limit policy:
    stems = [Path(c[0][0]).stem for c in model.calls]
    assert sorted(set(stems)) == ['bad', 'good']
    assert stems.count('good') == 1 and stems.count('bad') == 3


def test_api_analyzer_custom_model_and_filter(monkeypatch, tmp_path):
    monkeypatch.setattr(ia.ClaudeAssetAnalyzer, 'MODEL_CLASS', FakeModel)
    analyzer = ia.ClaudeAssetAnalyzer(
        api_key='k',
        prompt='p',
        model_id='claude-custom',
        image_filter=lambda img: 'good' not in str(img.path),
    )
    assert analyzer.model_id == 'claude-custom'
    collection = analyzer(_collection(tmp_path))
    # The filter removed the only image of 'good', so it was skipped:
    assert collection.get('good').attributes == {}


def test_llama_analyzer_sequential(monkeypatch, tmp_path):
    monkeypatch.setattr(ia, 'LlamaVisionInference', FakeModel)
    analyzer = ia.LlamaVisionAssetAnalyzer(
        prompt='Describe', model_id='meta-llama/x', load_in_4bit=False, max_tokens=99
    )
    model = FakeModel.created[0]
    assert model.kwargs == {
        'model_id': 'meta-llama/x',
        'device': 'auto',
        'load_in_4bit': False,
        'temperature': 0.4,
        'max_tokens': 99,
    }
    collection = analyzer(_collection(tmp_path))
    good = collection.get('good')
    assert good.attributes['llama_chs_level'] == '3'
    assert good.attributes['ai_model_used'] == 'meta-llama/x'
    assert collection.get('bad').attributes == {}
    assert len(model.calls) == 2


# ------------------------------------------------------------ cancellation
def test_api_analyzer_stops_when_canceled(monkeypatch, tmp_path):
    import threading

    from rapidtools.core import OperationCanceled

    stop = threading.Event()

    class CancelingModel(FakeModel):
        def run_inference(self, image_inputs, prompt, **kwargs):
            stop.set()  # cancel as soon as the first request is made
            return super().run_inference(image_inputs, prompt, **kwargs)

    monkeypatch.setattr(ia.GeminiAssetAnalyzer, 'MODEL_CLASS', CancelingModel)
    analyzer = ia.GeminiAssetAnalyzer(
        api_key='k', prompt='p', max_workers=1, cancel_event=stop
    )
    with pytest.raises(OperationCanceled):
        analyzer(_collection(tmp_path))
    assert len(CancelingModel.created[0].calls) <= 2


def test_local_analyzer_stops_between_batches(monkeypatch, tmp_path):
    import threading

    from rapidtools.core import OperationCanceled

    stop = threading.Event()

    class BatchModel(FakeModel):
        def run_inference_batch(self, batch_images, batch_prompts, **kwargs):
            stop.set()
            return [
                self.run_inference(imgs, p)
                for imgs, p in zip(batch_images, batch_prompts, strict=True)
            ]

    monkeypatch.setattr(ia, 'Gemma4Inference', BatchModel)
    analyzer = ia.Gemma4AssetAnalyzer(prompt='p', batch_size=1, cancel_event=stop)
    collection = _collection(tmp_path)
    with pytest.raises(OperationCanceled):
        analyzer(collection)
    # The first batch completed and its result was kept before stopping:
    analyzed = [a for a in collection if 'gemma4_chs_level' in a.attributes]
    assert len(analyzed) == 1
    assert len(BatchModel.created[0].calls) == 1


def test_local_analyzer_uses_batches_when_supported(monkeypatch, tmp_path):
    class BatchModel(FakeModel):
        def run_inference_batch(self, batch_images, batch_prompts, **kwargs):
            self.calls.append(('batch', len(batch_images)))
            return [
                ModelOutput(text='Level: 1') if imgs else None for imgs in batch_images
            ]

    monkeypatch.setattr(ia.HFVisionAssetAnalyzer, 'MODEL_CLASS', BatchModel)
    analyzer = ia.HFVisionAssetAnalyzer(
        prompt='p',
        model_id='Qwen/Qwen2.5-VL-3B-Instruct',
        batch_size=8,
        load_in_4bit=True,
        attribute_prefix='qwen',
    )
    model = BatchModel.created[0]
    assert model.kwargs['load_in_4bit'] is True
    assert model.kwargs['model_id'] == 'Qwen/Qwen2.5-VL-3B-Instruct'
    collection = analyzer(_collection(tmp_path))
    assert model.calls == [('batch', 2)]
    assert collection.get('good').attributes['qwen_level'] == '1'
    assert collection.get('bad').attributes['qwen_level'] == '1'


@pytest.mark.parametrize(
    ('analyzer_class', 'prefix', 'default_model', 'default_4bit'),
    [
        (
            ia.MuseGlimmerAssetAnalyzer,
            'muse_glimmer',
            ia.MUSE_GLIMMER_DEFAULT_MODEL,
            True,
        ),
        (ia.QwenVisionAssetAnalyzer, 'qwen_vl', ia.QWEN_VL_DEFAULT_MODEL, False),
    ],
)
def test_family_specific_local_analyzers(
    monkeypatch, tmp_path, analyzer_class, prefix, default_model, default_4bit
):
    class CatalogModel(FakeModel):
        DEFAULT_MODEL = default_model

    monkeypatch.setattr(analyzer_class, 'MODEL_CLASS', CatalogModel)
    analyzer = analyzer_class(prompt='p')
    model = CatalogModel.created[0]
    assert model.kwargs['model_id'] == default_model
    assert model.kwargs['load_in_4bit'] is default_4bit
    assert analyzer.ATTRIBUTE_PREFIX == prefix
    collection = analyzer(_collection(tmp_path))
    assert collection.get('good').attributes[f'{prefix}_chs_level'] == '3'
    assert collection.get('good').attributes['ai_model_used'] == default_model

    # An explicit prefix still wins:
    CatalogModel.created.clear()
    analyzer = analyzer_class(prompt='p', attribute_prefix='custom', model_id='x/y')
    assert analyzer.ATTRIBUTE_PREFIX == 'custom'
    assert CatalogModel.created[0].kwargs['model_id'] == 'x/y'


def test_hf_analyzer_falls_back_to_model_default(monkeypatch, tmp_path):
    class CatalogModel(FakeModel):
        DEFAULT_MODEL = 'org/default-vlm'

    monkeypatch.setattr(ia.HFVisionAssetAnalyzer, 'MODEL_CLASS', CatalogModel)
    ia.HFVisionAssetAnalyzer(prompt='p', model_id=None)
    assert CatalogModel.created[0].kwargs['model_id'] == 'org/default-vlm'


def test_pipeline_checks_cancel_between_steps(tmp_path):
    import threading

    from rapidtools import Pipeline
    from rapidtools.core import OperationCanceled

    stop = threading.Event()
    calls = []

    def step_one(col):
        calls.append(1)
        stop.set()
        return col

    def step_two(col):
        calls.append(2)
        return col

    pipeline = Pipeline(cancel_event=stop)
    pipeline.add_step(step_one)
    pipeline.add_step(step_two)
    with pytest.raises(OperationCanceled):
        pipeline.run(_collection(tmp_path))
    assert calls == [1]


def test_hf_vision_catalog():
    from rapidtools.models import OPEN_VLM_CATALOG, HFVisionInference

    ids = HFVisionInference.list_available_models()
    assert 'Qwen/Qwen3-VL-4B-Instruct' in ids
    assert len(ids) == len(OPEN_VLM_CATALOG) == len(set(ids))


# ------------------------------------------------------------ coverage extras
def test_api_analyzer_cooldown_reset_and_raw_fallback(monkeypatch, tmp_path):
    import time

    class RawModel(FakeModel):
        def run_inference(self, image_inputs, prompt, **kwargs):
            self.calls.append((list(image_inputs), prompt))
            return ModelOutput(text='no structure here')

    monkeypatch.setattr(ia.GeminiAssetAnalyzer, 'MODEL_CLASS', RawModel)
    analyzer = ia.GeminiAssetAnalyzer(api_key='k', prompt='p', cooldown_duration=0)
    collection = _collection(tmp_path)
    good = collection.get('good')

    # A pending global cooldown is honored and a success resets the counter:
    analyzer._consecutive_error_count = 2
    analyzer._global_cooldown_until = time.time() + 0.01
    assert analyzer._process_single_asset(good) is True
    assert analyzer._consecutive_error_count == 0
    assert good.attributes['gemini_analysis_raw'] == 'no structure here'


def test_api_analyzer_handles_empty_collection_and_thread_errors(
    monkeypatch, tmp_path, caplog
):
    from rapidtools.core import PhysicalAssetCollection

    class ExplodingModel(FakeModel):
        def run_inference(self, image_inputs, prompt, **kwargs):
            raise RuntimeError('provider down')

    monkeypatch.setattr(ia.OpenAIAssetAnalyzer, 'MODEL_CLASS', ExplodingModel)
    analyzer = ia.OpenAIAssetAnalyzer(api_key='k', prompt='p', cooldown_duration=0)
    with caplog.at_level('WARNING'):
        assert len(analyzer(PhysicalAssetCollection())) == 0
    assert 'No assets with images' in caplog.text
    with caplog.at_level('ERROR'):
        analyzer(_collection(tmp_path))
    assert 'provider down' in caplog.text
    assert 'assets failed to process' in caplog.text

    # A fully successful run logs the success path:
    monkeypatch.setattr(ia.OpenAIAssetAnalyzer, 'MODEL_CLASS', FakeModel)
    analyzer = ia.OpenAIAssetAnalyzer(api_key='k', prompt='p', cooldown_duration=0)
    collection = _collection(tmp_path)
    collection.remove('bad')
    with caplog.at_level('INFO'):
        analyzer(collection)
    assert 'All assets processed successfully' in caplog.text


def test_local_analyzer_filter_raw_fallback_and_empty(monkeypatch, tmp_path, caplog):
    from rapidtools.core import PhysicalAssetCollection

    class RawModel(FakeModel):
        def run_inference(self, image_inputs, prompt, **kwargs):
            self.calls.append((list(image_inputs), prompt))
            return ModelOutput(text='free text only')

    analyzer = ia.BaseLocalAssetAnalyzer(
        RawModel(model_id='m'),
        prompt='p',
        image_filter=lambda img: 'good' in str(img.path),
        max_images_per_asset=1,
    )
    with caplog.at_level('WARNING'):
        analyzer(PhysicalAssetCollection())
    assert 'No assets with images found to analyze. Skipping.' in caplog.text
    collection = analyzer(_collection(tmp_path))
    assert collection.get('good').attributes['vlm_analysis_raw'] == 'free text only'
    # The filter removed 'bad' image -> nothing sent, asset skipped:
    assert collection.get('bad').attributes == {}
    assert analyzer._image_paths(collection.get('bad')) == []
    prompt_file = tmp_path / 'prompt.txt'
    prompt_file.write_text('from file')
    assert (
        ia.BaseLocalAssetAnalyzer(RawModel(), prompt=prompt_file).prompt == 'from file'
    )


# ---------------------------------------------------------------- fallback
class ScriptedModel:
    """Answers each asset with the text scripted for its image name."""

    def __init__(self, model_id: str, replies: dict[str, str | None]):
        self.model_id = model_id
        self.replies = replies
        self.asked: list[str] = []

    def run_inference(self, image_inputs, prompt, **kwargs):
        name = Path(image_inputs[0]).stem
        self.asked.append(name)
        text = self.replies.get(name)
        return ModelOutput(text=text) if text else None


def _named_collection(tmp_path: Path, names) -> PhysicalAssetCollection:
    col = PhysicalAssetCollection()
    for name in names:
        asset = PhysicalAsset(id=name, geometry=box(0, 0, 1, 1))
        img = tmp_path / f'{name}.jpg'
        img.write_bytes(b'\xff\xd8\xff\xd9')
        asset.add_image_assets(ImageAsset(id=f'{name}_img', path=img))
        col.add(asset)
    return col


NO_WAIT = ia.RateLimitPolicy(cooldown_seconds=0, max_asset_retries=0)


def test_fallback_rule_reasons():
    rule = ia.FallbackRule(
        answers={'Class': ['No Data', 'Unclear']},
        expected={'class': ['Burned', 'Intact', 'No Data', 'Unclear']},
    )
    assert rule.reason(None, {'class': 'Burned', 'confidence': 'High'}) is None
    assert rule.reason(None, {'Class': 'burned ', 'Confidence': 'Very high.'}) is None
    assert rule.reason(None, None) == 'no answer'
    assert rule.reason(None, {}) == 'no answer'
    assert (
        rule.reason(None, {'class': 'Intact', 'confidence': 'Medium (glare)'})
        == 'confidence is medium (glare), below high'
    )
    assert rule.reason(None, {'class': 'NO DATA'}) == 'class is no data'
    assert rule.reason(None, {'confidence': 'high'}) == 'class is missing'
    assert (
        rule.reason(None, {'class': 'Tractor', 'confidence': 'low'})
        == 'confidence is low, below high; class is tractor, not an expected answer'
    )
    # An answer that only came back as free text has no fields to trust:
    assert rule.reason(None, {'analysis_raw': 'It looks fine.'}) == 'class is missing'
    assert ia.FallbackRule(no_answer=False).reason(None, None) is None


def test_fallback_rule_confidence_as_number_and_other_field():
    rule = ia.FallbackRule(min_confidence=0.8, confidence_field='Certainty')
    assert rule.reason(None, {'certainty': 0.9}) is None
    assert rule.reason(None, {'certainty': '85%'}) is None
    assert rule.reason(None, {'certainty': 85}) is None
    assert rule.reason(None, {'certainty': 0.5}) == 'certainty is 0.5, below 0.8'
    assert rule.reason(None, {'certainty': '40 %'}) == 'certainty is 40 %, below 0.8'
    # A word against a number (and the reverse) cannot be compared, nor can
    # an answer without the field: neither trips the rule.
    assert rule.reason(None, {'certainty': 'low'}) is None
    assert rule.reason(None, {'confidence': 0.1}) is None
    assert ia.FallbackRule().reason(None, {'confidence': 0.1}) is None
    assert (
        ia.FallbackRule(min_confidence=None).reason(None, {'confidence': 'low'}) is None
    )


def test_fallback_rule_check_and_validation():
    seen = []

    def check(asset, answer):
        seen.append((asset, answer))
        return answer.get('class') == 'Intact' and 'the survey says burned'

    rule = ia.FallbackRule(min_confidence=None, check=check)
    assert rule.reason('asset', {'class': 'Intact'}) == 'the survey says burned'
    assert rule.reason('asset', {'class': 'Burned'}) is None
    assert rule.reason('asset', None) == 'no answer'
    assert seen == [('asset', {'class': 'Intact'}), ('asset', {'class': 'Burned'})]
    assert (
        ia.FallbackRule(min_confidence=None, check=lambda a, r: True).reason(
            None, {'class': 'x'}
        )
        == 'custom check'
    )

    with pytest.raises(ValueError, match='min_confidence'):
        ia.FallbackRule(min_confidence='sure')
    with pytest.raises(ValueError, match='min_confidence'):
        ia.FallbackRule(min_confidence=True)
    with pytest.raises(TypeError, match='list of values'):
        ia.FallbackRule(answers={'class': 'No Data'})


def test_analyzer_asks_fallback_model_only_about_unsure_answers(tmp_path, caplog):
    names = ('sure', 'unsure', 'nodata', 'failed', 'lost', 'kept')
    first = ScriptedModel(
        'fast',
        {
            'sure': 'Class: Burned\nConfidence: High',
            'unsure': 'Class: Intact\nConfidence: Medium\nNote: glare',
            'nodata': 'Class: No Data\nConfidence: High',
            'failed': None,
            'lost': None,
            'kept': 'Class: Intact\nConfidence: Low',
        },
    )
    second = ScriptedModel(
        'strong',
        {
            'unsure': 'Class: Burned\nConfidence: High',
            'nodata': 'Class: No Data\nConfidence: High',
            'failed': 'Class: Intact\nConfidence: High',
            'lost': None,
            'kept': None,
        },
    )
    col = _named_collection(tmp_path, names)
    col.get('unsure').attributes.update(
        fallback_unresolved='stale', vlm_first_pass_class='stale', keep='me'
    )
    analyzer = ia.AssetAnalyzer(
        first,
        prompt='p',
        rate_limit=NO_WAIT,
        fallback_model=second,
        fallback_when=ia.FallbackRule(answers={'class': ['No Data']}),
    )
    assert analyzer.fallback_model is second
    assert analyzer.answer_attributes == []  # nothing was asked yet
    with caplog.at_level('INFO'):
        analyzer(col)
    # The fields of the answers in their order; the usual layout wins over
    # the one answer that added a note.
    assert analyzer.answer_attributes == ['vlm_class', 'vlm_confidence']

    assert sorted(first.asked) == sorted(names)
    assert sorted(second.asked) == ['failed', 'kept', 'lost', 'nodata', 'unsure']
    attrs = {name: col.get(name).attributes for name in names}

    # Sure: untouched by the fallback machinery.
    assert attrs['sure']['vlm_class'] == 'Burned'
    assert attrs['sure']['ai_model_used'] == 'fast'
    assert not {'fallback_reason', 'first_pass_model_used'} & set(attrs['sure'])

    # Unsure: the second answer replaces the first, which is kept apart.
    assert attrs['unsure']['vlm_class'] == 'Burned'
    assert attrs['unsure']['ai_model_used'] == 'strong'
    assert attrs['unsure']['fallback_reason'] == 'confidence is medium, below high'
    assert attrs['unsure']['first_pass_model_used'] == 'fast'
    assert attrs['unsure']['vlm_first_pass_class'] == 'Intact'
    assert attrs['unsure']['vlm_first_pass_note'] == 'glare'
    assert 'vlm_note' not in attrs['unsure']
    assert 'fallback_unresolved' not in attrs['unsure']
    assert attrs['unsure']['keep'] == 'me'

    # Still unsure after the second model: left for a person.
    assert attrs['nodata']['ai_model_used'] == 'strong'
    assert attrs['nodata']['fallback_reason'] == 'class is no data'
    assert attrs['nodata']['fallback_unresolved'] == 'class is no data'

    # No first answer, rescued by the second model.
    assert attrs['failed']['vlm_class'] == 'Intact'
    assert attrs['failed']['fallback_reason'] == 'no answer'
    assert attrs['failed']['first_pass_model_used'] == 'fast'
    assert not [k for k in attrs['failed'] if k.startswith('vlm_first_pass_')]

    # Neither model answered.
    assert 'vlm_class' not in attrs['lost']
    assert 'ai_model_used' not in attrs['lost']
    assert attrs['lost']['fallback_unresolved'] == 'the fallback model gave no answer'

    # The second model failed: the first answer stands.
    assert attrs['kept']['vlm_class'] == 'Intact'
    assert attrs['kept']['vlm_confidence'] == 'Low'
    assert attrs['kept']['ai_model_used'] == 'fast'
    assert attrs['kept']['fallback_reason'] == 'confidence is low, below high'
    assert attrs['kept']['fallback_unresolved'] == 'the fallback model gave no answer'
    assert not [k for k in attrs['kept'] if k.startswith('vlm_first_pass_')]

    assert '5 of 6 answers are unsure' in caplog.text
    assert 'strong answered 3 of 5 unsure assets; 3 are still unsure' in caplog.text
    assert '1 assets failed to process' in caplog.text


def test_fallback_model_is_not_asked_when_every_answer_is_sure(tmp_path, caplog):
    first = ScriptedModel('fast', {'a': 'Class: Burned\nConfidence: High'})
    second = ScriptedModel('strong', {})
    col = _named_collection(tmp_path, ['a'])
    analyzer = ia.AssetAnalyzer(first, prompt='p', fallback_model=second)
    assert analyzer.fallback_when == ia.FallbackRule()
    with caplog.at_level('INFO'):
        analyzer(col)
    assert second.asked == []
    assert 'no answer was unsure' in caplog.text
    assert 'All assets processed successfully' in caplog.text


def test_fallback_follows_later_changes_and_accepts_a_function(tmp_path):
    first = ScriptedModel('fast', {'a': 'Class: Intact', 'b': 'Class: Burned'})

    class Recorder(ScriptedModel):
        def run_inference(self, image_inputs, prompt, **kwargs):
            self.prompt = prompt
            return super().run_inference(image_inputs, prompt, **kwargs)

    second = Recorder('strong', {'a': 'Class: Burned'})
    col = _named_collection(tmp_path, ['a', 'b'])
    col.get('a').attributes['survey'] = 'burned'

    def contradicts_survey(asset, answer):
        return (
            asset.attributes.get('survey') == 'burned' and answer['class'] != 'Burned'
        )

    analyzer = ia.AssetAnalyzer(
        first, prompt='old', fallback_model=second, fallback_when=contradicts_survey
    )
    assert analyzer.fallback_when.min_confidence is None
    analyzer.prompt = 'new'
    analyzer(col)
    assert second.asked == ['a'] and second.prompt == 'new'
    assert col.get('a').attributes['fallback_reason'] == 'custom check'
    assert col.get('a').attributes['vlm_class'] == 'Burned'


def test_fallback_model_by_name_uses_the_same_provider(monkeypatch, tmp_path):
    import rapidtools.models as models

    loaded = []

    def fake_load(provider, **kwargs):
        loaded.append((provider, kwargs))
        return FakeModel(**kwargs)

    monkeypatch.setattr(models, 'load', fake_load)
    analyzer = ia.AssetAnalyzer(
        'gemini', prompt='p', api_key='k', model_id='small', fallback_model='large'
    )
    assert loaded == [
        ('gemini', {'api_key': 'k', 'model_id': 'small'}),
        ('gemini', {'api_key': 'k', 'model_id': 'large'}),
    ]
    assert analyzer.model_id == 'small'
    assert analyzer.fallback.model_id == 'large'
    assert analyzer.fallback.attribute_prefix == analyzer.attribute_prefix


def test_fallback_argument_errors():
    model = ScriptedModel('fast', {})
    with pytest.raises(ValueError, match='needs fallback_model'):
        ia.AssetAnalyzer(model, prompt='p', fallback_when=ia.FallbackRule())
    with pytest.raises(TypeError, match='provider name'):
        ia.AssetAnalyzer(model, prompt='p', fallback_model='large')
    with pytest.raises(TypeError, match='FallbackRule or a function'):
        ia.AssetAnalyzer(model, prompt='p', fallback_model=model, fallback_when='low')
