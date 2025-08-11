from collections import OrderedDict

from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

from transformers.models.auto.auto_factory import (
    _BaseAutoModelClass,
    _LazyAutoMapping,
    auto_class_update,
)

import transformers.models.layoutlmv2 as llmv2

from .models.mm_model import (
    LayoutLMv2ForRelationExtractionWithMGAT,
    LayoutLMv2ForRelationExtraction,
)


MODEL_FOR_RELATION_EXTRACTION_MAPPING_NAMES = OrderedDict(
    [
        # ("layoutlmv2", "LayoutLMv2ForRelationExtractionWithMGCN"),
        ("layoutlmv2", "LayoutLMv2ForRelationExtractionWithMGAT"),
        # ("layoutlmv2", "LayoutLMv2ForRelationExtraction"),
    ]
)

MODEL_FOR_RELATION_EXTRACTION_MAPPING = _LazyAutoMapping(
    CONFIG_MAPPING_NAMES, MODEL_FOR_RELATION_EXTRACTION_MAPPING_NAMES
)

class AutoModelForRelationExtraction(_BaseAutoModelClass):
    _model_mapping = MODEL_FOR_RELATION_EXTRACTION_MAPPING

AutoModelForRelationExtraction = auto_class_update(
    AutoModelForRelationExtraction,
    head_doc="relation extraction"
)

llmv2.LayoutLMv2ForRelationExtractionWithMGAT = LayoutLMv2ForRelationExtractionWithMGAT
# llmv2.LayoutLMv2ForRelationExtraction = LayoutLMv2ForRelationExtraction