import torch.nn as nn
import torch.nn.functional as F
# from transformers.models.layoutlmv2 import (
#     LayoutLMv2PreTrainedModel,
#     LayoutLMv2Model,
# )
from transformers import AutoModel

from ..models.layoutlmv2 import(
    LayoutLMv2PreTrainedModel,
    LayoutLMv2Model
)

#layoutlmv2出来后，直接的RE解码
from ..modules.decoders.re import REDecoder

#re2的模型
from ..modules.eGAT.egat import GAT
from ..modules.decoders.re_gat import GREDecoder

#我们的mgare模型
from ..modules.mgare.mgat_model import MGAT
from ..modules.decoders.re_mgare import MGAREDecoder

#改进的mmgcn模型
from ..modules.mmgcn.mgcn_model import MGCN
from ..modules.decoders.re_mmgcn import MGCNDecoder

#re的输出格式
from ..utils import ReOutput


#layoutlmv2出来后，直接的RE解码
class LayoutLMv2ForRelationExtraction(LayoutLMv2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.layoutlmv2 = LayoutLMv2Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.extractor = REDecoder(config)
        self.init_weights()

    def forward(
        self,
        input_ids,
        bbox,
        labels=None,
        image=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        entities=None,
        relations=None,
        region_ids=None
    ):
        outputs = self.layoutlmv2(
            input_ids=input_ids,
            bbox=bbox,
            image=image,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )

        seq_length = input_ids.size(1)
        sequence_output, image_output = outputs[0][:, :seq_length], outputs[0][:, seq_length:]
        sequence_output = self.dropout(sequence_output)
        # loss, pred_relations = self.extractor(sequence_output, entities, relations, region_ids)
        loss, pred_relations = self.extractor(sequence_output, entities, relations)

        return ReOutput(
            loss=loss,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )


#我们的mgare关系抽取
class LayoutLMv2ForRelationExtractionWithMGAT(LayoutLMv2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.layoutlmv2 = LayoutLMv2Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.extractor = MGAREDecoder(config)
        #############################################################
        self.mgat = MGAT(nfeat=768, lfeat=32, ifeat=192, batch_size= 2, graph_size=256, nhid=768, dropout=0.6, alpha=0.2, nheads=8)
        #############################################################
        self.init_weights()

    def forward(
        self,
        input_ids,
        bbox,
        labels=None,
        image=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        entities=None,
        relations=None,
        region_ids=None,
        rawimg=None
    ):
        outputs = self.layoutlmv2(
            input_ids=input_ids,
            bbox=bbox,
            image=image,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )

        seq_length = input_ids.size(1)
        sequence_output, image_output = outputs[0][:, :seq_length], outputs[0][:, seq_length:]
        sequence_output = self.dropout(sequence_output)
        node_output, edge_output, vis_output, adj =  self.mgat(sequence_output, region_ids, entities, rawimg)
        loss, pred_relations = self.extractor(sequence_output, node_output, edge_output, vis_output, entities, relations, region_ids, adj)
        

        return ReOutput(
            loss=loss,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )

#改进的mmgcn关系抽取
class LayoutLMv2ForRelationExtractionWithMGCN(LayoutLMv2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.layoutlmv2 = LayoutLMv2Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.extractor = MGCNDecoder(config)
        #############################################################
        self.mgat = MGCN(nfeat=768, lfeat=32, batch_size= 2, graph_size=256, nhid=768, dropout=0.6, alpha=0.2, nheads=8)
        #############################################################
        self.init_weights()        


    def forward(
        self,
        input_ids,
        bbox,
        labels=None,
        image=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        entities=None,
        relations=None,
        region_ids=None
    ):
        outputs = self.layoutlmv2(
            input_ids=input_ids,
            bbox=bbox,
            image=image,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )

        seq_length = input_ids.size(1)
        sequence_output, image_output = outputs[0][:, :seq_length], outputs[0][:, seq_length:]
        sequence_output = self.dropout(sequence_output)
        node_output, edge_output, vis_output =  self.mgat(sequence_output, region_ids, entities, image)
        loss, pred_relations = self.extractor(sequence_output, node_output, edge_output, vis_output, entities, relations, region_ids)
        

        return ReOutput(
            loss=loss,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )