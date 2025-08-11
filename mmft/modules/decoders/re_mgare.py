import copy
import pdb
import json
import torch
from torch import nn
from torch.nn import CrossEntropyLoss
import wandb

class ConstraintLoss(torch.nn.Module):
    def __init__(self):
        super(ConstraintLoss, self).__init__()
    
    def forward(self, logits, relations):
        answer_map = {}
        for i, answer in enumerate(relations['tail']):
            answer_map[i] = [j for j, x in enumerate(relations['tail']) if x == answer and i!=j]
        
        loss = 0
        for i, logit in enumerate(logits):
            if relations['label'][i] and len(logits[answer_map[i]])!=0:
                prob_score_tp = torch.softmax(logit, dim = -1) + 1e-5
                prob_score_fp = torch.softmax(logits[answer_map[i]], dim=-1)
                log_logit = torch.log(prob_score_tp[1])
                one_minus_logits = -1*torch.log(1-prob_score_fp[:,1] + 1e-5)
                mean = torch.mean(one_minus_logits)
                loss += torch.abs(log_logit + mean)
                # if torch.isnan(loss):
                #     pdb.set_trace()
        return loss
    
class ModalConsistencyLoss(nn.Module):
    def __init__(self):
        super(ModalConsistencyLoss, self).__init__()
        self.kldloss = nn.KLDivLoss(reduction="batchmean")
        # self.celoss = nn.CrossEntropyLoss(reduction="mean")

    def forward(self, modal_tl, modal_v):
        tl = torch.softmax(modal_tl, dim=1)
        mv = torch.softmax(modal_v, dim=1)
        v = torch.log_softmax(mv, dim=1)
        loss = self.kldloss(v, tl)

        # tl = torch.argmax(modal_tl, dim=1)
        # v = torch.argmax(modal_v, dim=1)

        # loss = self.celoss(v,tl)

        return loss
             

class BiaffineAttention(torch.nn.Module):
    """Implements a biaffine attention operator for binary relation classification.

    PyTorch implementation of the biaffine attention operator from "End-to-end neural relation
    extraction using deep biaffine attention" (https://arxiv.org/abs/1812.11275) which can be used
    as a classifier for binary relation classification.

    Args:
        in_features (int): The size of the feature dimension of the inputs.
        out_features (int): The size of the feature dimension of the output.

    Shape:
        - x_1: `(N, *, in_features)` where `N` is the batch dimension and `*` means any number of
          additional dimensisons.
        - x_2: `(N, *, in_features)`, where `N` is the batch dimension and `*` means any number of
          additional dimensions.
        - Output: `(N, *, out_features)`, where `N` is the batch dimension and `*` means any number
            of additional dimensions.

    Examples:
        >>> batch_size, in_features, out_features = 32, 100, 4
        >>> biaffine_attention = BiaffineAttention(in_features, out_features)
        >>> x_1 = torch.randn(batch_size, in_features)
        >>> x_2 = torch.randn(batch_size, in_features)
        >>> output = biaffine_attention(x_1, x_2)
        >>> print(output.size())
        torch.Size([32, 4])
    """

    def __init__(self, in_features, out_features):
        super(BiaffineAttention, self).__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.bilinear = torch.nn.Bilinear(in_features, in_features, out_features, bias=False)
        self.linear = torch.nn.Linear(2 * in_features, out_features, bias=True)
        self.linear_feature = torch.nn.Linear(in_features, out_features, bias=False)

        self.reset_parameters()

    def forward(self, x_1, x_2, vis):
        modal_tl = self.bilinear(x_1, x_2) + self.linear(torch.cat((x_1, x_2), dim=-1))
        modal_v = self.linear_feature(vis)
        return  modal_tl + modal_v, modal_tl, modal_v

    def reset_parameters(self):
        self.bilinear.reset_parameters()
        self.linear.reset_parameters()
        self.linear_feature.reset_parameters()


class MGAREDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.entity_emb = nn.Embedding(3, config.hidden_size // 4, scale_grad_by_freq=True)

        projection = nn.Sequential(
            nn.Linear(config.hidden_size * 2 + config.hidden_size//2, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size // 4),
            nn.LayerNorm(config.hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
        )

        projection_feature = nn.Sequential(
            nn.Linear(2 , config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
        )

        self.ffnn_head = copy.deepcopy(projection)
        self.ffnn_tail = copy.deepcopy(projection)
        self.ffn_feature = copy.deepcopy(projection_feature)
        self.rel_classifier = BiaffineAttention(config.hidden_size // 4, 2)
        self.loss_fct = CrossEntropyLoss()
        self.loss_constraint = ConstraintLoss()
        self.loss_consistency = ModalConsistencyLoss()    

    def build_relation(self, relations, entities, region_ids, adj):
        batch_size = len(relations)
        new_relations = []
        for b in range(batch_size):
            if len(entities[b]["start"]) <= 2:
                entities[b] = {"end": [1, 1], "label": [0, 0], "start": [0, 0]}
            
            all_possible_relations = set(
                [
                    (i, j)
                    for i in range(len(entities[b]["label"]))
                    for j in range(len(entities[b]["label"]))
                    if entities[b]["label"][i] == 1 and entities[b]["label"][j] == 2 and adj[b][i][j]==1
                ]
            )
            if len(all_possible_relations) == 0:
                all_possible_relations = set([(0, 1)])
            positive_relations = set(list(zip(relations[b]["head"], relations[b]["tail"])))
            negative_relations = all_possible_relations - positive_relations
            positive_relations = set([i for i in positive_relations if i in all_possible_relations])
            reordered_relations = list(positive_relations) + list(negative_relations)
            relation_per_doc = {"head": [], "tail": [], "label": []}
            relation_per_doc["head"] = [i[0] for i in reordered_relations]
            relation_per_doc["tail"] = [i[1] for i in reordered_relations]
            relation_per_doc["label"] = [1] * len(positive_relations) + [0] * (
                len(reordered_relations) - len(positive_relations)
            )
            assert len(relation_per_doc["head"]) != 0
            new_relations.append(relation_per_doc)
        return new_relations, entities

    def get_predicted_relations(self, logits, relations, entities,):
        #one answer has only one question constraint
        pred_relations = []
        a_q_pair = {}
        for i, pred_label in enumerate(logits.argmax(-1)):
            if pred_label != 1:
                continue
            rel = {}
            prob = logits[i][pred_label]
            rel["head_id"] = relations["head"][i]
            rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
            rel["head_type"] = entities["label"][rel["head_id"]]

            rel["tail_id"] = relations["tail"][i]
            #new q_a pair with already existing ans, check prob. If new prob is less, don't append rel
            # if(rel["tail_id"] in a_q_pair):
            #     if(a_q_pair[rel["tail_id"]][0] < prob):
            #         a_q_pair[rel["tail_id"]] = (prob, rel["head_id"])
            #         #find the prev pred rel where the tail_id is the same
            #         for i in range(len(pred_relations)):
            #             if(pred_relations[i]["tail_id"] == rel["tail_id"]):
            #                 pred_relations[i]["head_id"] = rel["head_id"]
            #     else:
            #         continue
            # else:
            #     a_q_pair[rel["tail_id"]] = (prob,rel["head_id"])

            rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
            rel["tail_type"] = entities["label"][rel["tail_id"]]
            rel["type"] = 1
            pred_relations.append(rel)
        return pred_relations

    def forward(self, hidden_states, node_states, edge_states, vis_states, entities, relations, region_ids, adj):
        batch_size, max_n_words, context_dim = hidden_states.size()
        device = hidden_states.device
        #get all possible relations 
        relations, entities = self.build_relation(relations, entities, region_ids, adj)
        loss = 0
        all_pred_relations = []
        for b in range(batch_size):
            head_entities = torch.tensor(relations[b]["head"], device=device)
            tail_entities = torch.tensor(relations[b]["tail"], device=device)
            head_index = torch.tensor(relations[b]["head"], device=device)#get indices of all entity present in entities dict
            tail_index = torch.tensor(relations[b]["tail"], device=device)
            relation_labels = torch.tensor(relations[b]["label"], device=device)
            entities_start_index = torch.tensor(entities[b]["start"], device=device)
            entities_labels = torch.tensor(entities[b]["label"], device=device)
            head_label = entities_labels[head_index]
            head_label_repr = self.entity_emb(head_label)
            tail_label = entities_labels[tail_index]
            tail_label_repr = self.entity_emb(tail_label)

            head_index_residual = entities_start_index[head_index]
            tail_index_residual = entities_start_index[tail_index]

            #concat
            head_repr = torch.cat(
                (hidden_states[b][head_index_residual],node_states[b][head_index], edge_states[b][head_index, tail_index, :], head_label_repr),
                dim=-1,
            )
            tail_repr = torch.cat(
                (hidden_states[b][tail_index_residual],node_states[b][tail_index], edge_states[b][head_index, tail_index, :], tail_label_repr),
                dim=-1,
            )
            vis_repr = vis_states[b][head_index, tail_index, :]

            #concat
            # head_repr = torch.cat(
            #     (hidden_states[b][head_index_residual],node_states[b][head_index], head_label_repr),
            #     dim=-1,
            # )
            # tail_repr = torch.cat(
            #     (hidden_states[b][tail_index_residual],node_states[b][tail_index], tail_label_repr),
            #     dim=-1,
            # )

            #concat with eGAT (edge)
            # head_repr = torch.cat(
            #     (hidden_states[b][head_index_residual],edge_states[b][head_index, tail_index, :], head_label_repr),
            #     dim=-1,
            # )
            # tail_repr = torch.cat(
            #     (hidden_states[b][tail_index_residual],edge_states[b][head_index, tail_index, :], tail_label_repr),
            #     dim=-1,
            # )

            #Baseline
            # head_repr = torch.cat(
            #     (hidden_states[b][head_index_residual], head_label_repr),
            #     dim=-1,
            # )
            # tail_repr = torch.cat(
            #     (hidden_states[b][tail_index_residual], tail_label_repr),
            #     dim=-1,
            # )
            heads = self.ffnn_head(head_repr)
            tails = self.ffnn_tail(tail_repr)

            logits, modal_tl, modal_v = self.rel_classifier(heads, tails, vis_repr)
            loss1 = self.loss_fct(logits, relation_labels)
            loss += loss1
            loss2 = self.loss_constraint(logits, relations[b])
            loss += 0.02*loss2
            # loss3 = self.loss_consistency(modal_tl, modal_v)
            # loss += 0.02*loss3
            pred_relations = self.get_predicted_relations(logits, relations[b], entities[b])
            all_pred_relations.append(pred_relations)
        return loss, all_pred_relations
