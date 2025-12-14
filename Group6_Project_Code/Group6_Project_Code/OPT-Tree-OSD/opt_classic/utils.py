import copy
import random
from typing import List, Tuple
import time
import torch

from transformers.generation.logits_process import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)


def timer(func):
    def wrapper(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        result = func(*args, **kwargs)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(f'{func.__name__} took {elapsed} seconds')
        return result

    return wrapper


def prepare_logits_processor(
    temperature: float = 0.0,
    repetition_penalty: float = 0.0,
    top_p: float = 0.0,
    top_k: int = 0,
) -> LogitsProcessorList:
    processor_list = LogitsProcessorList()
    if temperature > 1e-5:
        if temperature >= 1e-5 and temperature != 1.0:
            processor_list.append(TemperatureLogitsWarper(temperature))
        if repetition_penalty > 1.0:
            processor_list.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))
        if 1e-8 <= top_p < 1.0:
            processor_list.append(TopPLogitsWarper(top_p))
        if top_k > 0:
            processor_list.append(TopKLogitsWarper(top_k))
    return processor_list


def reset_past_key_values(passed_key_values: List[torch.Tensor]) -> List[torch.Tensor]:
    for i in range(len(passed_key_values)):
        for j in range(2):
            passed_key_values[i][j].current_length.fill_(0)
    return passed_key_values


def tree_decoding(
    model,
    draft_input_ids,
    past_key_values,
    draft_position_ids,
    tree_attention_mask,
):
    outputs, tree_logits, hidden_state = model(
        draft_input_ids,
        tree_attention_mask=tree_attention_mask,
        output_orig=True,
        past_key_values=past_key_values,
        position_ids=draft_position_ids,
        init=False,
    )

    return tree_logits, hidden_state, outputs


def verify(
    input_ids,
    logits,
    draft,
    position_ids,
    tree_attention_mask,
    past_key_values_data,
    current_length_data,
    parent,
    model,
    nodes,
    threshold,
    max_depth,
    logits_processor,
    osd_trainer=None,
    hidden_states=None,
    prompt_len=None,
):
    original_logits = None
    if logits is not None:
        original_logits = logits.clone()
        if torch.isnan(original_logits).any() or torch.isinf(original_logits).any():
            print(f"[OSD] ⚠️  Warning: original_logits contains NaN or inf!")
            original_logits = None
    
    if logits_processor is None:
        next = torch.argmax(logits, dim=-1)
    else:
        logits = logits_processor(None, logits)
        probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]
        next = torch.multinomial(probabilities, 1).view(1, -1)
    next = next.to(draft.device)

    parent = torch.where(
        parent == torch.arange(parent.size(0), device=parent.device),
        -1,
        parent,
    )
    parent = torch.cat(
        [torch.tensor([0], device=parent.device), parent + 1],
        dim=-1,
    ).to(draft.device)

    correct = torch.where(
        draft[0] != next[0][parent],
        torch.zeros(draft.size(1), device=draft.device),
        torch.ones(draft.size(1), device=draft.device),
    )
    correct[0] = 1
    last_sum = torch.sum(correct)
    while True:
        correct = torch.where(correct[parent] == 0, 0, correct)
        cur_sum = torch.sum(correct)
        if cur_sum == last_sum:
            break
        last_sum = cur_sum

    id = torch.argmax(correct * position_ids)
    best_candidate = []
    best_candidate_id = []
    max_id = id

    parent[0] = -1
    while id != -1:
        best_candidate.append(draft[0][id].item())
        best_candidate_id.append(id)
        id = parent[id].item()

    best_candidate.reverse()
    best_candidate_id.reverse()
    next_token = next[0][max_id].unsqueeze(0).unsqueeze(0)
    accept_length = len(best_candidate) - 1

    if osd_trainer is not None:
        current_input = input_ids.clone()
        input_seq_len = current_input.shape[1]

        if max_id < len(draft[0]) and correct[max_id] == 1:
            if max_id < len(position_ids):
                position_in_input = position_ids[max_id].item()
            else:
                position_in_input = input_seq_len - 1
            
            full_sequence = torch.cat([
                current_input,
                torch.tensor(best_candidate, device=current_input.device).unsqueeze(0)
            ], dim=1)
            
            position_in_sequence = full_sequence.shape[1] - 1
            wrong_token_ids = [position_in_sequence]
            
            osd_trainer.add_error_sample(token_ids=full_sequence, wrong_token_ids=wrong_token_ids)

    start = current_length_data[0].item() - draft.size(1)
    select_indices = torch.tensor(best_candidate_id, device=input_ids.device) + start

    for data in past_key_values_data:
        tgt = data[..., select_indices.to(data.device), :]
        dst = data[..., start: start + tgt.shape[-2], :]
        dst.copy_(tgt, non_blocking=True)

    current_length_data.fill_(start + tgt.shape[-2])

    input_ids = torch.cat(
        [input_ids, torch.tensor(best_candidate, device=input_ids.device).unsqueeze(0)],
        dim=-1,
    )

    next_draft, next_position_ids, next_tree_attention_mask, parent = model.draft(
        torch.cat((input_ids, next_token.to(input_ids.device)), dim=1),
        nodes,
        threshold,
        max_depth,
    )

    next_draft = torch.cat([next_token, next_draft], dim=-1)
    next_position_ids = torch.cat(
        [torch.tensor([next_position_ids[0] - 1], device=next_position_ids.device), next_position_ids],
        dim=-1,
    )

    next_tree_attention_mask = torch.cat(
        [
            torch.zeros(
                1,
                next_tree_attention_mask.size(1),
                dtype=next_tree_attention_mask.dtype,
                device=next_tree_attention_mask.device,
            ),
            next_tree_attention_mask,
        ],
        dim=0,
    )
    next_tree_attention_mask = torch.cat(
        [
            torch.ones(
                next_tree_attention_mask.size(0),
                1,
                dtype=next_tree_attention_mask.dtype,
                device=next_tree_attention_mask.device,
            ),
            next_tree_attention_mask,
        ],
        dim=1,
    )

    return (
        input_ids,
        best_candidate,
        accept_length,
        next_draft,
        next_position_ids,
        next_tree_attention_mask,
        parent,
    )
