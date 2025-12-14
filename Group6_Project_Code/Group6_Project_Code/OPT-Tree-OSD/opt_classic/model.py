import copy
import json
import time

import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig,AutoConfig
from .modeling_llama_kv import LlamaForCausalLM as KVLlamaForCausalLM
from .utils import *
from .kv_cache import initialize_past_key_values
from transformers import AutoTokenizer
import os
from huggingface_hub import hf_hub_download
from .configs import EConfig

from .tree import Tree
from .osd_trainer import OSDTrainer


class SPModel(nn.Module):

    def __init__(
            self,
            base_model,
            base_model_name_or_path,
            draft_model,
            enable_osd: bool = False,
            osd_learning_rate: float = 1e-5,
            osd_batch_size: int = 8,
            osd_max_buffer_size: int = 1000,
            osd_train_steps_per_update: int = 10,
    ):

        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.hidden_size = base_model.lm_head.weight.shape[-1]
        self.vocab_size = base_model.lm_head.weight.shape[0]
        self.base_model_name_or_path = base_model_name_or_path
        import time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.base_model_name_or_path, 
                    use_fast=True,
                    trust_remote_code=False
                )
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Warning: Tokenizer load attempt {attempt + 1} failed: {e}")
                    print("Retrying in 2 seconds...")
                    time.sleep(2)
                else:
                    print(f"Warning: Failed to load fast tokenizer after {max_retries} attempts, trying slow tokenizer")
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        self.base_model_name_or_path, 
                        use_fast=False
                    )
        self.draft_model = draft_model
        self.draft_stable_kv=None
        
        self.enable_osd = enable_osd
        self.osd_trainer = None
        if enable_osd:
            device = next(draft_model.parameters()).device
            self.osd_trainer = OSDTrainer(
                draft_model=draft_model,
                target_model=base_model,
                learning_rate=osd_learning_rate,
                batch_size=osd_batch_size,
                max_buffer_size=osd_max_buffer_size,
                train_steps_per_update=osd_train_steps_per_update,
                device=device,
            )
            print(f"OSD enabled: learning_rate={osd_learning_rate}, batch_size={osd_batch_size}, buffer_size={osd_max_buffer_size}")


    def get_tokenizer(self):
        return self.tokenizer

    @classmethod
    def from_pretrained(
            cls,
            Type="LLaMA",
            base_model_path=None,
            draft_model_path=None,
            enable_osd: bool = False,
            osd_learning_rate: float = 1e-5,
            osd_batch_size: int = 8,
            osd_max_buffer_size: int = 1000,
            osd_train_steps_per_update: int = 10,
            **kwargs,
    ):
        base_model = KVLlamaForCausalLM.from_pretrained(
            base_model_path, **kwargs
        )
        draft_model = KVLlamaForCausalLM.from_pretrained(
            draft_model_path, **kwargs
        )

        model = cls(
            base_model,
            base_model_path,
            draft_model,
            enable_osd=enable_osd,
            osd_learning_rate=osd_learning_rate,
            osd_batch_size=osd_batch_size,
            osd_max_buffer_size=osd_max_buffer_size,
            osd_train_steps_per_update=osd_train_steps_per_update,
        )

        return model

    def forward(
            self,
            input_ids=None,
            attention_mask=None,
            tree_attention_mask=None,
            labels=None,
            past_key_values=None,
            output_orig=False,
            position_ids=None,
            init=True,
            nodes=None,
            threshold=None,
            max_depth=None,
            logits_processor=None
    ):

        with torch.inference_mode():
            outputs = self.base_model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tree_attention_mask=tree_attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

            if output_orig:
                orig = self.base_model.lm_head(outputs[0])
            hidden_states = outputs[0].clone()
        if init:
            if logits_processor is not None:
                logits = orig[:, -1]
                logits = logits_processor(None, logits)
                probabilities = torch.nn.functional.softmax(logits, dim=1)
                token = torch.multinomial(probabilities, 1)
            else:
                token = torch.argmax(orig[:, -1])
                token = token[None, None]
            input_ids = torch.cat((input_ids, token.to(input_ids.device)), dim=1)

            input_ids, position_ids, tree_attention_mask,parent=self.draft(input_ids,nodes,threshold,max_depth)

            return input_ids,position_ids,tree_attention_mask,token,parent
        else:

            return outputs, orig, hidden_states

    def process_tree_mask(self, tree_attention_mask, init_len):
        attention_mask=torch.full((tree_attention_mask.size(0), init_len), 0, device=tree_attention_mask.device)
        tree_mask = torch.where(tree_attention_mask == 0, torch.finfo(torch.float32).min, 0)
        attention_mask=torch.cat([attention_mask,tree_mask],dim=-1)
        attention_mask = attention_mask[None, None, :, :]
        return attention_mask

    @torch.no_grad()
    def draft(self,input_ids,nodes,threshold,max_depth,print_time=False):
        len_posi = input_ids.shape[1]-1

        if print_time:
            torch.cuda.synchronize()
            s = time.time()

        if hasattr(self, "draft_stable_kv") and self.draft_stable_kv is not None:
            kv_len = self.draft_stable_kv[0][0].shape[2]
            draft_outputs = self.draft_model.model(
                input_ids=input_ids[:, kv_len:].to(self.draft_model.model.embed_tokens.weight.device),
                past_key_values=self.draft_stable_kv,
                return_kv=True,
                is_draft=True
            )
        else:
            draft_outputs = self.draft_model.model(
                input_ids=input_ids.to(self.draft_model.model.embed_tokens.weight.device),
                return_kv=True,
                is_draft=True
            )

        self.draft_stable_kv=draft_outputs[1]
        past_key_values=self.draft_stable_kv

        init_len = past_key_values[0][0].size(2)

        last_hidden=draft_outputs[0][:,-1]
        last_headout = self.draft_model.lm_head(last_hidden)

        tree = Tree(nodes, last_hidden.device, threshold, max_depth)

        logits = last_headout.unsqueeze(0)
        end = False
        step = 0
        while not end:
            if print_time:
                torch.cuda.synchronize()
                ss = time.time()

            tree_output = tree.update(
                torch.softmax(logits.to(last_hidden.device), dim=-1, dtype=torch.float32))

            if print_time:
                torch.cuda.synchronize()
                ue = time.time()
                print("tree update time", ue - ss)

            input_ids = tree_output["input_ids"].unsqueeze(0)
            position_ids = tree_output["position_ids"] + len_posi

            if tree_output["is_final"]:
                break
            tree_attention_mask_with_kv=self.process_tree_mask(tree_output["attention_mask"],init_len)
            if print_time:
                torch.cuda.synchronize()
                ds = time.time()

            draft_outputs = self.draft_model.model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                tree_attention_mask=tree_attention_mask_with_kv,
                return_kv=True,
                is_draft=True
            )
            if print_time:
                torch.cuda.synchronize()
                de = time.time()
                print("draft forwar time", de - ds)

            past_key_values=draft_outputs[1]
            last_hidden = draft_outputs[0]
            last_headout = self.draft_model.lm_head(last_hidden)
            logits = last_headout
            if print_time:
                torch.cuda.synchronize()
                es = time.time()
                print("draft step time",es-ss)
            step += 1

        if print_time:
            torch.cuda.synchronize()
            e = time.time()
            print("total draft time",e-s)

        return input_ids, position_ids, tree_output["attention_mask"],tree_output["parent_last"]




    @torch.no_grad()
    def spgenerate(
            self,
            input_ids,
            temperature=0.0,
            top_p=0.0,
            top_k=0.0,
            max_new_tokens=512,
            max_length=2048,
            nodes=50,
            threshold=0.5,
            max_depth=10,
            print_time=False,

    ):
        if temperature > 1e-5:
            logits_processor = prepare_logits_processor(temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            logits_processor = None


        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        input_ids = input_ids.clone()
        self.draft_stable_kv=None

        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data
            current_length_data = self.current_length_data
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.base_model)
            self.past_key_values = past_key_values
            self.past_key_values_data = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        draft_input_ids,draft_position_ids,tree_attention_mask,last_token,parent = self(
            input_ids=input_ids, past_key_values=past_key_values,  output_orig=True, nodes=nodes, threshold=threshold, max_depth=max_depth, logits_processor=logits_processor
        )

        draft_input_ids=torch.cat([last_token.to(draft_input_ids.device),draft_input_ids],dim=-1)
        draft_position_ids=torch.cat([torch.tensor([draft_position_ids[0]-1],device=draft_position_ids.device), draft_position_ids],dim=-1)
        tree_attention_mask=torch.cat([torch.zeros(1,tree_attention_mask.size(1),dtype=tree_attention_mask.dtype,device=tree_attention_mask.device),tree_attention_mask],dim=0)
        tree_attention_mask = torch.cat([torch.ones(tree_attention_mask.size(0), 1,dtype=tree_attention_mask.dtype,device=tree_attention_mask.device), tree_attention_mask],
                                        dim=1)

        new_token = 0

        for idx in range(max_length):
            if print_time:
                print(idx)
                torch.cuda.synchronize()
                s = time.time()

            assert past_key_values[0][0].shape[2]==draft_position_ids[0]



            logits, hidden_state_new, outputs = tree_decoding(
                self,
                draft_input_ids,
                past_key_values,
                draft_position_ids,
                tree_attention_mask
            )

            osd_trainer = getattr(self, 'osd_trainer', None)
            
            input_ids,best_candidate,accept_length,draft_input_ids,draft_position_ids,tree_attention_mask,parent=verify(input_ids,
                                                                      logits,
                                                                      draft_input_ids,
                                                                      draft_position_ids,
                                                                      tree_attention_mask,
                                                                      past_key_values_data,
                                                                      current_length_data,
                                                                      parent,
                                                                      self,
                                                                      nodes,
                                                                      threshold,
                                                                      max_depth,
                                                                      logits_processor,
                                                                      osd_trainer=osd_trainer,
                                                                      hidden_states=hidden_state_new)

            new_token+=accept_length+1
            
            if osd_trainer is not None:
                should_train = (idx % 10 == 0) or (idx == max_length - 1)
                if should_train:
                    with torch.enable_grad():
                        train_stats = osd_trainer.step(force_train=(idx == max_length - 1))
                    if train_stats.get("trained", False) and print_time:
                        print(f"[OSD] Step {idx}: trained {train_stats['num_batches']} batches, loss={train_stats['loss']:.4f}")
            
            if print_time:
                torch.cuda.synchronize()
                e = time.time()
                print("total step time:",e-s)

            if self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
                break
            if new_token > max_new_tokens:
                break
            if input_ids.shape[1] > max_length:
                break
        
        if osd_trainer is not None:
            with torch.enable_grad():
                final_stats = osd_trainer.step(force_train=True)
            if final_stats.get("trained", False):
                print(f"[OSD] Final training: {final_stats['num_batches']} batches, loss={final_stats['loss']:.4f}")
        
        print("total steps:",idx)
        print('new_token:',new_token)
        return input_ids
