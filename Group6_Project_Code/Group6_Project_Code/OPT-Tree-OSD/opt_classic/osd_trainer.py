
import os
import torch
import torch.nn as nn
from typing import List, Dict, Optional
from collections import deque
import threading

from transformers.utils import ModelOutput


class OSDBuffer:

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.buffer = []
        self.lock = threading.Lock()

    def add(self, token_ids: torch.Tensor, wrong_token_ids: List[int]):
        with self.lock:
            if token_ids.dim() == 2:
                token_ids = token_ids.squeeze(0)
            self.buffer.append((token_ids.clone().detach(), wrong_token_ids.copy()))
            if len(self.buffer) > self.max_size:
                self.buffer.pop(0)

    def get_all(self) -> List[tuple]:
        with self.lock:
            return [(token_ids.clone(), wrong_token_ids.copy()) for token_ids, wrong_token_ids in self.buffer]

    def clear(self):
        with self.lock:
            self.buffer.clear()

    def size(self) -> int:
        with self.lock:
            return len(self.buffer)


class OSDTrainer:

    def __init__(
        self,
        draft_model: nn.Module,
        target_model: Optional[nn.Module] = None,
        learning_rate: float = 1e-5,
        batch_size: int = 8,
        max_buffer_size: int = 1000,
        train_steps_per_update: int = 10,
        device: Optional[torch.device] = None,
    ):
        self.draft_model = draft_model
        self.target_model = target_model
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.train_steps_per_update = train_steps_per_update
        self.device = device or next(draft_model.parameters()).device

        for param in self.draft_model.parameters():
            param.requires_grad = True

        self.buffer = OSDBuffer(max_size=max_buffer_size)

        trainable_params = [p for p in self.draft_model.parameters() if p.requires_grad]
        if len(trainable_params) == 0:
            raise RuntimeError("[OSD] No trainable parameters found in draft_model!")
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=learning_rate,
            weight_decay=0.01,
        )

        use_soft_loss_env = os.environ.get('USE_HARD_LABELS', '0') == '0'
        self.use_soft_loss = getattr(self, 'use_soft_loss', use_soft_loss_env)
        self.criterion = nn.CrossEntropyLoss()
        
        if not self.use_soft_loss:
            print("[OSD] ⚠️  Using hard labels only (soft cross-entropy disabled)")

        self.total_updates = 0
        self.total_samples = 0
    
    def soft_cross_entropy(self, predicts, targets, padding_mask):
        predict_log_prob = torch.nn.functional.log_softmax(predicts, dim=-1)
        targets_prob = torch.nn.functional.softmax(targets, dim=-1)
        entropy = -targets_prob * predict_log_prob
        
        if entropy.dim() == 3:
            expand_mask = padding_mask.unsqueeze(-1).expand_as(entropy)
        else:
            expand_mask = padding_mask.unsqueeze(-1).expand_as(entropy)
        
        entropy.masked_fill_(expand_mask, 0)
        
        error_count = (~padding_mask).sum()
        if error_count == 0:
            return torch.tensor(0.0, device=entropy.device, dtype=entropy.dtype)
        
        mean_entropy = entropy.sum() / error_count
        
        return mean_entropy

    def add_error_sample(
        self,
        token_ids: torch.Tensor,
        wrong_token_ids: List[int],
    ):
        self.buffer.add(token_ids, wrong_token_ids)
        self.total_samples += 1

    def step(self, force_train: bool = False, online_update_interval: int = None) -> Dict:
        buffer_size = self.buffer.size()

        if online_update_interval is not None:
            if buffer_size < online_update_interval:
                return {
                    "trained": False,
                    "buffer_size": buffer_size,
                    "loss": None,
                }
        elif not force_train:
            return {
                "trained": False,
                "buffer_size": buffer_size,
                "loss": None,
            }

        if self.target_model is None:
            print(f"[OSD] ⚠️  target_model is None! Cannot perform soft cross-entropy training.")
            return {
                "trained": False,
                "buffer_size": buffer_size,
                "loss": None,
            }

        all_samples = self.buffer.get_all()
        
        if len(all_samples) == 0:
            print(f"[OSD] ⚠️  Buffer is empty! No samples to train.")
            return {
                "trained": False,
                "buffer_size": buffer_size,
                "loss": None,
            }

        print(f"[OSD] 🔄 Training with {len(all_samples)} samples from buffer (buffer_size={buffer_size})")
        
        self.draft_model.train()
        if hasattr(self.target_model, 'eval'):
            self.target_model.eval()
        
        for param in self.draft_model.parameters():
            if not param.requires_grad:
                param.requires_grad = True
                print(f"[OSD] ⚠️  Re-enabled gradient for a parameter (was disabled)")
        
        has_corrupted_before_training = False
        for name, param in self.draft_model.named_parameters():
            if torch.isnan(param).any() or torch.isinf(param).any():
                has_corrupted_before_training = True
                break
        
        if has_corrupted_before_training:
            print(f"[OSD] ❌ Model parameters are already corrupted before training!")
            print(f"[OSD]    ⚠️  Cannot proceed with training. Model needs to be reloaded.")
            
            if len(all_samples) > 0:
                print(f"[OSD] 📊 Attempting to compute error position losses before exit...")
                try:
                    sample = all_samples[0]
                    token_ids = sample['token_ids']
                    wrong_token_ids = sample['wrong_token_ids']
                    
                    if len(wrong_token_ids) > 0:
                        batch_sequences = [token_ids]
                        batch_wrong_token_ids_list = [wrong_token_ids]
                        
                        max_len = max(seq.shape[1] for seq in batch_sequences)
                        
                        padded_sequences = []
                        for seq in batch_sequences:
                            pad_length = max_len - seq.shape[1]
                            if pad_length > 0:
                                padded_seq = torch.cat([
                                    seq,
                                    torch.zeros(1, pad_length, dtype=seq.dtype, device=seq.device)
                                ], dim=1)
                            else:
                                padded_seq = seq
                            padded_sequences.append(padded_seq)
                        
                        batch_input_ids = torch.cat(padded_sequences, dim=0)
                        
                        with torch.no_grad():
                            target_outputs = self.target_model(batch_input_ids)
                            target_logits_all = target_outputs.logits
                            
                            draft_outputs = self.draft_model(batch_input_ids)
                            draft_logits_all = draft_outputs.logits
                            
                            B, L = draft_logits_all.shape[0], draft_logits_all.shape[1]
                            padding_mask = torch.ones(B, L, dtype=torch.bool, device=draft_logits_all.device)
                            
                            error_position_losses = []
                            for batch_idx, wrong_token_ids in enumerate(batch_wrong_token_ids_list):
                                for error_pos in wrong_token_ids[:10]:
                                    if error_pos > 0 and error_pos <= L:
                                        logits_idx = error_pos - 1
                                        padding_mask[batch_idx, logits_idx] = False
                                        
                                        draft_logits_pos = draft_logits_all[batch_idx, logits_idx, :]
                                        target_logits_pos = target_logits_all[batch_idx, logits_idx, :]
                                        
                                        try:
                                            predict_log_prob = torch.nn.functional.log_softmax(draft_logits_pos.float(), dim=-1)
                                            target_prob = torch.nn.functional.softmax(target_logits_pos.float(), dim=-1)
                                            entropy = -target_prob * predict_log_prob
                                            pos_loss = entropy.sum()
                                            error_position_losses.append((batch_idx, error_pos, pos_loss.item()))
                                        except:
                                            pass
                            
                            num_to_show = min(10, len(error_position_losses))
                            if num_to_show > 0:
                                print(f"[OSD] 📊 Top {num_to_show} error position losses (before exit):")
                                for i, (batch_idx, error_pos, pos_loss_val) in enumerate(error_position_losses[:num_to_show]):
                                    print(f"[OSD]    [{i+1}] Batch {batch_idx}, Position {error_pos}, Loss: {pos_loss_val:.6f}")
                            else:
                                print(f"[OSD] ⚠️  Could not compute error position losses (model too corrupted)")
                except Exception as e:
                    print(f"[OSD] ⚠️  Failed to compute error position losses: {e}")
            
            print(f"[OSD]    💡 Solution: Restart the program to reload the model from checkpoint.")
            print(f"[OSD] 🛑 Stopping program due to model corruption.")
            import sys
            sys.exit(1)

        total_loss = 0.0
        trained = False
        num_batches_processed = 0
        
        record_param_change = False
        first_param = None
        param_before = None
        
        for batch_start in range(0, len(all_samples), self.batch_size):
            batch_samples = all_samples[batch_start:batch_start + self.batch_size]
            print(f"[OSD] 📦 Processing batch {batch_start // self.batch_size + 1}/{(len(all_samples) + self.batch_size - 1) // self.batch_size} ({len(batch_samples)} samples)")

            batch_sequences = []
            batch_wrong_token_ids_list = []

            for token_ids, wrong_token_ids in batch_samples:
                if len(wrong_token_ids) == 0:
                    continue
                batch_sequences.append(token_ids)
                batch_wrong_token_ids_list.append(wrong_token_ids)

            if len(batch_sequences) == 0:
                print(f"[OSD] ⚠️  No samples with error positions in this batch! Skipping.")
                continue

            max_len = max(seq.shape[0] for seq in batch_sequences)
            padded_sequences = []
            for seq in batch_sequences:
                pad_len = max_len - seq.shape[0]
                if pad_len > 0:
                    pad_token_id = 0
                    padding = torch.full(
                        (pad_len,),
                        pad_token_id,
                        dtype=seq.dtype,
                        device=seq.device,
                    )
                    seq = torch.cat([seq, padding], dim=0)
                padded_sequences.append(seq)

            batch_sequences = torch.stack(padded_sequences).to(self.device)
            
            with torch.set_grad_enabled(True):
                with torch.no_grad():
                    try:
                        target_outputs = self.target_model.model(
                            input_ids=batch_sequences,
                            return_kv=False,
                            is_draft=False,
                        )
                    except Exception as e:
                        try:
                            target_outputs = self.target_model.model(
                                input_ids=batch_sequences,
                                return_dict=True,
                                use_cache=False,
                            )
                        except Exception as e2:
                            print(f"[OSD] ⚠️  Target model forward failed: {e2}")
                            continue
                    
                    if isinstance(target_outputs, (tuple, list)):
                        target_hidden = target_outputs[0]
                    elif isinstance(target_outputs, ModelOutput):
                        target_hidden = target_outputs.last_hidden_state if hasattr(target_outputs, 'last_hidden_state') else target_outputs.logits
                    else:
                        target_hidden = target_outputs
                    
                    if isinstance(target_hidden, (tuple, list)):
                        target_hidden = target_hidden[0]
                    
                    if hasattr(self.target_model, "lm_head") and target_hidden.dim() == 3:
                        target_logits_all = self.target_model.lm_head(target_hidden)
                    elif target_hidden.dim() == 3:
                        target_logits_all = target_hidden
                    else:
                        print(f"[OSD] ⚠️  Unexpected target_hidden shape: {target_hidden.shape}")
                        continue
                    
                    target_logits_all = torch.clamp(target_logits_all.float(), min=-50, max=50)

                self.optimizer.zero_grad()
                
                if self.total_updates == 0:
                    sample_param = next(self.draft_model.parameters())
                    if not sample_param.requires_grad:
                        raise RuntimeError(
                            f"[OSD] ❌ Model parameters do not require grad! "
                            f"This usually means the model is in inference_mode. "
                            f"Please check if @torch.inference_mode() is applied to the parent function."
                        )
                
                has_nan_params = False
                corrupted_params = []
                for name, param in self.draft_model.named_parameters():
                    if torch.isnan(param).any() or torch.isinf(param).any():
                        nan_count = torch.isnan(param).sum().item()
                        inf_count = torch.isinf(param).sum().item()
                        corrupted_params.append((name, nan_count, inf_count))
                        has_nan_params = True
                
                if has_nan_params:
                    print(f"[OSD] ❌ Model parameters are corrupted! Found {len(corrupted_params)} corrupted parameters.")
                    for name, nan_count, inf_count in corrupted_params[:5]:
                        print(f"[OSD]    - '{name}': NaN={nan_count}, Inf={inf_count}")
                    if len(corrupted_params) > 5:
                        print(f"[OSD]    ... and {len(corrupted_params) - 5} more")
                    print(f"[OSD]    This usually happens due to gradient explosion.")
                    print(f"[OSD]    ⚠️  Model is corrupted and cannot be used for training.")
                    print(f"[OSD]    🛑 Stopping training immediately. Model needs to be reloaded.")
                    break

                try:
                    draft_outputs = self.draft_model.model(
                        input_ids=batch_sequences,
                        return_kv=False,
                        is_draft=True,
                    )
                except Exception as e:
                    try:
                        draft_outputs = self.draft_model.model(
                            input_ids=batch_sequences,
                            return_dict=True,
                            use_cache=False,
                        )
                    except Exception as e2:
                        print(f"[OSD] ⚠️  Draft model forward failed: {e2}")
                        return {
                            "trained": False,
                            "buffer_size": buffer_size,
                            "loss": None,
                        }
                
                if isinstance(draft_outputs, (tuple, list)):
                    draft_hidden = draft_outputs[0]
                elif isinstance(draft_outputs, ModelOutput):
                    draft_hidden = draft_outputs.last_hidden_state if hasattr(draft_outputs, 'last_hidden_state') else draft_outputs.logits
                else:
                    draft_hidden = draft_outputs
                
                if isinstance(draft_hidden, (tuple, list)):
                    draft_hidden = draft_hidden[0]
                
                if hasattr(self.draft_model, "lm_head") and draft_hidden.dim() == 3:
                    draft_logits_all = self.draft_model.lm_head(draft_hidden)
                elif draft_hidden.dim() == 3:
                    draft_logits_all = draft_hidden
                else:
                    print(f"[OSD] ⚠️  Unexpected draft_hidden shape: {draft_hidden.shape}")
                    continue
                
                if torch.isnan(draft_logits_all).any() or torch.isinf(draft_logits_all).any():
                    print(f"[OSD] ⚠️  Warning: draft_logits contains NaN or inf! Skipping this batch.")
                    continue
                
                draft_logits_all = torch.clamp(draft_logits_all.float(), min=-50, max=50)
                target_logits_all = torch.clamp(target_logits_all.float(), min=-50, max=50)
                
                B, L = draft_logits_all.shape[0], draft_logits_all.shape[1]
                padding_mask = torch.ones(B, L, dtype=torch.bool, device=draft_logits_all.device)
                
                error_positions_info = []
                
                for batch_idx, wrong_token_ids in enumerate(batch_wrong_token_ids_list):
                    for error_pos in wrong_token_ids:
                        if error_pos > 0 and error_pos <= L:
                            logits_idx = error_pos - 1
                            padding_mask[batch_idx, logits_idx] = False
                            error_positions_info.append((batch_idx, error_pos, logits_idx))
                
                if padding_mask.all():
                    print(f"[OSD] ⚠️  No error positions found in this batch! Skipping.")
                    continue
                
                error_position_losses = []
                for batch_idx, error_pos, logits_idx in error_positions_info:
                    draft_logits_pos = draft_logits_all[batch_idx, logits_idx, :]
                    target_logits_pos = target_logits_all[batch_idx, logits_idx, :]
                    
                    predict_log_prob = torch.nn.functional.log_softmax(draft_logits_pos.float(), dim=-1)
                    target_prob = torch.nn.functional.softmax(target_logits_pos.float(), dim=-1)
                    entropy = -target_prob * predict_log_prob
                    pos_loss = entropy.sum()
                    error_position_losses.append((batch_idx, error_pos, pos_loss.item()))
                
                num_to_show = min(10, len(error_position_losses))
                if num_to_show > 0:
                    print(f"[OSD] 📊 Top {num_to_show} error position losses:")
                    for i, (batch_idx, error_pos, pos_loss_val) in enumerate(error_position_losses[:num_to_show]):
                        print(f"[OSD]    [{i+1}] Batch {batch_idx}, Position {error_pos}, Loss: {pos_loss_val:.6f}")
                
                try:
                    loss = self.soft_cross_entropy(
                        predicts=draft_logits_all,
                        targets=target_logits_all,
                        padding_mask=padding_mask,
                    )
                    error_count = (~padding_mask).sum().item()
                except Exception as e:
                    print(f"[OSD] ⚠️  Error computing soft_cross_entropy: {e}")
                    continue
                
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"[OSD] ❌ Error: Final loss is still NaN or inf after all checks! Skipping this batch.")
                    continue

                loss = loss.float()
                
                if error_count > 0:
                    loss = loss / error_count
                    print(f"[OSD] 📊 Scaled loss by error_count: {error_count}")
                
                loss_value = loss.item()
                print(f"[OSD] 📈 Overall loss: {loss_value:.6f} (error_count={error_count}, after scaling)")
                
                if loss_value > 100.0:
                    print(f"[OSD] ⚠️  Loss too large ({loss_value:.2f}). Skipping backward pass to prevent gradient explosion.")
                    continue
                
                loss.backward()

                has_nan_grads = False
                for name, param in self.draft_model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            nan_count = torch.isnan(param.grad).sum().item()
                            inf_count = torch.isinf(param.grad).sum().item()
                            print(f"[OSD] ⚠️  Gradient for '{name}' contains NaN/Inf! NaN: {nan_count}, Inf: {inf_count}")
                            has_nan_grads = True
                            param.grad = torch.where(
                                torch.isnan(param.grad) | torch.isinf(param.grad),
                                torch.zeros_like(param.grad),
                                param.grad
                            )

                total_norm = 0.0
                max_param_grad_norm = 0.0
                max_param_name = None
                for name, p in self.draft_model.named_parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2).item()
                        total_norm += param_norm ** 2
                        if param_norm > max_param_grad_norm:
                            max_param_grad_norm = param_norm
                            max_param_name = name
                total_norm = total_norm ** (1. / 2)
                
                print(f"[OSD] 📊 Gradient stats: total_norm={total_norm:.2f}, max_param_norm={max_param_grad_norm:.2f} ({max_param_name})")
                
                if total_norm > 50:
                    print(f"[OSD] ⚠️  Gradient norm too large ({total_norm:.2f}). Skipping this batch to prevent model corruption.")
                    self.optimizer.zero_grad()
                    continue
                
                if max_param_grad_norm > 10:
                    print(f"[OSD] ⚠️  Single parameter gradient too large ({max_param_name}: {max_param_grad_norm:.2f}). Skipping this batch.")
                    self.optimizer.zero_grad()
                    continue
                
                for name, param in self.draft_model.named_parameters():
                    if param.grad is not None:
                        param_grad_norm = param.grad.data.norm(2).item()
                        if param_grad_norm > 10:
                            param.grad.data.clamp_(-10, 10)
                            new_norm = param.grad.data.norm(2).item()
                            print(f"[OSD] ⚠️  Clipped individual parameter '{name}' gradient from {param_grad_norm:.2f} to {new_norm:.2f}")
                
                if max_param_grad_norm > 10:
                    max_clip_norm = 0.01
                    print(f"[OSD] ⚠️  Very large single param gradient ({max_param_grad_norm:.2f}). Using very strict clipping (max_norm={max_clip_norm}).")
                elif max_param_grad_norm > 5:
                    max_clip_norm = 0.02
                    print(f"[OSD] ⚠️  Large single param gradient ({max_param_grad_norm:.2f}). Using strict clipping (max_norm={max_clip_norm}).")
                elif total_norm > 10:
                    max_clip_norm = 0.05
                    print(f"[OSD] ⚠️  Large gradient norm ({total_norm:.2f}). Using very strict clipping (max_norm={max_clip_norm}).")
                elif total_norm > 5:
                    max_clip_norm = 0.2
                    print(f"[OSD] ⚠️  Moderate gradient norm ({total_norm:.2f}). Using strict clipping (max_norm={max_clip_norm}).")
                else:
                    max_clip_norm = 0.5
                
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.draft_model.parameters(), max_norm=max_clip_norm
                )
                
                total_norm_after = 0.0
                for p in self.draft_model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm_after += param_norm.item() ** 2
                total_norm_after = total_norm_after ** (1. / 2)
                
                if torch.isnan(torch.tensor(total_norm_after)) or torch.isinf(torch.tensor(total_norm_after)):
                    print(f"[OSD] ⚠️  Gradient norm is NaN/Inf after clipping. Skipping this batch.")
                    self.optimizer.zero_grad()
                    continue
                
                print(f"[OSD] 📊 Gradient norm after clipping: {total_norm_after:.2f} (target: {max_clip_norm:.2f})")
                
                if total_norm_after > max_clip_norm * 1.2:
                    print(f"[OSD] ⚠️  Gradient norm after clipping ({total_norm_after:.2f}) still too large (threshold: {max_clip_norm * 1.2:.2f}). Skipping this batch.")
                    self.optimizer.zero_grad()
                    continue
                
                grad_norm = total_norm_after

                has_corrupted_before_update = False
                for name, param in self.draft_model.named_parameters():
                    if torch.isnan(param).any() or torch.isinf(param).any():
                        has_corrupted_before_update = True
                        break
                
                if has_corrupted_before_update:
                    print(f"[OSD] ❌ Model parameters already corrupted before update!")
                    print(f"[OSD] 🛑 Stopping program due to model corruption before gradient update.")
                    import sys
                    sys.exit(1)
                
                self.optimizer.step()
                
                has_corrupted_after_update = False
                corrupted_params_after = []
                for name, param in self.draft_model.named_parameters():
                    if torch.isnan(param).any() or torch.isinf(param).any():
                        nan_count = torch.isnan(param).sum().item()
                        inf_count = torch.isinf(param).sum().item()
                        corrupted_params_after.append((name, nan_count, inf_count))
                        has_corrupted_after_update = True
                
                if has_corrupted_after_update:
                    print(f"[OSD] ❌ Model parameters corrupted after update! Found {len(corrupted_params_after)} corrupted parameters.")
                    for name, nan_count, inf_count in corrupted_params_after[:3]:
                        print(f"[OSD]    - '{name}': NaN={nan_count}, Inf={inf_count}")
                    if len(corrupted_params_after) > 3:
                        print(f"[OSD]    ... and {len(corrupted_params_after) - 3} more")
                    print(f"[OSD]    ⚠️  This batch caused model corruption. Model is now unusable.")
                    print(f"[OSD]    💡 You need to restart training (model will be reloaded from scratch).")
                    print(f"[OSD] 🛑 Stopping program due to model corruption after gradient update.")
                    import sys
                    sys.exit(1)

                total_loss += loss.item()
                trained = True
                num_batches_processed += 1
                
                torch.cuda.empty_cache()

                record_param_change = False
                if record_param_change and num_batches_processed == 1 and first_param is not None:
                    param_after = first_param.data.clone()
                    param_diff = (param_after - param_before).abs().max().item()

                    print(f"[OSD] ✅ Gradient update confirmed:")
                    print(f"      - Grad norm: {grad_norm:.6f}")
                    print(f"      - Loss: {loss.item():.6f}")
                    print(f"      - Max parameter change: {param_diff:.6f}")
                    print(
                        f"      - Model in train mode: {self.draft_model.training}"
                    )

                    has_grad = any(
                        p.grad is not None and p.grad.abs().max() > 0
                        for p in self.draft_model.parameters()
                    )
                    print(f"      - Has gradients: {has_grad}")

                    if param_diff > 1e-8:
                        print(
                            f"      ✅ Model parameters successfully updated!"
                        )
                    else:
                        print(
                            f"      ⚠️  Warning: Parameter change is very small, may need to check learning rate"
                        )


        self.draft_model.eval()

        self.buffer.clear()
        print(f"[OSD] 🧹 Cleared buffer after training ({buffer_size} samples)")

        avg_loss = total_loss / num_batches_processed if num_batches_processed > 0 else 0.0
        self.total_updates += 1

        if not trained:
            print(
                f"[OSD] ⚠️  Training failed! This usually means model forward failed or all samples had invalid positions."
            )

        return {
            "trained": trained,
            "buffer_size": 0,
            "loss": avg_loss,
            "total_updates": self.total_updates,
        }

    def get_stats(self) -> Dict:
        return {
            "buffer_size": self.buffer.size(),
            "total_samples": self.total_samples,
            "total_updates": self.total_updates,
        }

    def get_buffer_samples(self, max_samples: int = 10) -> List[Dict]:
        with self.buffer.lock:
            samples = list(self.buffer.buffer)[-max_samples:]
            return samples.copy()
