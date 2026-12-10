import sys
from pathlib import Path

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from experiments.fintabnet.dataset import post_process_string
from neurosymbolic_ocr.evaluation.runners import neurosymbolic_OCR_inference
from experiments.fintabnet.constraints import TabularFormulaConstraint
from experiments.fintabnet.dataset import pdf_to_image, custom_scanned_effect_image, load_cleaned_fintabnet_data, get_cropped_cell_image_and_text, get_multiple_cropped_cell_images_and_text, visualize_html, visualize_multiple_cells

import torch
import numpy as np

# Fine-tuning imports
from torchmetrics.text import CharErrorRate
import pytorch_lightning as pl
import torch.nn.functional as F
import json
from transformers import get_cosine_schedule_with_warmup


##### Definitions for fine-tuning lighting Module #####


def compute_candidate_logprobs(
    model,
    processor,
    tokenizer,
    cropped_images,
    candidate_strings,
    max_length: int,
    ignore_index: int = -100,
    length_normalize: bool = False,
    device = 'cpu'
) -> torch.Tensor:
    """
    Differentiable: returns (B,) log P(candidate_strings[b] | cropped_images[b]) under teacher forcing.

    Don't use labels as input to the model, as there is a quirk in the processor.tokenizer that adds BOS to the front
    of the labels automatically, and this messes things up?

    Instead, use decoder_input_ids constructed manually below.
    """
    pixel_values = processor(images=cropped_images, return_tensors="pt", padding=True).pixel_values.to(device)
    labels = processor.tokenizer(candidate_strings, padding="max_length", max_length=max_length, return_tensors="pt").input_ids.to(device)
    labels[labels == processor.tokenizer.pad_token_id] = -100
    decoder_input_ids = labels.clone()
    decoder_input_ids[decoder_input_ids == -100] = processor.tokenizer.pad_token_id

    # forward
    outputs = model(pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
    logits = outputs.logits  # (B, T, V)

    # targets are the NEXT tokens
    target_ids = decoder_input_ids[:, 1:]     # (B, T-1)
    logits = logits[:, :-1, :]                # align (B, T-1, V)

    log_probs = F.log_softmax(logits, dim=-1) # (B, T-1, V)
    token_logp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # (B, T-1)

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is not None:
        mask = target_ids.ne(pad_token_id)
        token_logp = token_logp * mask.to(token_logp.dtype)

    return token_logp.sum(dim=1)  # (B,)


class LitTrOCR(pl.LightningModule):
    def __init__(
        self,
        model,
        processor,
        tokenizer,

        # Fine-tuning hyperparameters
        lr: float = 1e-5,
        max_length: int = 16,
        micro_batch_size: int = 2,
        max_epochs: int = 5,
        train_steps_per_epoch: int = 1000,  # set after you know loader length (see below)
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.05,
        report_val_loss: bool = False,

        # OCR specific parameters
        is_satisfiable = None, 
        post_process_string = lambda x: x, 
        k = 10, 
        max_iterations = None, 
        max_time = 1, 
        heuristic = "GeometricMean", 
        device = 'cpu', 
        expand_type = "left-to-right"
    ):
        super().__init__()
        self.automatic_optimization = False
        self.save_hyperparameters()
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer

        # --- special IDs ---
        tok = self.processor.tokenizer
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        self.model.config.decoder_start_token_id = tok.bos_token_id
        self.model.config.eos_token_id = tok.eos_token_id
        self.model.config.pad_token_id = tok.pad_token_id

        gc = self.model.generation_config
        gc.decoder_start_token_id = model.config.decoder_start_token_id
        gc.pad_token_id = model.config.pad_token_id
        gc.eos_token_id = model.config.eos_token_id

        # --- fine-tuning hyperparameters ---
        self.lr = lr
        self.max_length = max_length
        self.micro_batch_size = micro_batch_size
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.max_epochs_pl = max_epochs
        self.train_steps_per_epoch = train_steps_per_epoch
        self.report_val_loss = report_val_loss

        # --- OCR specific parameters ---
        self.is_satisfiable = is_satisfiable
        self.post_process_string = post_process_string
        self.k = k
        self.max_iterations = max_iterations
        self.max_time = max_time
        self.heuristic = heuristic
        self.expand_type = expand_type

       # --- metrics state ---
        self.eval_preds = {"val": [], "test": []}
        self.eval_labels = {"val": [], "test": []}
        self.cer_metric = CharErrorRate()

    def forward(self, pixel_values, labels=None, decoder_input_ids=None):
        return self.model(pixel_values=pixel_values, labels=labels, decoder_input_ids=decoder_input_ids)

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        opt.zero_grad(set_to_none=True)
        sch = self.lr_schedulers()            # ✅ step scheduler manually
        loss_sum = 0.0      # python float for logging
        used_examples = 0

        for item in batch:
            table, image = item
            numerical_range = table['indices_numerical_content']
            constraints = []
            constrained_cell_indices = set()
            orientation = table["constraints"][0]["orientation"]    # Construct constraints, assume all constraints have the same orientation as the first constraint
            for constraint_dict in table["constraints"]:
                if constraint_dict["orientation"] == orientation:       # Assume that all constraints have identical orientation
                    constraints.append(TabularFormulaConstraint(constraint_dict['type'], constraint_dict['orientation'], constraint_dict['arguments'], constraint_dict['result']))
                    constrained_cell_indices.update(constraint_dict['arguments'] + [constraint_dict['result']])
            constrained_cell_indices = sorted(constrained_cell_indices)
            if len(constrained_cell_indices) > 8:
                continue        # skip very long sequences for memory reasons
            if orientation == 'COLUMN':
                numerical_range = list(zip(*numerical_range))

            for cell_indices in numerical_range:
                cropped_images, _ = get_multiple_cropped_cell_images_and_text(table, image, cell_indices)
                with torch.no_grad():
                    neurosymbolic_string_annotations, defaults_to_neural_results = neurosymbolic_OCR_inference(cropped_images, constraints, self.model, self.processor, self.tokenizer, self.is_satisfiable, self.post_process_string, self.k, self.max_iterations, self.max_time, self.heuristic, self.device, self.expand_type)
                
                if defaults_to_neural_results:
                    continue    # no usable annotations were found
                neurosymbolic_string_annotations = [neurosymbolic_string_annotations[idx] for idx in constrained_cell_indices]
                cropped_images = [cropped_images[idx] for idx in constrained_cell_indices]
                log_prob_sum = 0.0
                used_examples += 1

                # Use micro-batching for memory efficiency, this avoids out of memory errors
                for j in range(0, len(constrained_cell_indices), self.micro_batch_size):
                    cropped_images_micro_batch = cropped_images[j:j+self.micro_batch_size]
                    neurosymbolic_string_annotations_micro_batch = neurosymbolic_string_annotations[j:j+self.micro_batch_size]
                    sequences_log_probs = compute_candidate_logprobs(self.model, self.processor, self.tokenizer, cropped_images_micro_batch, neurosymbolic_string_annotations_micro_batch, self.max_length, ignore_index=-100, length_normalize=False, device=self.device)   
                    log_prob_sum += sequences_log_probs.sum()

                # backprop now
                bce_loss = -1.0 * log_prob_sum
                self.manual_backward(bce_loss)
                loss_sum += float(bce_loss.detach())

        if used_examples > 0:
            # Divide the summed gradients for multiple examples by number of examples
            inv = 1.0 / used_examples
            for group in opt.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad.mul_(inv)

            self.clip_gradients(opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
        else:
            # IMPORTANT: keep grads as None so AdamW/SGD/etc. do *nothing*
            # (this is already true if you used zero_grad(set_to_none=True) and did no backward)
            pass

        opt.step()
        sch.step()

        mean_loss = (loss_sum / used_examples) if used_examples else 0.0
        self.log("train_loss", mean_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=len(batch))

        # Lightning still expects a loss tensor; return a detached dummy
        return torch.tensor(mean_loss, device=self.device)
    
    # Shared evaluation methods
    def _reset_epoch_storage(self, stage: str):
        self.eval_preds[stage] = []
        self.eval_labels[stage] = []

    @torch.no_grad()
    def _shared_eval_step(self, batch, stage: str):
        """Common code for validation_step and test_step."""
        loss_sum = 0.0      # python float for logging
        used_examples = 0

        for item in batch:
            table, image = item
            numerical_range = table['indices_numerical_content']
            constraints = []
            constrained_cell_indices = set()
            orientation = table["constraints"][0]["orientation"]    # Construct constraints, assume all constraints have the same orientation as the first constraint
            for constraint_dict in table["constraints"]:
                if constraint_dict["orientation"] == orientation:       # Assume that all constraints have identical orientation
                    constraints.append(TabularFormulaConstraint(constraint_dict['type'], constraint_dict['orientation'], constraint_dict['arguments'], constraint_dict['result']))
                    constrained_cell_indices.update(constraint_dict['arguments'] + [constraint_dict['result']])
            constrained_cell_indices = sorted(constrained_cell_indices)
            if orientation == 'COLUMN':
                numerical_range = list(zip(*numerical_range))
            
            for cell_indices in numerical_range:
                # 1) Generate predictions to measure number accuracy / CER
                cropped_images, ground_truth_strings = get_multiple_cropped_cell_images_and_text(table, image, cell_indices)
                ground_truth_strings = [self.post_process_string(s) for s in ground_truth_strings]
                pixel_values = self.processor(images=cropped_images, return_tensors="pt", padding=True).pixel_values.to(self.device)
                pred_ids = self.model.generate(pixel_values=pixel_values) # use default generation config
                preds_text = self.processor.batch_decode(pred_ids, skip_special_tokens=True)
                preds_text = [self.post_process_string(s) for s in preds_text]
                self.eval_preds[stage].extend(preds_text)
                self.eval_labels[stage].extend(ground_truth_strings)

                # 2) Measure BCELoss using neurosymbolic annotations
                if not self.report_val_loss:
                    continue
                with torch.no_grad():
                    neurosymbolic_string_annotations, defaults_to_neural_results = neurosymbolic_OCR_inference(cropped_images, constraints, self.model, self.processor, self.tokenizer, self.is_satisfiable, self.post_process_string, self.k, self.max_iterations, self.max_time, self.heuristic, self.device, self.expand_type)
                if defaults_to_neural_results:
                    continue    # no usable annotations were found
                used_examples += 1
                neurosymbolic_string_annotations = [neurosymbolic_string_annotations[idx] for idx in constrained_cell_indices]
                cropped_images = [cropped_images[idx] for idx in constrained_cell_indices]
                sequences_log_probs = compute_candidate_logprobs(self.model, self.processor, self.tokenizer, cropped_images, neurosymbolic_string_annotations, self.max_length, ignore_index=-100, length_normalize=False, device=self.device)   
                bce_loss = -1.0 * sequences_log_probs.sum()
                loss_sum += float(bce_loss)

        if self.report_val_loss:
            mean_loss = (loss_sum / used_examples) if used_examples else 0.0
            self.log(f"{stage}_loss", mean_loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(batch))

    def _shared_epoch_end(self, stage: str):
        """Common code for on_validation_epoch_end and on_test_epoch_end."""
        preds = self.eval_preds[stage]
        labels = self.eval_labels[stage]
        if not preds:
            return

        cer_value = self.cer_metric(preds, labels)
        matches = [p == l for p, l in zip(preds, labels)]
        acc = float(np.mean(matches)) if matches else 0.0
        nb_images = len(preds)

        self.log(f"{stage}_cer", cer_value, prog_bar=True, on_epoch=True, sync_dist=False)
        self.log(f"{stage}_acc", acc, prog_bar=True, on_epoch=True, sync_dist=False)
        self.log(f"{stage}_nb_images", nb_images, prog_bar=False, on_epoch=True, sync_dist=False)

    # Validation methods
    def on_validation_epoch_start(self):
        self._reset_epoch_storage("val")

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        self._shared_eval_step(batch, stage="val")

    def on_validation_epoch_end(self):
        self._shared_epoch_end(stage="val")

    # Test methods
    def on_test_epoch_start(self):
        self._reset_epoch_storage("test")

    def test_step(self, batch, batch_idx):
        self._shared_eval_step(batch, stage="test")

    def on_test_epoch_end(self):
        self._shared_epoch_end(stage="test")

    # Optimizer and scheduler
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        # Total training steps for scheduler
        total_steps = self.train_steps_per_epoch * self.max_epochs_pl
        warmup_steps = max(1, int(self.warmup_ratio * total_steps))

        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


class JsonMetricsLogger(pl.Callback):
    def __init__(self, save_path: str | Path):
        super().__init__()
        self.save_path = Path(save_path)
        self.data = {"val": [], "test": []}

    def _collect_stage(self, stage: str, trainer: pl.Trainer):
        metrics = trainer.callback_metrics
        entry = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
        }

        prefix = f"{stage}_"
        for name, value in metrics.items():
            if not name.startswith(prefix):
                continue
            v = value
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().item()
            entry[name] = v

        if len(entry) > 2:
            self.data[stage].append(entry)

    def _save(self):
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        with self.save_path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    # called after each full validation loop during fit AND standalone validate()
    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if trainer.sanity_checking:
            return  # skip sanity validation
        self._collect_stage("val", trainer)
        self._save()

    # called after each full test loop
    def on_test_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        self._collect_stage("test", trainer)
        self._save()


