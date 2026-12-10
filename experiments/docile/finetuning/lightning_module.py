import json
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torchmetrics.text import CharErrorRate
from transformers import get_cosine_schedule_with_warmup

from experiments.docile.inference_single_date.constraints import parse_date_text
from neurosymbolic_ocr.evaluation.runners import neurosymbolic_OCR_inference


def dates_match(generated, ground_truth):
    generated_date = parse_date_text(generated)
    ground_truth_date = parse_date_text(ground_truth)
    return generated_date is not None and generated_date == ground_truth_date


def normalize_for_cer(text):
    return str(text).lower()


def compute_candidate_logprobs(
    model,
    processor,
    cropped_images,
    candidate_strings,
    max_length,
    device,
) -> torch.Tensor:
    pixel_values = processor(images=cropped_images, return_tensors="pt", padding=True).pixel_values.to(device)
    labels = processor.tokenizer(
        candidate_strings,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)

    decoder_input_ids = labels.clone()
    outputs = model(pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
    logits = outputs.logits[:, :-1, :]
    target_ids = decoder_input_ids[:, 1:]

    log_probs = F.log_softmax(logits, dim=-1)
    token_logp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is not None:
        mask = target_ids.ne(pad_token_id)
        token_logp = token_logp * mask.to(token_logp.dtype)

    return token_logp.sum(dim=1)


class LitTrOCR(pl.LightningModule):
    def __init__(
        self,
        model,
        processor,
        tokenizer,
        lr=5e-6,
        max_length=32,
        max_epochs=5,
        train_steps_per_epoch=1000,
        weight_decay=0.01,
        warmup_ratio=0.05,
        consistency_checker=None,
        k=20,
        max_iterations=None,
        max_time=1.0,
        heuristic="GeometricMean",
        device="cpu",
        expand_type="best-child-first",
    ):
        super().__init__()
        self.automatic_optimization = False
        self.save_hyperparameters(ignore=["model", "processor", "tokenizer", "consistency_checker"])
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.consistency_checker = consistency_checker
        self.ocr_device = torch.device(device)

        tok = self.processor.tokenizer
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        self.model.config.decoder_start_token_id = tok.bos_token_id
        self.model.config.eos_token_id = tok.eos_token_id
        self.model.config.pad_token_id = tok.pad_token_id

        gc = self.model.generation_config
        gc.decoder_start_token_id = self.model.config.decoder_start_token_id
        gc.pad_token_id = self.model.config.pad_token_id
        gc.eos_token_id = self.model.config.eos_token_id

        self.lr = lr
        self.max_length = max_length
        self.max_epochs_pl = max_epochs
        self.train_steps_per_epoch = train_steps_per_epoch
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio

        self.k = k
        self.max_iterations = max_iterations
        self.max_time = max_time
        self.heuristic = heuristic
        self.expand_type = expand_type

        self.eval_preds = {"val": [], "test": []}
        self.eval_labels = {"val": [], "test": []}
        self.cer_metric = CharErrorRate()
        self.reset_pseudolabel_stats()

    def reset_pseudolabel_stats(self):
        self.pseudolabel_attempted = 0
        self.pseudolabel_used = 0
        self.pseudolabel_defaulted = 0

    def pseudolabel_stats(self, reset=False):
        stats = {
            "pseudolabel_attempted": self.pseudolabel_attempted,
            "pseudolabel_used": self.pseudolabel_used,
            "pseudolabel_defaulted": self.pseudolabel_defaulted,
            "pseudolabel_default_rate": (
                self.pseudolabel_defaulted / self.pseudolabel_attempted
                if self.pseudolabel_attempted
                else 0.0
            ),
        }
        if reset:
            self.reset_pseudolabel_stats()
        return stats

    def forward(self, pixel_values, labels=None, decoder_input_ids=None):
        return self.model(pixel_values=pixel_values, labels=labels, decoder_input_ids=decoder_input_ids)

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        opt.zero_grad(set_to_none=True)
        sch = self.lr_schedulers()

        used_crops = []
        used_labels = []
        for item in batch:
            self.pseudolabel_attempted += 1
            with torch.no_grad():
                labels, defaulted = neurosymbolic_OCR_inference(
                    [item["crop"]],
                    [],
                    self.model,
                    self.processor,
                    self.tokenizer,
                    self.consistency_checker,
                    lambda x: x,
                    self.k,
                    max_iterations=self.max_iterations,
                    max_time=self.max_time,
                    heuristic=self.heuristic,
                    device=self.ocr_device,
                    expand_type=self.expand_type,
                )

            if defaulted or not labels or labels[0] == "empty":
                self.pseudolabel_defaulted += 1
                continue

            used_crops.append(item["crop"])
            used_labels.append(labels[0])
            self.pseudolabel_used += 1

        loss_sum = 0.0
        self.model.train()
        if used_crops:
            log_probs = compute_candidate_logprobs(
                self.model,
                self.processor,
                used_crops,
                used_labels,
                self.max_length,
                self.ocr_device,
            )
            loss = -log_probs.sum() / len(batch)
            self.manual_backward(loss)
            loss_sum = float(loss.detach())

            self.clip_gradients(opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm")

        opt.step()
        sch.step()

        self.log("train_loss", loss_sum, prog_bar=True, on_step=True, on_epoch=True, batch_size=len(batch))
        self.log(
            "train_pseudolabel_used",
            len(used_crops),
            prog_bar=False,
            on_step=True,
            on_epoch=True,
            batch_size=len(batch),
        )
        return torch.tensor(loss_sum, device=self.ocr_device)

    def _labels_to_tensor(self, labels):
        labels = self.processor.tokenizer(
            labels,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.ocr_device)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return labels

    def _reset_epoch_storage(self, stage):
        self.eval_preds[stage] = []
        self.eval_labels[stage] = []

    @torch.no_grad()
    def _shared_eval_step(self, batch, stage):
        crops = [item["crop"] for item in batch]
        labels_text = [item["ground_truth"] for item in batch]

        pixel_values = self.processor(images=crops, return_tensors="pt", padding=True).pixel_values.to(self.ocr_device)
        labels = self._labels_to_tensor(labels_text)
        out = self.model(pixel_values=pixel_values, labels=labels)
        self.log(f"{stage}_loss", out.loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(batch))

        pred_ids = self.model.generate(pixel_values=pixel_values)
        preds_text = self.processor.batch_decode(pred_ids, skip_special_tokens=True)

        self.eval_preds[stage].extend(preds_text)
        self.eval_labels[stage].extend(labels_text)

    def _shared_epoch_end(self, stage):
        preds = self.eval_preds[stage]
        labels = self.eval_labels[stage]
        if not preds:
            return

        cer_preds = [normalize_for_cer(pred) for pred in preds]
        cer_labels = [normalize_for_cer(label) for label in labels]
        cer_value = self.cer_metric(cer_preds, cer_labels)
        exact_acc = float(np.mean([pred == label for pred, label in zip(preds, labels)]))
        date_acc = float(np.mean([dates_match(pred, label) for pred, label in zip(preds, labels)]))

        self.log(f"{stage}_cer", cer_value, prog_bar=True, on_epoch=True, sync_dist=False)
        self.log(f"{stage}_exact_acc", exact_acc, prog_bar=True, on_epoch=True, sync_dist=False)
        self.log(f"{stage}_date_acc", date_acc, prog_bar=True, on_epoch=True, sync_dist=False)
        self.log(f"{stage}_nb_images", len(preds), prog_bar=False, on_epoch=True, sync_dist=False)

    def on_validation_epoch_start(self):
        self._reset_epoch_storage("val")

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        self._shared_eval_step(batch, "val")

    def on_validation_epoch_end(self):
        self._shared_epoch_end("val")

    def on_test_epoch_start(self):
        self._reset_epoch_storage("test")

    def test_step(self, batch, batch_idx):
        self._shared_eval_step(batch, "test")

    def on_test_epoch_end(self):
        self._shared_epoch_end("test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        total_steps = max(1, self.train_steps_per_epoch * self.max_epochs_pl)
        warmup_steps = max(1, int(self.warmup_ratio * total_steps))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


class JsonMetricsLogger(pl.Callback):
    def __init__(self, save_path):
        super().__init__()
        self.save_path = Path(save_path)
        self.data = {"val": [], "test": []}

    def _collect_stage(self, stage, trainer, pl_module):
        metrics = trainer.callback_metrics
        entry = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
        }

        prefix = f"{stage}_"
        for name, value in metrics.items():
            if not name.startswith(prefix):
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().item()
            entry[name] = value

        if stage == "val":
            pseudolabel_stats = pl_module.pseudolabel_stats(reset=True)
            entry.update(pseudolabel_stats)
            if trainer.logger is not None:
                trainer.logger.log_metrics(
                    {f"val_{name}": value for name, value in pseudolabel_stats.items()},
                    step=trainer.global_step,
                )

        if len(entry) > 2:
            self.data[stage].append(entry)
            self._save()

    def _save(self):
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        self.save_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self._collect_stage("val", trainer, pl_module)

    def on_test_end(self, trainer, pl_module):
        self._collect_stage("test", trainer, pl_module)
