import sys
from pathlib import Path

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from experiments.fintabnet.dataset import post_process_string

import torch
import numpy as np

# Fine-tuning imports
from torchmetrics.text import CharErrorRate
import pytorch_lightning as pl
import json
from transformers import get_cosine_schedule_with_warmup


##### Definitions for fine-tuning lighting Module #####


class LitTrOCR(pl.LightningModule):
    def __init__(
        self,
        model,
        processor,
        lr: float = 5e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.05,
        max_epochs: int = 5,
        train_steps_per_epoch: int = 1000,  # set after you know loader length (see below)
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = model
        self.processor = processor

        # Special IDs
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

        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.max_epochs_pl = max_epochs
        self.train_steps_per_epoch = train_steps_per_epoch

        # --- metrics state ---
        self.eval_preds = {"val": [], "test": []}
        self.eval_labels = {"val": [], "test": []}
        self.cer_metric = CharErrorRate()

    # Training methods
    def forward(self, pixel_values, labels=None, decoder_input_ids=None):
        return self.model(pixel_values=pixel_values, labels=labels, decoder_input_ids=decoder_input_ids)

    def training_step(self, batch, batch_idx):
        """
        Specifying both labels and decoder_input_ids is necessary because TrOCR shifts labels to the left internally?

        Example code to verify loss computation:
            from torch.nn import CrossEntropyLoss

            output = model(
                pixel_values=pixel_values,
                decoder_input_ids=torch.tensor([[0, 1629]]).to(device),
                labels=torch.tensor([[0, 1629]]).to(device)
            )
            print("output loss: ", output.loss)

            loss_check = CrossEntropyLoss()(output.logits.view(-1, output.logits.size(-1)), torch.tensor([1629, -100]).to(device))
            print("cross entropy loss: ", loss_check)

        Results:
            output loss:  tensor(1.1828, device='mps:0', grad_fn=<NllLossBackward0>)
            cross entropy loss:  tensor(1.1828, device='mps:0', grad_fn=<NllLossBackward0>)
        """
        out = self(pixel_values=batch["pixel_values"], labels=batch["labels"], decoder_input_ids=batch["labels"])
        self.log("train_loss", out.loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch["pixel_values"].size(0))
        return out.loss
    
    # Shared evaluation methods
    def _reset_epoch_storage(self, stage: str):
        self.eval_preds[stage] = []
        self.eval_labels[stage] = []

    @torch.no_grad()
    def _shared_eval_step(self, batch, stage: str):
        """Common code for validation_step and test_step."""
        # 1) loss
        out = self(pixel_values=batch["pixel_values"], labels=batch["labels"], decoder_input_ids=batch["labels"])
        self.log(f"{stage}_loss", out.loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch["pixel_values"].size(0))

        # 2) generate predictions
        # pred_ids = self.model.generate(pixel_values=batch["pixel_values"], max_new_tokens=64, num_beams=1, early_stopping=True)
        pred_ids = self.model.generate(pixel_values=batch["pixel_values"]) # use default generation config

        # decode labels (replace -100 with pad)
        pad_id = self.processor.tokenizer.pad_token_id
        labels = batch["labels"].clone()
        labels[labels == -100] = pad_id

        preds_text = self.processor.batch_decode(pred_ids, skip_special_tokens=True)
        labels_text = self.processor.tokenizer.batch_decode(labels, skip_special_tokens=True)

        preds_text = [post_process_string(s) for s in preds_text]

        self.eval_preds[stage].extend(preds_text)
        self.eval_labels[stage].extend(labels_text)

    def _shared_epoch_end(self, stage: str):
        """Common code for on_validation_epoch_end and on_test_epoch_end."""
        preds = self.eval_preds[stage]
        labels = self.eval_labels[stage]
        if not preds:
            return

        cer_value = self.cer_metric(preds, labels)
        matches = [p == l for p, l in zip(preds, labels)]
        acc = float(np.mean(matches)) if matches else 0.0

        self.log(f"{stage}_cer", cer_value, prog_bar=True, on_epoch=True, sync_dist=False)
        self.log(f"{stage}_acc", acc, prog_bar=True, on_epoch=True, sync_dist=False)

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


