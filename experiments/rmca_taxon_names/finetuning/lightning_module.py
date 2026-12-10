"""TrOCR training with supervised or neurosymbolic pseudo-label targets."""

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from experiments.rmca_taxon_names.finetuning.decoding import predict_taxon_name
from experiments.rmca_taxon_names.finetuning.utils import taxon_metrics, write_json


def compute_candidate_logprobs(model, processor, crops, texts, max_length, device):
    pixel_values = processor(images=crops, return_tensors="pt").pixel_values.to(device)
    ids = processor.tokenizer(texts, padding=True, return_tensors="pt").input_ids.to(device)
    if ids.shape[1] > max_length:
        raise ValueError(f"Target has {ids.shape[1]} tokens; increase max_length={max_length}")
    output = model(pixel_values=pixel_values, decoder_input_ids=ids[:, :-1], use_cache=False)
    targets = ids[:, 1:]
    logprobs = F.log_softmax(output.logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logprobs.masked_fill(targets == processor.tokenizer.pad_token_id, 0.0).sum(dim=1)


class LitTrOCR(pl.LightningModule):
    def __init__(
        self, model, processor, training_mode="neurosymbolic", lr=5e-6,
        max_length=64, max_epochs=5, train_steps_per_epoch=1000,
        weight_decay=0.01, warmup_ratio=0.05, consistency_checker=None,
        k=20, max_iterations=None, max_time=1.0, heuristic="GeometricMean",
        expand_type="left-to-right",
    ):
        super().__init__()
        if training_mode not in {"supervised", "neurosymbolic"}:
            raise ValueError("training_mode must be supervised or neurosymbolic")
        if training_mode == "neurosymbolic" and consistency_checker is None:
            raise ValueError("Neurosymbolic training requires a consistency checker")
        self.automatic_optimization = False
        self.save_hyperparameters(ignore=["model", "processor", "consistency_checker"])
        self.model = model
        self.processor = processor
        self.consistency_checker = consistency_checker
        self.training_mode = training_mode
        self.max_length = max_length
        self.search_kwargs = dict(
            k=k, max_iterations=max_iterations, max_time=max_time,
            heuristic=heuristic, expand_type=expand_type,
        )
        tokenizer = processor.tokenizer
        tokenizer.padding_side = "right"
        if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
            raise ValueError("TrOCR tokenizer must define BOS, EOS and PAD tokens")
        for config in (model.config, model.generation_config):
            config.decoder_start_token_id = tokenizer.bos_token_id
            config.eos_token_id = tokenizer.eos_token_id
            config.pad_token_id = tokenizer.pad_token_id
        self.eval_predictions = {"val": [], "test": []}
        self.eval_labels = {"val": [], "test": []}
        self.pseudolabel_stats(reset=True)

    def pseudolabel_stats(self, reset=False):
        result = getattr(self, "pseudo_counts", {}).copy()
        if reset:
            self.pseudo_counts = dict(attempted=0, used=0, defaulted=0, too_long=0)
        return result

    def forward(self, pixel_values, **kwargs):
        return self.model(pixel_values=pixel_values, **kwargs)

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        optimizer.zero_grad(set_to_none=True)
        crops, targets = [], []
        if self.training_mode == "supervised":
            crops = [item["crop"] for item in batch]
            targets = [item["ground_truth"] for item in batch]
        else:
            was_training = self.model.training
            self.model.eval()
            try:
                for item in batch:
                    self.pseudo_counts["attempted"] += 1
                    text, defaulted = predict_taxon_name(
                        item["crop"], self.model, self.processor, self.device,
                        max_length=self.max_length, neurosymbolic=True,
                        consistency_checker=self.consistency_checker, **self.search_kwargs,
                    )
                    if defaulted or not text.strip():
                        self.pseudo_counts["defaulted"] += 1
                        continue
                    if len(self.processor.tokenizer.encode(text)) > self.max_length:
                        self.pseudo_counts["too_long"] += 1
                        continue
                    crops.append(item["crop"])
                    targets.append(text)
                    self.pseudo_counts["used"] += 1
            finally:
                self.model.train(was_training)

        loss = torch.zeros((), device=self.device)
        if crops:
            # Sequence log-likelihood, scaled by the full batch as in DocILE.
            loss = -compute_candidate_logprobs(
                self.model, self.processor, crops, targets, self.max_length, self.device,
            ).sum() / len(batch)
            self.manual_backward(loss)
            self.clip_gradients(optimizer, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
            optimizer.step()
            self.lr_schedulers().step()
        # Skip both optimizer and scheduler when every pseudo-label failed.
        self.log("train_loss", loss.detach(), on_step=True, on_epoch=True, prog_bar=True, batch_size=len(batch))
        self.log("train_used", float(len(crops)), on_step=True, on_epoch=True, batch_size=len(batch))
        return loss.detach()

    @torch.no_grad()
    def _eval_step(self, batch, stage):
        crops = [item["crop"] for item in batch]
        labels = [item["ground_truth"] for item in batch]
        loss = -compute_candidate_logprobs(
            self.model, self.processor, crops, labels, self.max_length, self.device,
        ).mean()
        pixel_values = self.processor(images=crops, return_tensors="pt").pixel_values.to(self.device)
        ids = self.model.generate(pixel_values=pixel_values, max_length=self.max_length, num_beams=1)
        predictions = self.processor.batch_decode(ids, skip_special_tokens=True)
        self.eval_predictions[stage].extend(predictions)
        self.eval_labels[stage].extend(labels)
        self.log(f"{stage}_loss", loss, on_epoch=True, on_step=False, batch_size=len(batch))

    def _epoch_end(self, stage):
        if not self.eval_labels[stage]:
            return
        metrics = taxon_metrics(self.eval_predictions[stage], self.eval_labels[stage])
        for name, key in (("cer", "cer"), ("exact_acc", "exact_accuracy"), ("taxon_acc", "taxon_accuracy")):
            self.log(f"{stage}_{name}", metrics[key], prog_bar=True, on_epoch=True)
        self.log(f"{stage}_nb_images", float(metrics["n_examples"]), on_epoch=True)

    def on_validation_epoch_start(self):
        self.eval_predictions["val"], self.eval_labels["val"] = [], []

    def validation_step(self, batch, batch_idx):
        self._eval_step(batch, "val")

    def on_validation_epoch_end(self):
        self._epoch_end("val")

    def on_test_epoch_start(self):
        self.eval_predictions["test"], self.eval_labels["test"] = [], []

    def test_step(self, batch, batch_idx):
        self._eval_step(batch, "test")

    def on_test_epoch_end(self):
        self._epoch_end("test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        total_steps = max(1, self.hparams.train_steps_per_epoch * self.hparams.max_epochs)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=int(total_steps * self.hparams.warmup_ratio),
            num_training_steps=total_steps,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


class JsonMetricsLogger(pl.Callback):
    def __init__(self, save_path):
        self.save_path = save_path
        self.data = {"val": [], "test": []}

    def _collect(self, trainer, module, stage):
        if trainer.sanity_checking:
            return
        event = {"epoch": trainer.current_epoch, "global_step": trainer.global_step}
        for name, value in trainer.callback_metrics.items():
            if name.startswith(f"{stage}_"):
                event[name] = value.detach().cpu().item() if isinstance(value, torch.Tensor) else value
        if stage == "val":
            event.update({f"pseudolabel_{key}": value for key, value in module.pseudolabel_stats(reset=True).items()})
        self.data[stage].append(event)
        write_json(self.save_path, self.data)

    def on_validation_end(self, trainer, pl_module):
        self._collect(trainer, pl_module, "val")

    def on_test_end(self, trainer, pl_module):
        self._collect(trainer, pl_module, "test")
