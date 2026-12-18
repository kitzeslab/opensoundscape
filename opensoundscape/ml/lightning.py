import warnings
from typing import Any
from pathlib import Path
import pandas as pd

import torch
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

from opensoundscape.ml.dataloaders import collate_audio_samples, filter_to_valid
from opensoundscape.ml.utils import apply_activation_layer, check_labels
from opensoundscape.ml.datasets import AudioFileDataset
from opensoundscape.logging import (
    BaseLogger,
    WandBLogger,
    _clear_model_hooks,
    _validate_log_interval,
    logger_lifecycle,
)
from opensoundscape.ml.cnn import SpectrogramModule


class _RaiseIfAllInvalid(L.Callback):
    """raise an error if all training or all validation samples fail to preprocess

    Otherwise, Lightning skips every batch: it would appear to succeed without training the
    model, or raise an unrelated error when saving a checkpoint because val loss is missing.

    Note: with multiple devices, each process only knows about its own samples, so this
    does not detect the failures.

    Args:
        dataloaders: dictionary of {name: SafeAudioDataloader}
    """

    def __init__(self, dataloaders):
        self.dataloaders = dataloaders

    def on_train_epoch_end(self, trainer, pl_module):
        # runs after the epoch's validation and before ModelCheckpoint's on_train_epoch_end
        for name, dataloader in self.dataloaders.items():
            if dataloader is None:
                continue
            dataset = dataloader.dataset
            n_samples = dataset.label_df.index.nunique()
            if 0 < n_samples <= len(dataset.preprocessing_failures):
                raise RuntimeError(
                    f"All {name} samples failed to preprocess. "
                    "Use raise_errors=True to see the error."
                )


def _same_wandb_run(left, right):
    if left is right:
        return True
    if left is None or right is None:
        return False
    if getattr(getattr(left, "settings", None), "base_url", None) != getattr(
        getattr(right, "settings", None), "base_url", None
    ):
        return False
    identity = tuple(getattr(left, key, None) for key in ("entity", "project", "id"))
    return (
        identity[0] is not None
        and bool(identity[1])
        and bool(identity[2])
        and identity
        == tuple(getattr(right, key, None) for key in ("entity", "project", "id"))
    )


def _trainer_wandb_run(logger):
    if isinstance(logger, _OpenSoundscapeLightningLogger) and isinstance(
        logger.model_logger, WandBLogger
    ):
        return logger.model_logger.run
    experiment = vars(logger).get("_experiment")
    if experiment is None and isinstance(logger, L.pytorch.loggers.WandbLogger):
        import wandb

        # Lightning will reuse this run regardless of its requested ID. Bind it
        # now so deduplication and subsequent Trainer logging see the same run.
        # Without a current run, leave lazy initialization to Lightning.
        if wandb.run is not None:
            experiment = logger.experiment
    return experiment


class _OpenSoundscapeLightningLogger(L.pytorch.loggers.Logger):
    """Bridge Lightning metrics to the model's configured logger."""

    def __init__(self, model_logger: BaseLogger):
        super().__init__()
        self.model_logger = model_logger

    @property
    def name(self):
        return type(self.model_logger).__name__

    @property
    def version(self):
        return "0"

    def log_hyperparams(self, params):
        pass

    def log_metrics(self, metrics, step=None):
        normalized = {
            key: (
                value.detach().cpu().item()
                if isinstance(value, torch.Tensor) and value.ndim == 0
                else value
            )
            for key, value in metrics.items()
        }
        self.model_logger.log_metrics(normalized, step=step)

    def save(self):
        pass

    def finalize(self, status):
        # logger_lifecycle owns BaseLogger setup/finish around fit_with_trainer.
        pass


class LightningSpectrogramModule(SpectrogramModule, L.LightningModule):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The CNN counter must not mask LightningModule.lr_scheduler_step().
        self._opso_lr_scheduler_step = self.__dict__.pop("lr_scheduler_step", -1)
        self.lightning_mode = True
        self.compute_per_class_metrics = False
        self.save_hyperparameters()

    @classmethod
    def from_model(cls, model: SpectrogramModule):
        """Create a Lightning module from a PyTorch SpectrogramModule.

        Args:
            model: source model whose network, preprocessing, and logger are copied.
        """
        lightning_model = cls(
            architecture=model.network,
            classes=model.classes,
            sample_duration=model.sample_duration,
            sample_rate=model.sample_rate,
        )
        lightning_model.preprocessor = model.preprocessor
        lightning_model.model_logger = model.model_logger
        return lightning_model

    def train(self, *args, **kwargs):
        """inherit train() method from LightningModule rather than SpectrogramModule

        this is just a method that sets True/False for trianing mode, it doesn't perform training
        """
        return L.LightningModule.train(self, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        """inherit __call__ method from LightningModule rather than SpectrogramModule"""
        return L.LightningModule.__call__(self, *args, **kwargs)

    def forward(self, samples):
        """standard Lightning method defining action to take on each batch for inference

        typically returns logits (raw, untransformed model outputs)
        """
        samples, is_valid = filter_to_valid(samples)
        if len(samples) == 0:  # all samples in the batch failed to preprocess
            return torch.full((len(is_valid), len(self.classes)), torch.nan)
        batch_tensors, _ = collate_audio_samples(samples)
        batch_tensors = batch_tensors.to(self.device)
        logits = self.network(batch_tensors)
        if all(is_valid):
            return logits
        # add rows of nan for samples that failed to preprocess
        outputs = logits.new_full((len(is_valid), *logits.shape[1:]), torch.nan)
        outputs[torch.tensor(is_valid, device=logits.device)] = logits
        return outputs

    def configure_optimizers(self, reset_optimizer=False, restart_scheduler=False):
        """Use Lightning's scheduler key and advance it once per optimizer step."""
        configured = super().configure_optimizers(reset_optimizer, restart_scheduler)
        return {
            "optimizer": configured["optimizer"],
            "lr_scheduler": {"scheduler": configured["scheduler"], "interval": "step"},
        }

    def save(self, path, save_hooks=False, weights_only=False):
        """save model with weights using Trainer.save_checkpoint()

        load from saved file with LightningSpectrogramModule.load_from_checkpoint()

        Note: saving and loading model objects across OpenSoundscape versions
        will not work properly. Instead, use .save_weights() and .load_weights()
        (but note that architecture, customizations to preprocessing, training params,
        etc will not be retained using those functions).

        For maximum flexibilty in further use, save the model with both .save() and
        .save_torch_dict() or .save_weights().

        Args:
            path: file path for saved model object
            save_hooks: retain forward and backward hooks on modules
                [default: False] Note: True can cause issues when using
                wandb.watch()
        """
        import os
        from pathlib import Path
        import copy

        os.makedirs(Path(path).parent, exist_ok=True)

        # save a pickled model object; will not work across opso versions
        model_copy = copy.copy(self)
        model_copy.model_logger = None
        model_copy.__dict__.pop("_logger_operation_active", None)
        model_copy._trainer = None
        model_copy = copy.deepcopy(model_copy)

        # save the preprocessor as a dictionary so we can reload/recreate it
        model_copy.hparams.preprocessor_dict = model_copy.preprocessor.to_dict()

        if not save_hooks:
            _clear_model_hooks(model_copy)

        t = L.Trainer()
        t.strategy.connect(model=model_copy)
        t.save_checkpoint(path, weights_only=weights_only)

    def save_weights(self, path):
        """save just the weights of the network

        This allows the saved weights to be used more flexibly than model.save()
        which will pickle the entire object. The weights are saved in a pickled
        dictionary using torch.save(self.network.state_dict())

        Args:
            path: location to save weights file
        """
        torch.save(self.network.state_dict(), path)

    def load_weights(self, path, strict=True):
        """load network weights state dict from a file

        For instance, load weights saved with .save_weights()
        in-place operation

        Args:
            path: file path with saved weights
            strict: (bool) see torch.Module.load_state_dict()
        """
        self.network.load_state_dict(torch.load(path), strict=strict)

    @logger_lifecycle("train")
    def fit_with_trainer(
        self,
        train_df,
        validation_df=None,
        epochs=1,
        batch_size=1,
        num_workers=0,
        save_path=".",
        invalid_samples_log="./invalid_training_samples.log",
        raise_errors=False,
        checkpoint_path=None,
        *,
        audio_root=None,
        log_interval=None,
        wandb_session=None,
        **kwargs,
    ):
        """Train with a Lightning Trainer.

        If customized loss functions, networks, optimizers, or schedulers
        are desired, modify the respective attributes before calling .train().

        Args:
            train_df:
                a dataframe of files and labels for training the model
                - either has index `file` or multi-index (file,start_time,end_time)
            validation_df:
                a nonempty dataframe of files and labels for evaluating the model
                [default: None means no validation is performed]
            batch_size:
                number of training files simultaneously passed through
                forward pass, loss function, and backpropagation
            num_workers:
                number of parallel CPU tasks for preprocessing
                Note: use 0 for single (root) process (not 1)
            save_path:
                location to save intermediate and best model objects
                [default=".", ie current location of script]
            audio_root: optional root directory for relative audio paths.
            log_interval: deprecated alias for ``model_logger.log_interval``;
                prefer configuring the logger directly.
            wandb_session: deprecated, temporary alias for ``model_logger``.
            invalid_samples_log:
                file path: log all samples that failed in preprocessing
                (file written when training completes)
                - if None,  does not write a file
            raise_errors:
                if True, raise errors when preprocessing fails
                if False, just log the errors to unsafe_samples_log
            epochs: maximum number of training epochs.
            checkpoint_path: optional checkpoint from which to resume training.
            **kwargs: any arguments to pytorch_lightning.Trainer(), such as
                accelerator, precision, logger, accumulate_grad_batches, etc.
                Note: the `max_epochs` kwarg is overridden by the `epochs` argument

        Returns:
            a trained pytorch_lightning.Trainer object

        Effects:
            If ``model_logger`` is set, its setup/finish hooks run around training,
            the training configuration is recorded, and supported loggers receive
            training and validation sample tables. Lightning's own ``logger``
            remains independently configurable through ``kwargs``.
        """
        kwargs["max_epochs"] = epochs
        kwargs["default_root_dir"] = save_path

        ### Input Validation ###
        check_labels(train_df, self.classes)
        if validation_df is not None:
            check_labels(validation_df, self.classes)

        # Validation: warn user if no validation set
        if validation_df is None:
            warnings.warn(
                "No validation set was provided. Model will be "
                "evaluated using the performance on the training set."
            )

        if log_interval is None:
            log_interval = getattr(self.model_logger, "log_interval", 50)
        else:
            warnings.warn(
                "fit_with_trainer(log_interval=...) is deprecated; set "
                "model.model_logger.log_interval instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        kwargs.setdefault("log_every_n_steps", _validate_log_interval(log_interval))

        if self.model_logger is not None:
            self.model_logger.update_config(
                {
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "num_workers": num_workers,
                    "optimizer_params": self.optimizer_params,
                    "lr_scheduler_params": self.lr_scheduler_params,
                    "log_interval": log_interval,
                    "model_save_path": Path(save_path).resolve(),
                }
            )
            self.model_logger.log_samples(
                "training_samples",
                AudioFileDataset(
                    train_df,
                    self.preprocessor,
                    audio_root=audio_root,
                    bypass_augmentations=False,
                ),
            )
            self.model_logger.log_samples(
                "training_samples_no_aug",
                AudioFileDataset(
                    train_df,
                    self.preprocessor,
                    audio_root=audio_root,
                    bypass_augmentations=True,
                ),
            )
            if validation_df is not None:
                self.model_logger.log_samples(
                    "validation_samples",
                    AudioFileDataset(
                        validation_df,
                        self.preprocessor,
                        audio_root=audio_root,
                        bypass_augmentations=True,
                    ),
                )
            configured_loggers = kwargs.get("logger")
            if configured_loggers is True:
                trainer_loggers = [L.pytorch.loggers.CSVLogger(save_dir=save_path)]
            elif configured_loggers is None or configured_loggers is False:
                trainer_loggers = []
            elif isinstance(configured_loggers, (list, tuple)):
                trainer_loggers = list(configured_loggers)
            else:
                trainer_loggers = [configured_loggers]

            unique_loggers = []
            runs: list[Any] = []
            bridged = False
            # Prefer a native Trainer logger when an explicit bridge also
            # targets that run, regardless of their order in the input list.
            for trainer_logger in sorted(
                trainer_loggers,
                key=lambda item: isinstance(item, _OpenSoundscapeLightningLogger),
            ):
                if isinstance(trainer_logger, _OpenSoundscapeLightningLogger):
                    if trainer_logger.model_logger is self.model_logger:
                        if bridged:
                            continue
                        bridged = True
                run = _trainer_wandb_run(trainer_logger)
                if run is not None:
                    if any(_same_wandb_run(run, previous) for previous in runs):
                        continue
                    runs.append(run)
                unique_loggers.append(trainer_logger)
            trainer_loggers = unique_loggers
            same_wandb_run = isinstance(self.model_logger, WandBLogger) and any(
                _same_wandb_run(run, self.model_logger.run) for run in runs
            )
            if not same_wandb_run and not bridged:
                trainer_loggers.append(
                    _OpenSoundscapeLightningLogger(self.model_logger)
                )
            kwargs["logger"] = trainer_loggers

        # Set Up DataLoaders
        # keep_invalid_samples=True because Lightning requires that the number of batches is
        # exactly len(dataloader): otherwise, it skips validation when there are fewer.
        # training_step() and validation_step() drop the invalid samples
        train_dataloader = self.train_dataloader(
            samples=train_df,
            batch_size=batch_size,
            num_workers=num_workers,
            raise_errors=raise_errors,
            audio_root=audio_root,
            keep_invalid_samples=True,
        )

        # TODO: enable multiple validation sets
        val_loader = None
        if validation_df is not None:
            val_loader = self.predict_dataloader(
                samples=validation_df,
                batch_size=batch_size,
                num_workers=num_workers,
                raise_errors=raise_errors,
                audio_root=audio_root,
                keep_invalid_samples=True,
                clip_overlap=0,
                final_clip="extend",
                bypass_augmentations=True,
            )

        # keep best epoch using a callback
        # add this to any user-specified callbacks
        checkpoint_callback = ModelCheckpoint(
            dirpath=save_path,
            save_top_k=1,
            monitor="val0_loss" if validation_df is not None else "train_loss",
        )
        # also raise an error if all samples fail to preprocess
        invalid_callback = _RaiseIfAllInvalid(
            {"training": train_dataloader, "validation": val_loader}
        )
        if "callbacks" in kwargs:
            kwargs["callbacks"] = list(kwargs["callbacks"]) + [
                invalid_callback,
                checkpoint_callback,
            ]
        else:
            kwargs["callbacks"] = [invalid_callback, checkpoint_callback]

        ## Train ##

        # initialize lightning.Trainer with user args
        trainer = L.Trainer(**kwargs)

        # train
        # if checkpoint_path is provided, resumes training from training state of checkpoint path
        trainer.fit(self, train_dataloader, val_loader, ckpt_path=checkpoint_path)
        print("Training complete")
        if checkpoint_callback.best_model_score is not None:
            print(
                f"Best model with score {checkpoint_callback.best_model_score:.3f} is saved to {checkpoint_callback.best_model_path}"
            )

        # warn the user if there were invalid samples (samples that failed to preprocess)
        invalid_samples = train_dataloader.report(log=invalid_samples_log)
        print(
            f"{len(invalid_samples)} of {len(train_df)} total training "
            f"samples failed to preprocess",
        )

        return trainer

    @logger_lifecycle("predict")
    def predict_with_trainer(
        self,
        samples,
        batch_size=1,
        num_workers=0,
        activation_layer=None,
        clip_overlap=None,
        overlap_fraction=None,
        clip_step=None,
        final_clip="extend",
        bypass_augmentations=True,
        invalid_samples_log=None,
        raise_errors=False,
        return_invalid_samples=False,
        lightning_trainer_kwargs=None,
        dataloader_kwargs=None,
        audio_root=None,
    ):
        """Generate predictions on a set of samples

        Return dataframe of model output scores for each sample.
        Optional activation layer for scores
        (softmax, sigmoid, softmax then logit, or None)

        Args:
            samples:
                the files to generate predictions for. Can be:
                - a dataframe with index containing audio paths, OR
                - a dataframe with multi-index (file, start_time, end_time), OR
                - a list (or np.ndarray) of audio file paths
                - a single file path (str or pathlib.Path)
            batch_size:
                Number of files to load simultaneously [default: 1]
            num_workers:
                parallelization (ie cpus or cores), use 0 for current process
                [default: 0]
            activation_layer:
                Optionally apply an activation layer such as sigmoid or
                softmax to the raw outputs of the model.
                options:
                - None: no activation, return raw scores (ie logit, [-inf:inf])
                - 'softmax': scores all classes sum to 1
                - 'sigmoid': all scores in [0,1] but don't sum to 1
                - 'softmax_and_logit': applies softmax first then logit
                [default: None]
            overlap_fraction, clip_overlap, clip_step, final_clip:
                see `opensoundscape.utils.generate_clip_times_df`
            bypass_augmentations: If False, Actions with
                is_augmentation==True are performed. Default True.
            invalid_samples_log: if not None, samples that failed to preprocess
                will be listed in this text file.
            raise_errors:
                if True, raise errors when preprocessing fails
                if False, just log the errors to unsafe_samples_log
            return_invalid_samples: bool, if True, returns second argument, a dataframe
                of samples that failed to preprocess, with an error column
                [default: False]
            lightning_trainer_kwargs: dictionary of keyword args to pass to __call__,
                which are then passed to lightning.Trainer.__init__
                see lightning.Trainer documentation for options. [Default: None] passes no kwargs
            dataloader_kwargs: dictionary of keyword args to self.predict_dataloader()
            audio_root: optional root directory for relative audio paths.

        Returns:
            df of post-activation_layer scores
            - if return_invalid_samples is True, returns (df,invalid_samples)
            where invalid_samples is a dataframe of samples that failed to preprocess

        Effects:
            If ``model_logger`` supports sample and prediction tables, it receives
            the input samples and top-scoring predictions. Invalid samples are
            written to ``invalid_samples_log`` when configured.

        Note: if loading an audio file raises a PreprocessingError, the scores
            for that sample will be np.nan

        """
        # kwargs: if None, pass empty dictionary
        lightning_trainer_kwargs = lightning_trainer_kwargs or {}
        dataloader_kwargs = dataloader_kwargs or {}
        if audio_root is None:
            audio_root = dataloader_kwargs.get("audio_root")
        else:
            dataloader_kwargs["audio_root"] = audio_root

        # for convenience, convert str/pathlib.Path to list of length 1
        if isinstance(samples, (str, Path)):
            samples = [samples]

        # create dataloader to generate batches of AudioSamples
        dataloader = self.predict_dataloader(
            samples=samples,
            overlap_fraction=overlap_fraction,
            clip_overlap=clip_overlap,
            clip_step=clip_step,
            final_clip=final_clip,
            bypass_augmentations=bypass_augmentations,
            batch_size=batch_size,
            num_workers=num_workers,
            raise_errors=raise_errors,
            keep_invalid_samples=True,  # forward() gives these nan scores
            **dataloader_kwargs,
        )

        # check for matching class list
        if len(dataloader.dataset.classes) > 0 and list(self.classes) != list(
            dataloader.dataset.classes
        ):
            warnings.warn(
                "The columns of input samples df differ from `model.classes`."
            )

        ### Prediction/Inference ###
        # iterate dataloader and run inference (forward pass) to generate scores
        if len(dataloader.dataset) == 0:
            pred_scores = torch.empty((0, len(self.classes)))
        else:
            trainer = L.Trainer(**lightning_trainer_kwargs)
            pred_scores = torch.vstack(trainer.predict(self, dataloader))

        ### Apply activation layer ###
        pred_scores = apply_activation_layer(pred_scores, activation_layer)
        pred_scores = pred_scores.detach().cpu().numpy()

        # return DataFrame with same index/columns as prediction_dataset's df
        df_index = dataloader.dataset.label_df.index
        score_df = pd.DataFrame(index=df_index, data=pred_scores, columns=self.classes)

        # warn the user if there were invalid samples (failed to preprocess)
        # and log them to a file
        invalid_samples = dataloader.report(log=invalid_samples_log)

        if self.model_logger is not None:
            self.model_logger.log_samples("prediction_samples", dataloader.dataset)
            if isinstance(self.model_logger, WandBLogger):
                self.model_logger.log_predictions(score_df, self, audio_root=audio_root)
            else:
                self.model_logger.log_predictions(score_df, self)

        if return_invalid_samples:
            return score_df, invalid_samples
        else:
            return score_df
