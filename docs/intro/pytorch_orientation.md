# Orientation for PyTorch users

OpenSoundscape uses PyTorch "under the hood" for machine learning tasks. If you're familiar with PyTorch, these connections to the OpenSoundscape API should let you start using pieces of OpenSoundscape within your current workflows without much hacking:

- `AudioFileDataset` subclasss torch.dataset and include preprocessing and augmentation. If you use them as a drop-in substitution for a PyTorch Dataset, pay attention to your DataLoader's `collate_fn`. You can set the `collate_fn` to `opensoundscape.ml.dataloaders.collate_audio_samples_to_tensors` to stack samples and labels with a leading batch dimension, as is typical in PyTorch. 

- `opensoundscape.ml.CNN` class's `.network` attribute is a PyTorch model object.
- The CNN class implements high-level methods `.train()`, `.predict()`, `.eval()`, and `.generate_cams()` APIs which do what you expect them to
- Set `model.logger` to an `opensoundscape.BaseLogger` instance to record metrics from
  `.train()`, `.predict()`, and `.embed()`. `opensoundscape.FileLogger` writes timestamped
  records and configuration to a text file. Configure metric frequency on the logger with
  `model.logger.log_interval = 25`.

- For W&B, the application creates and closes the run; `WandBLogger` only wraps that run:

  ```python
  import wandb
  from opensoundscape import WandBLogger

  with wandb.init(project="my-project") as run:
      model.logger = WandBLogger(run, log_interval=25)
      model.train(train_df, audio_root="audio")
  ```

  W&B's implicit history step is shared by metrics, messages, and tables. The model's
  requested step is retained as the `model_step` metric. For Lightning models, assign the
  OpenSoundscape logger to `model.model_logger`; `model.logger` remains Lightning's Trainer
  logger. Trainer metrics are bridged to the configured OpenSoundscape logger.

- Older method-level `wandb_session` arguments remain as deprecated compatibility aliases.
  Assign the logger to the model instead; calls that still use the alias emit a
  `DeprecationWarning`. The `train(log_interval=...)` argument is likewise retained during
  migration, while `model.logger.log_interval` is the preferred configuration.
  Pass `wandb_session` by keyword: it applies only for that operation and restores the
  prior model logger on success, failure, or interruption. This includes
  `LightningSpectrogramModule.fit_with_trainer(wandb_session=...)`; the argument is
  consumed by OpenSoundscape rather than forwarded to `lightning.Trainer`.
  Existing positional calls such as `model(dataloader, False)` still disable the
  progress bar. A session cannot override a different logger already set on the model.

- Repeated `WandBLogger.update_config()` calls replace existing configuration values;
  `FileLogger.update_config()` appends each update to the file. Do not pass W&B `commit`
  overrides to `log_metrics()`. Same-run Lightning W&B loggers, including lazy loggers
  that reuse the current run, receive Trainer metrics without an additional bridge.
  Distinct runs remain independent. Each concurrently trained model should have its
  own logger; concurrent operations on the same model or shared watch logger are not
  supported and raise `RuntimeError` before changing an active operation. A finished
  W&B run also raises an error instead of silently discarding new records.

- Sample previews preserve Python, NumPy, and PyTorch random state so enabling
  `WandBLogger` does not change subsequent training augmentations or batch order.
  Reproducible parallel training still requires independent processes and seeds;
  Python threads share the underlying random generators.

- NumPy 2 requires W&B 0.17.2 or later. The package requires Lightning 2.6.6 or later,
  matching the current development branch. Existing
  checkpoints created by this project should be loaded with `weights_only=False`
  when their hyperparameters contain Python objects. Use only checkpoints you trust.

- Cleanup always clears the operation state. An ordinary cleanup error is attached
  to an existing operation error; a cleanup `KeyboardInterrupt` takes priority over
  an ordinary operation error, with that error retained as its cause.

- `save_hooks=False` removes module and parameter hooks from the saved copy, including
  the outer Lightning module. The original model's hooks remain intact. Dictionary
  saves with `CNN.save(pickle=False)` do not deep-copy a live model or logger.
  Lightning uses its `lr_scheduler` configuration with an interval of `step`, matching
  the optimizer-step schedule. CNN's existing scheduler return format is retained.

- the `CNN`'s `.preprocessor` attribute (which becomes AudioFileDataset's `.preprocessor` during `.train()` and `.predict()`) defines a sequential series of preprocessing & augmentation actions performed on each sample. Specifically, preprocessor.pipeline is a pd.Series and each item is an instance of the `opensoundscape.preprocess.action.Action` class (or subclass). See the preprocessing tutorial notebook for specifics on modifying preprocessing.
