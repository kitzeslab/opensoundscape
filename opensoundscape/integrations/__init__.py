"""adapters between opensoundscape's core data types and external packages and formats

Each submodule imports its external package lazily and is an optional extra; the core
package never imports from here at import time. (Planned: wandb, lightning, hoplite, ...)
"""
