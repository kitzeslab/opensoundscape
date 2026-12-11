"""The model package: a folder holding a model's backbone, heads and settings

Layout (see docs/v1_architecture.md section 7):

    my_project/
      model.json                 settings: schema version, sample rate and duration, output
                                 names, preprocessor, backbone kind and files (with sizes and
                                 sha256), the list of heads and the active head
      backbone/                  the backbone's own file(s), with their original names
      heads/<name>/head.json     one folder per head: classes, which embedding it reads, notes
      heads/<name>/weights.safetensors

What is stored where: facts about the backbone file (original class list, sample rate, ...) can
also be embedded in the file itself when its format allows (see `embed_onnx_metadata`), but
anything mutable (trained heads, active head, renamed classes, preprocessing) lives in the
folder, so changing it never rewrites a large backbone file. Precedence when loading: arguments
> `model.json` > metadata embedded in the backbone file.

Only plain data is stored (json, safetensors, the backbone's native file): no pickles.
"""

import hashlib
import json
import os
import shutil
import warnings

import opensoundscape
from opensoundscape.models.backends import BACKBONE_KINDS
from opensoundscape.models.heads import MLPHead
from opensoundscape.preprocess.pipeline import Preprocessor

MODEL_FORMAT = "opensoundscape.model"
SCHEMA_VERSION = 1


def _sha256(path, chunk=1 << 20):
    """sha256 hex digest of a file, read in chunks so that large files use little memory"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _plain_list(values):
    """list of python values for a sequence that may contain numpy scalars (for json)"""
    if values is None:
        return None
    return [v.item() if hasattr(v, "item") else v for v in values]


def save_model(model, path, include_backbone=True, overwrite=False):
    """write a `FrozenModel` to a folder

    Args:
        model: the model to save
        path: folder to create
        include_backbone: if False, the backbone's files are not stored (use for backbones that
            cannot be saved, such as `CallableBackbone`; pass the backbone to `load_model`)
        overwrite: if True, an existing non-empty folder is deleted first

    Raises:
        FileExistsError if the folder exists, is not empty and overwrite is False
    """
    path = os.fspath(path)
    # do not silently merge into (or destroy) an existing project
    if os.path.exists(path) and os.listdir(path):
        if not overwrite:
            raise FileExistsError(
                f"{path} exists and is not empty; use overwrite=True to replace it"
            )
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)

    # the backbone: copy its file(s) into backbone/ and record their size and hash
    backbone_entry = None
    if include_backbone:
        backbone_dir = os.path.join(path, "backbone")
        os.makedirs(backbone_dir)
        names = model.backbone.save_files(backbone_dir)
        files = []
        for name in names:
            file_path = os.path.join(backbone_dir, name)
            files.append(
                dict(
                    path=f"backbone/{name}",
                    size=os.path.getsize(file_path),
                    sha256=_sha256(file_path),
                )
            )
        backbone_entry = dict(
            kind=model.backbone.kind,
            files=files,
            config=model.backbone.get_config(),
        )

    # the heads: one folder each
    for name, head in model._heads.items():
        head.save(os.path.join(path, "heads", name))

    # the settings of the model
    settings = dict(
        format=MODEL_FORMAT,
        schema_version=SCHEMA_VERSION,
        opensoundscape_version=opensoundscape.__version__,
        class_name=f"{type(model).__module__}.{type(model).__qualname__}",
        info=model.info.to_dict(),
        class_output=model.class_output,
        embedding_output=model.embedding_output,
        backbone_classes=_plain_list(model.backbone_classes),
        preprocessor=model.preprocessor.to_dict(),
        backbone=backbone_entry,
        heads=list(model._heads),
        active_head=model.active_head,
    )
    # the json encoder of the preprocessor handles numpy dtypes in action parameters
    from opensoundscape.preprocess._io import NumpyTypeEncoder

    with open(os.path.join(path, "model.json"), "w") as f:
        json.dump(settings, f, indent=2, cls=NumpyTypeEncoder)


def load_model(path, backbone=None, verify=True, cls=None):
    """load a model from a folder written by `save_model`

    Args:
        path: folder containing `model.json`
        backbone: a Backbone to use instead of the stored one (required if the model was
            saved with include_backbone=False)
        verify: check the sizes and sha256 hashes of the backbone files against `model.json`
            (the hash check reads the whole file once)
        cls: class of the model to create [default: `FrozenModel`]; subclasses with a different
            `__init__` are supported because the model is built from the stored settings

    Returns:
        the loaded model

    Raises:
        ValueError if the folder is not a model package, is from a newer version, has a backbone
        file that fails verification, or lacks a backbone that was not stored
    """
    from opensoundscape.models.frozen import FrozenModel
    from opensoundscape.preprocess._io import NumpyTypeDecoder

    cls = FrozenModel if cls is None else cls
    path = os.fspath(path)
    settings_path = os.path.join(path, "model.json")
    # raise an error unless the folder looks like a saved model
    if not os.path.isfile(settings_path):
        raise ValueError(f"{path} is not a saved model: it has no model.json")
    with open(settings_path) as f:
        settings = json.load(f, cls=NumpyTypeDecoder)
    if settings.get("format") != MODEL_FORMAT:
        raise ValueError(f"{path} is not a saved opensoundscape model")
    if settings["schema_version"] > SCHEMA_VERSION:
        raise ValueError(
            f"model schema version {settings['schema_version']} is newer than this version "
            f"of OpenSoundscape supports ({SCHEMA_VERSION})"
        )
    # warn (only) if the model was written by a different version of opensoundscape
    if settings["opensoundscape_version"] != opensoundscape.__version__:
        warnings.warn(
            f"Model was saved with OpenSoundscape version "
            f"{settings['opensoundscape_version']}, but you are using "
            f"{opensoundscape.__version__}."
        )

    # re-create the backbone from the stored files, unless one was provided
    if backbone is None:
        entry = settings["backbone"]
        if entry is None:
            raise ValueError(
                "this model was saved without its backbone; pass `backbone=`"
            )
        # check that the files are the ones that were saved (not truncated or modified)
        names = []
        for file in entry["files"]:
            file_path = os.path.join(path, file["path"])
            if verify:
                if os.path.getsize(file_path) != file["size"]:
                    raise ValueError(
                        f"{file_path} has a different size than when saved"
                    )
                if _sha256(file_path) != file["sha256"]:
                    raise ValueError(
                        f"{file_path} does not match its saved sha256 hash"
                    )
            names.append(os.path.relpath(file_path, os.path.join(path, "backbone")))
        backbone = BACKBONE_KINDS[entry["kind"]].from_files(
            os.path.join(path, "backbone"), names, entry["config"]
        )

    # re-create the heads
    heads = {
        name: MLPHead.load(os.path.join(path, "heads", name))
        for name in settings["heads"]
    }
    info = settings["info"]
    # build the model from the stored settings (bypassing subclasses' __init__, which take
    # different arguments)
    model = cls.__new__(cls)
    FrozenModel.__init__(
        model,
        backbone=backbone,
        sample_rate=info["sample_rate"],
        sample_duration=info["sample_duration"],
        classes=settings["backbone_classes"],
        class_output=settings["class_output"],
        embedding_output=settings["embedding_output"],
        preprocessor=Preprocessor.from_dict(settings["preprocessor"]),
        heads=heads,
        active_head=settings["active_head"],
    )
    return model
