"""private helpers for deprecating public names and modules (no API guarantees)"""

import importlib
import sys
import warnings


def warn_deprecated(old, new, stacklevel=3):
    """emit a DeprecationWarning pointing at the caller's code"""
    warnings.warn(
        f"{old} is deprecated and will be removed in a future release; "
        f"use {new} instead.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def moved_names_getattr(module_name, moved):
    """build a PEP 562 module `__getattr__` for names that moved

    Args:
        module_name: `__name__` of the module that used to define the names
        moved: dict {name: "new.module.path"} or {name: ("new.module.path", "new_name")}

    Accessing a moved name imports it from its new location and emits a
    DeprecationWarning. Unknown names raise AttributeError as usual.
    """

    def __getattr__(name):
        if name in moved:
            target = moved[name]
            new_module, new_name = (
                target if isinstance(target, tuple) else (target, name)
            )
            warn_deprecated(f"{module_name}.{name}", f"{new_module}.{new_name}")
            return getattr(importlib.import_module(new_module), new_name)
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    return __getattr__


def alias_module(old_name, new_name):
    """make `old_name` an alias of the already-moved module `new_name`

    Used in the shim file left at an old module path. Warns on first import, then
    replaces the shim in `sys.modules` with the real module, so that
    `from old import anything` (including private names) and unpickling of objects
    that reference the old path both keep working, and class identity is preserved.
    """
    warn_deprecated(f"module {old_name}", f"module {new_name}", stacklevel=4)
    sys.modules[old_name] = importlib.import_module(new_name)


def register_moved_module(old_name, new_name):
    """register `old_name` in `sys.modules` as a forwarding stand-in for `new_name`

    Unlike `alias_module`, there is no shim file at the old path. A file would make
    the import system set `<package>.<name>` to the module, clobbering a same-named
    function that the package now exports. `from old import x` and `import old` keep
    working; each name accessed through `old` emits a DeprecationWarning.
    """
    import types

    stand_in = types.ModuleType(old_name, doc=f"deprecated alias of {new_name}")
    stand_in.__getattr__ = moved_names_getattr(
        old_name, _AllNames(new_name)
    )
    sys.modules[old_name] = stand_in


class _AllNames(dict):
    """mapping that claims to contain every name defined in a module"""

    def __init__(self, module_name):
        super().__init__()
        self.module_name = module_name

    def __contains__(self, name):
        return not name.startswith("__") and hasattr(
            importlib.import_module(self.module_name), name
        )

    def __getitem__(self, name):
        return self.module_name
