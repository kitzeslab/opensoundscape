"""Independent public discoverability checks using the installed completion engine."""

import json

import jedi


def test_logger_attribute_completion_and_public_methods(tmp_path):
    script = jedi.Script("from opensoundscape import CNN\nm: CNN\nm.logger.")
    completions = sorted(
        completion.name for completion in script.complete(3, len("m.logger."))
    )
    required = {
        "setup",
        "finish",
        "log",
        "log_metrics",
        "log_samples",
        "update_config",
        "log_interval",
    }
    assert required <= set(completions)
    (tmp_path / "completion-evidence.json").write_text(
        json.dumps(
            {
                "engine": "jedi",
                "version": jedi.__version__,
                "source": "from opensoundscape import CNN\nm: CNN\nm.logger.",
                "completions": completions,
            },
            indent=2,
        ),
        encoding="utf8",
    )
