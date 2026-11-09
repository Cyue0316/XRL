import importlib.util
from pathlib import Path
from types import SimpleNamespace

# Load the pure tokenizer utility without importing verl's torch-dependent package root.
module_path = Path(__file__).parents[1] / "verl" / "utils" / "tokenizer.py"
spec = importlib.util.spec_from_file_location("xrl_tokenizer_utils", module_path)
tokenizer_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tokenizer_utils)
set_custom_chat_template = tokenizer_utils.set_custom_chat_template


def test_set_custom_chat_template_applies_to_driver_tokenizer_and_processor():
    tokenizer = SimpleNamespace(chat_template="native-tokenizer")
    processor = SimpleNamespace(chat_template="native-processor")

    set_custom_chat_template(tokenizer, processor, "custom")

    assert tokenizer.chat_template == "custom"
    assert processor.chat_template == "custom"


def test_set_custom_chat_template_handles_text_only_and_unset_template():
    tokenizer = SimpleNamespace(chat_template="native")

    set_custom_chat_template(tokenizer, None, "custom")
    assert tokenizer.chat_template == "custom"

    set_custom_chat_template(tokenizer, None, None)
    assert tokenizer.chat_template == "custom"
