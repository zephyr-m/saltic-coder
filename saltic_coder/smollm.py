"""SmolLM3 в общем конвейере: её шаблон чата и метка ответа, остальное как у всех (ZEP-429).

Родной шаблон не годится: включает размышления, если их не выключить, и вписывает в каждый пример
сегодняшнюю дату. Здесь та же разметка ChatML и то же пустое размышление, но текст всегда один.
Шаблон уходит и в GGUF, поэтому готовая модель отвечает в том же формате, в котором училась.
"""

TURNS = ("<|im_start|>user\n", "<|im_start|>assistant\n<think>\n\n</think>\n")
MARK = "{#- Saltic Coder: SmolLM3 -#}"  # по нему узнаём свой шаблон
TEMPLATE = (
    MARK
    + r"""
{%- for message in messages -%}
{{- "<|im_start|>" + message.role + "\n" -}}
{%- if message.role == "assistant" -%}{{- "<think>\n\n</think>\n" -}}{%- endif -%}
{{- message.content + "<|im_end|>\n" -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- "<|im_start|>assistant\n<think>\n\n</think>\n" -}}{%- endif -%}"""
)


def is_smollm(tokenizer):
    return MARK in (tokenizer.chat_template or "")


def prepare(tokenizer):
    tokenizer.chat_template = TEMPLATE
    return tokenizer
