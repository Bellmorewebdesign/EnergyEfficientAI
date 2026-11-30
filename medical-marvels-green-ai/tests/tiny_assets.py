"""Builds offline test assets: a synthetic MedQuAD-format XML tree and a tiny
randomly-initialized Qwen2-architecture model + tokenizer (no downloads).

These exist ONLY to exercise the fine-tuning / merge / inference code paths.
The tiny model produces gibberish; its outputs say nothing about quality.
"""

from __future__ import annotations

from pathlib import Path

TOPICS = [
    ("Asthma", "Asthma is a chronic disease of the airways that makes breathing difficult. Triggers include allergens and exercise. Treatment includes inhaled medicines prescribed by a doctor."),
    ("Anemia", "Anemia is a condition in which the blood has fewer healthy red blood cells than normal. It can cause tiredness and weakness. Causes include low iron and chronic disease."),
    ("Glaucoma", "Glaucoma is a group of eye diseases that damage the optic nerve. It often has no early symptoms. Regular eye exams help detect it early."),
    ("Psoriasis", "Psoriasis is a skin disease that causes red, itchy, scaly patches. It is a long-lasting condition that tends to come and go. Treatments aim to reduce inflammation."),
    ("Gout", "Gout is a form of arthritis caused by excess uric acid. It causes sudden attacks of pain and swelling in joints. Diet and medicines can help manage it."),
    ("Shingles", "Shingles is a painful rash caused by the varicella zoster virus. The same virus causes chickenpox. A vaccine can lower the risk of shingles."),
]
QTYPES = [("information", "What is (are) {} ?"), ("symptoms", "What are the symptoms of {} ?"),
          ("treatment", "What are the treatments for {} ?"), ("causes", "What causes {} ?")]


def write_fake_medquad(root: Path, n_copies: int = 3) -> Path:
    """Mimics https://github.com/abachaa/MedQuAD layout incl. an answer-removed subset."""
    sub = root / "1_FakeNIH_QA"
    sub.mkdir(parents=True, exist_ok=True)
    i = 0
    for c in range(n_copies):
        for focus, answer in TOPICS:
            i += 1
            pairs = "".join(
                f'<QAPair pid="{k}"><Question qid="{i}_{k}" qtype="{qt}">{tmpl.format(focus + (f" type {c}" if c else ""))}</Question>'
                f"<Answer>{answer} (Variant {c}, part {k}.)</Answer></QAPair>"
                for k, (qt, tmpl) in enumerate(QTYPES, 1))
            (sub / f"{i:07d}.xml").write_text(
                f'<?xml version="1.0" encoding="UTF-8"?><Document id="{i:07d}" source="FakeNIH" url="http://example.invalid/{i}">'
                f"<Focus>{focus}</Focus><QAPairs>{pairs}</QAPairs></Document>", encoding="utf-8")
    removed = root / "10_MPlus_Removed_QA"
    removed.mkdir(exist_ok=True)
    (removed / "0000001.xml").write_text(
        '<Document id="0000001" source="MPlusRemoved"><Focus>X</Focus><QAPairs><QAPair pid="1">'
        '<Question qid="1" qtype="information">What is X ?</Question><Answer></Answer></QAPair></QAPairs></Document>',
        encoding="utf-8")
    return root


CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


# Mirrors the parts of Qwen3's official template that matter here: the final assistant
# turn is rendered with an (empty) think block, and enable_thinking=False appends an
# empty think block to the generation prompt. The real template is checked on the PC
# by medipredict.finetune.trainer.check_qwen3_template.
QWEN3_LIKE_TEMPLATE = (
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' + m['content'] + '<|im_end|>\\n' -}}"
    "{%- else -%}{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' -}}{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}"
    "{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' -}}{%- endif -%}"
    "{%- endif -%}"
)


def build_tiny_model(out: Path, arch: str = "qwen2", tie: bool = True) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    out.mkdir(parents=True, exist_ok=True)
    corpus = [a for _, a in TOPICS] + [t.format(f) for f, _ in TOPICS for _, t in QTYPES]
    corpus += ["Answer: You are MediPredict-AI, an educational assistant. Answer in under about words."] * 3
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import decoders

    tok.decoder = decoders.ByteLevel()
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<|im_end|>",
                                     pad_token="<|endoftext|>",
                                     additional_special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"])
    hf_tok.chat_template = QWEN3_LIKE_TEMPLATE if arch == "qwen3" else CHAT_TEMPLATE
    hf_tok.save_pretrained(str(out))

    Cfg, Model = (Qwen3Config, Qwen3ForCausalLM) if arch == "qwen3" else (Qwen2Config, Qwen2ForCausalLM)
    extra = {"head_dim": 8} if arch == "qwen3" else {}
    cfg = Cfg(vocab_size=len(hf_tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
              eos_token_id=hf_tok.eos_token_id, pad_token_id=hf_tok.pad_token_id, tie_word_embeddings=tie, **extra)
    import torch

    torch.manual_seed(0)
    Model(cfg).save_pretrained(str(out))
    return out
