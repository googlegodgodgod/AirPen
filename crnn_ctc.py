"""Single-word inference with the pretrained Teklia PyLaia–IAM CRNN."""

from functools import lru_cache
import json
from math import exp, inf, log1p
from pathlib import Path
from string import ascii_letters

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F

from engine import compact_letter_spacing, ink_spans
from word_dictionary import WORD


WEIGHTS = Path(__file__).with_name("crnn_iam.safetensors")
BLANK = 0
WORD_CHARACTERS = frozenset(ascii_letters + "'-")
BEAM_WIDTH = 12
SECOND_PASS_THRESHOLD = 0.15


class WordCRNN(nn.Module):
    def __init__(self, alphabet_size):
        super().__init__()
        channels = (1, 12, 24, 48, 48)
        blocks = []
        for in_channels, out_channels, downsample in zip(channels[:-1], channels[1:], (True, True, False, True)):
            layers = [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                      nn.BatchNorm2d(out_channels), nn.LeakyReLU()]
            if downsample:
                layers.append(nn.MaxPool2d(2))
            blocks.append(nn.Sequential(*layers))
        self.conv = nn.Sequential(*blocks)
        self.rnn = nn.LSTM(48 * 16, 256, num_layers=3, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(512, alphabet_size)

    def forward(self, image):
        features = self.conv(image).permute(0, 3, 1, 2).flatten(2)
        sequence, _ = self.rnn(features)
        return self.linear(sequence)


@lru_cache(maxsize=1)
def load_model():
    if not WEIGHTS.is_file():
        raise ValueError(f"找不到 CRNN‑CTC 权重 {WEIGHTS.name}。")
    with safe_open(WEIGHTS, framework="pt") as source:
        alphabet = tuple(json.loads(source.metadata()["alphabet"]))
        model = WordCRNN(len(alphabet))
        model.load_state_dict({key: source.get_tensor(key) for key in source.keys()})
    return model.eval(), alphabet


def preprocess(ink, target_height):
    """Pad the cropped word to the checkpoint's 128-pixel input height."""
    scale = min(target_height / ink.height, 1024 / ink.width)
    width, height = (max(1, round(side * scale)) for side in ink.size)
    image = Image.new("L", (width + 32, 128))
    image.paste(ink.resize((width, height), Image.Resampling.BILINEAR), (16, (128 - height) // 2))
    pixels = np.asarray(image, dtype=np.float32) / 255
    return torch.from_numpy(pixels)[None, None]


def log_add(first, second):
    larger, smaller = max(first, second), min(first, second)
    return larger if smaller == -inf else larger + log1p(exp(smaller - larger))


def word_prefixes(log_probs, alphabet):
    """Track blank and nonblank CTC paths separately so double letters survive."""
    allowed = tuple(index for index, token in enumerate(alphabet) if token in WORD_CHARACTERS)
    patterns = {(): [0.0, -inf]}
    for step in log_probs.tolist():
        expanded = {}

        def accumulate(prefix, kind, score):
            if score == -inf:
                return
            pair = expanded.setdefault(prefix, [-inf, -inf])
            pair[kind] = log_add(pair[kind], score)

        for prefix, (blank_score, letter_score) in patterns.items():
            total = log_add(blank_score, letter_score)
            accumulate(prefix, 0, total + step[BLANK])
            for label in allowed:
                if prefix and label == prefix[-1]:
                    accumulate(prefix, 1, letter_score + step[label])
                    accumulate(prefix + (label,), 1, blank_score + step[label])
                else:
                    accumulate(prefix + (label,), 1, total + step[label])
        ranked = sorted(expanded.items(), key=lambda item: log_add(*item[1]), reverse=True)
        patterns = dict(ranked[:BEAM_WIDTH])
    return patterns


def decode_words(scores, alphabet):
    predictions = []
    for labels in word_prefixes(scores, alphabet):
        word = "".join(alphabet[label] for label in labels)
        if not WORD.fullmatch(word):
            continue
        loss = F.ctc_loss(scores[:, None], torch.tensor(labels, dtype=torch.long),
                          [len(scores)], [len(labels)], blank=BLANK, reduction="sum")
        predictions.append((word, (-loss).exp().item()))
    return predictions


@torch.inference_mode()
def recognize_word(ink):
    """Return up to four word candidates and their CTC sequence probabilities."""
    ink = ink.convert("L")
    bounds = ink.getbbox()
    if bounds is None:
        raise ValueError("请先在画布上写一个英文单词。")
    crop = ink.crop(bounds)
    model, alphabet = load_model()
    scores = model(preprocess(crop, 104))[0].log_softmax(dim=-1)
    predictions = decode_words(scores, alphabet)
    if max((probability for _, probability in predictions), default=0.0) < SECOND_PASS_THRESHOLD:
        compact = compact_letter_spacing(crop, ink_spans(crop))
        second_view = compact if compact is not None else crop
        scores = model(preprocess(second_view, 80))[0].log_softmax(dim=-1)
        predictions.extend(decode_words(scores, alphabet))
    if not predictions:
        raise ValueError("未识别到清晰的英文单词。请一次写一个词。")

    ranked = sorted(predictions, key=lambda prediction: prediction[1], reverse=True)
    unique = {}
    for word, probability in ranked:
        unique.setdefault(word.casefold(), (word, probability))
    return tuple(unique.values())[:4]
