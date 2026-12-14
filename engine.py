from functools import lru_cache
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from word_dictionary import WORD, find, lookup, normalize_word


LETTER_CNN_PATH = Path(__file__).with_name("letters_cnn.pt")
LOCAL_OCR_MODEL = Path(__file__).with_name(".venv") / "trocr-base-handwritten"
SMALL_OCR_MODEL = "microsoft/trocr-small-handwritten"

def letter_features(im):
    im=im.convert("L")
    box=im.point(lambda v:255 if v>30 else 0).getbbox()
    if box is None:raise ValueError("请先写字")
    crop=im.crop(box)
    crop=crop.resize((max(1,round(20*crop.width/max(crop.size))),max(1,round(20*crop.height/max(crop.size)))),Image.Resampling.BILINEAR)
    frame=Image.new("L",(24,24));frame.paste(crop,((24-crop.width)//2,(24-crop.height)//2))
    return np.asarray(frame,dtype=np.float32).reshape(-1)/255

@lru_cache(None)
def letter_model():
    with np.load(Path(__file__).with_name("letters.npz")) as data:
        return tuple(data[k] for k in ("hidden","bias","out"))


@lru_cache(None)
def letter_cnn():
    import torch
    from letter_cnn import LetterCNN

    model = LetterCNN()
    model.load_state_dict(torch.load(LETTER_CNN_PATH, map_location="cpu", weights_only=True))
    return model.eval()


def letter(im):
    features = letter_features(im)
    if LETTER_CNN_PATH.is_file():
        import torch

        with torch.inference_mode():
            scores = letter_cnn()(torch.from_numpy(features).reshape(1, 1, 24, 24))
        return chr(ord("a") + scores.argmax(1).item())
    h,b,o=letter_model()
    return chr(97+int((np.maximum(features@h+b,0)@o).argmax()))


def from_cache_or_download(component, name):
    try:
        return component.from_pretrained(name, local_files_only=True)
    except OSError:
        return component.from_pretrained(name)

@lru_cache(None)
def ocr_model(prefer_small=False):
    from transformers import TrOCRProcessor,VisionEncoderDecoderModel
    name = os.environ.get("AIRPEN_OCR_MODEL")
    if not name:
        name = (LOCAL_OCR_MODEL if not prefer_small and (LOCAL_OCR_MODEL / "model.safetensors").is_file()
                else SMALL_OCR_MODEL)
    return (from_cache_or_download(TrOCRProcessor, name),
            from_cache_or_download(VisionEncoderDecoderModel, name).eval())


def english_ocr_text(text):
    parts = normalize_word(text).split()
    word = "".join(parts)
    if not WORD.fullmatch(word) or (len(parts) > 1 and find(word) is None):
        raise ValueError("未识别到清晰的英文单词。请一次写一个词。")
    return word

def ink_spans(crop):
    columns = np.pad((np.asarray(crop) > 30).any(axis=0), 1).astype(np.int8)
    edges = np.flatnonzero(np.diff(columns))
    return list(zip(edges[::2], edges[1::2]))


def ink_image(strokes, size):
    image = Image.new("L", size)
    draw = ImageDraw.Draw(image)
    for stroke in strokes:
        if len(stroke) > 1:
            draw.line(stroke, fill=255, width=5, joint="curve")
        x, y = stroke[0]
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=255)
    return image


def unstuck_stroke_view(strokes, ink_height):
    """Make a second view from ordered strokes when neighboring letters touch."""
    if not 3 <= len(strokes) <= 36:
        return None

    groups = []
    advance = max(4, 0.09 * ink_height)
    overlap = max(3, 0.13 * ink_height)
    for stroke in strokes:
        xs = [point[0] for point in stroke]
        left, right = min(xs), max(xs)
        if not groups:
            groups.append((left, right, [stroke]))
            continue

        first, last, members = groups[-1]
        if left < first - advance:
            return None
        ys = [point[1] for point in stroke]
        height = max(ys) - min(ys)
        forward = left > first + advance and left >= last - overlap
        full_stroke = right > last + advance or (left > last and height >= 0.4 * ink_height)
        start_x, start_y = stroke[0]
        end_x, end_y = stroke[-1]
        closed = (len(stroke) >= 5 and height >= 0.25 * ink_height and
                  (end_x - start_x) ** 2 + (end_y - start_y) ** 2 <= (0.18 * height) ** 2)
        separate_loop = (closed and len(members) == 1 and last - first <= 0.24 * ink_height
                         and left >= first and right > last + 0.25 * ink_height)
        if (forward and full_stroke) or separate_loop:
            groups.append((left, right, [stroke]))
        else:
            groups[-1] = (min(first, left), max(last, right), [*members, stroke])

    if not 3 <= len(groups) <= 24:
        return None
    padding = 4
    gap = 5 + max(2, round(ink_height * 0.08))
    first_x = groups[0][0]
    first_y = min(y for stroke in strokes for _, y in stroke)
    shifted = []
    right_edge = -gap
    changed = False
    for left, right, members in groups:
        start = left - first_x
        target = max(start, right_edge + gap)
        shift = target - start
        changed |= bool(shift)
        right_edge = target + right - left
        for stroke in members:
            shifted.append([(x - first_x + shift + padding, y - first_y + padding)
                            for x, y in stroke])
    if not changed:
        return None

    image = ink_image(shifted, (right_edge + 2 * padding + 1, ink_height + 2 * padding))
    return image.crop(image.getbbox()), len(groups)


def compact_letter_spacing(crop, spans):
    if not 2 <= len(spans) <= 24:
        return None
    gaps = [right_span[0] - left_span[1] for left_span, right_span in zip(spans, spans[1:])]
    target_gap = max(2, round(crop.height * 0.075))
    if np.median(gaps) <= target_gap:
        return None
    compact_gaps = [min(gap, target_gap) for gap in gaps]
    removed = sum(gaps) - sum(compact_gaps)
    if removed < max(3, crop.width * 0.06):
        return None

    compact = Image.new("L", (crop.width - removed, crop.height))
    offset = spans[0][0]
    for (left, right), gap in zip(spans, [*compact_gaps, 0]):
        compact.paste(crop.crop((left, 0, right, crop.height)), (offset, 0))
        offset += right - left + gap
    return compact


def separated_letter_scores(crop, spans):
    """Get independent letter evidence when ink has clean vertical separators."""
    if not 2 <= len(spans) <= 24 or not LETTER_CNN_PATH.is_file():
        return None

    features = []
    for left, right in spans:
        letter_crop = crop.crop((left, 0, right, crop.height))
        _, top, _, bottom = letter_crop.point(lambda v: 255 if v > 30 else 0).getbbox()
        height = bottom - top
        if height < max(9, crop.height * 0.37) or right - left > height * 1.45:
            return None
        features.append(letter_features(letter_crop))

    import torch

    inputs = torch.from_numpy(np.stack(features)).reshape(-1, 1, 24, 24)
    with torch.inference_mode():
        return letter_cnn()(inputs).softmax(dim=1).numpy()


def rank_ocr_candidates(candidates, letter_scores, *, split_touching_letters=False):
    if letter_scores is None or re.fullmatch(r"[A-Za-z]+", candidates[0]) is None:
        return candidates

    def agreement(text):
        if len(text) != len(letter_scores) or re.fullmatch(r"[A-Za-z]+", text) is None:
            return 0.0
        indices = [ord(char) - ord("a") for char in text.lower()]
        probabilities = letter_scores[np.arange(len(indices)), indices]
        return float(np.exp(np.log(np.maximum(probabilities, 1e-8)).mean()))

    best = max(candidates, key=agreement)
    visual_score = agreement(best)
    initial_score = agreement(candidates[0])
    if split_touching_letters and len(candidates[0]) == len(letter_scores):
        first = candidates[0].lower()
        for candidate in candidates[1:]:
            if len(candidate) != len(first) or re.fullmatch(r"[A-Za-z]+", candidate) is None:
                continue
            changes = [(index, old, new) for index, (old, new) in
                       enumerate(zip(first, candidate.lower())) if old != new]
            if 1 <= len(changes) <= 2 and all(
                letter_scores[index, ord(new) - 97] >= max(0.72, 4 * letter_scores[index, ord(old) - 97])
                for index, old, new in changes
            ):
                return [candidate, *(other for other in candidates if other != candidate)]
    if visual_score >= 0.58 and visual_score >= 1.9 * initial_score:
        return [best, *(candidate for candidate in candidates if candidate != best)]
    return candidates


def rank_ocr_views(candidates):
    best_by_text = {}
    for text, score in candidates:
        key = text.casefold()
        if key not in best_by_text or score > best_by_text[key][1]:
            best_by_text[key] = (text, score)

    return [text for text, _ in sorted(best_by_text.values(), key=lambda item: item[1], reverse=True)]


def decode_ocr_view(crop, processor, model, *, side_padding=0.14):
    top = max(2, round(crop.height * (0.14 if side_padding == 0.14 else 0.10)))
    side = max(2, round(crop.height * side_padding))
    border = (side, top, side, top)
    image = ImageOps.expand(ImageOps.invert(crop), border=border, fill=255).convert("RGB")
    pixels = processor(images=image, return_tensors="pt").pixel_values
    outputs = model.generate(pixels, max_new_tokens=90, num_beams=5, num_return_sequences=4,
                             return_dict_in_generate=True, output_scores=True)
    texts = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
    for decoded, score in zip(texts, outputs.sequences_scores.tolist()):
        try:
            text = english_ocr_text(decoded)
        except ValueError:
            continue
        yield text, score


def line_candidates(im, strokes=()):
    import torch

    im = im.convert("L")
    box = im.point(lambda value: 255 if value > 30 else 0).getbbox()
    if box is None:
        raise ValueError("请先写字")
    crop = im.crop(box)
    spans = ink_spans(crop)
    compact = compact_letter_spacing(crop, spans)
    unstuck = unstuck_stroke_view(strokes, crop.height)
    processor, model = ocr_model()
    with torch.inference_mode():
        candidates = list(decode_ocr_view(crop, processor, model))
        if compact is not None:
            candidates.extend(decode_ocr_view(compact, processor, model))
            if not os.environ.get("AIRPEN_OCR_MODEL") and (LOCAL_OCR_MODEL / "model.safetensors").is_file():
                small_processor, small_model = ocr_model(True)
                candidates.extend(decode_ocr_view(compact, small_processor, small_model))
        if unstuck is not None:
            view, count = unstuck
            for text, score in decode_ocr_view(view, processor, model):
                corroborated = len(text) == count and re.fullmatch(r"[A-Za-z]+", text)
                candidates.append((text, score + 0.12 if corroborated else score))
        if max((score for _, score in candidates), default=-1.0) < -0.26:
            candidates.extend(decode_ocr_view(crop, processor, model, side_padding=0.34))
    texts = rank_ocr_views(candidates)
    if not texts:
        raise ValueError("未识别到清晰的英文单词。请一次写一个词。")
    letter_scores = separated_letter_scores(crop, spans)
    split_touching_letters = False
    if unstuck is not None:
        view, count = unstuck
        stroke_spans = ink_spans(view)
        if len(spans) < len(stroke_spans) == count:
            split_scores = separated_letter_scores(view, stroke_spans)
            if split_scores is not None:
                letter_scores = split_scores
                split_touching_letters = True
    return rank_ocr_candidates(texts, letter_scores, split_touching_letters=split_touching_letters)[:4]


def line(im):
    return line_candidates(im)[0]


def translate(text):
    return lookup(text)
