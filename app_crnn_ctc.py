"""Air Pen entry point for CRNN‑CTC word recognition."""

from pathlib import Path
import tkinter as tk
from tkinter import ttk

from app import App
from hand_tracking import PinchThresholds


CALIBRATION_FILE = Path(__file__).with_name(".airpen-crnn-pinch.json")


class CRNNApp(App):
    def __init__(self, root):
        super().__init__(root)
        root.title("空中翻译笔 · CRNN-CTC")
        self.status.set("写一个英文单词，然后点击「识别单词」。")
        self.probability = tk.StringVar()
        self.candidate_probabilities = {}
        ttk.Label(root, textvariable=self.probability).pack(anchor="w", padx=18)
        self.english.trace_add("write", self.show_probability)
        if CALIBRATION_FILE.is_file():
            self.pen.thresholds = PinchThresholds.load(CALIBRATION_FILE)

    def show_probability(self, *_):
        probability = self.candidate_probabilities.get(self.english.get())
        self.probability.set("" if probability is None else f"Probability: {probability:.8g}")

    def clear_candidates(self):
        self.candidate_probabilities.clear()
        self.english_field.configure(values=())
        self.probability.set("")

    def point(self, x, y, down):
        if down and not self.active:
            self.clear_candidates()
        super().point(x, y, down)

    def clear(self):
        super().clear()
        self.clear_candidates()

    def reset_text(self):
        self.clear_candidates()
        super().reset_text()

    def predict(self):
        if not self.strokes:
            self.status.set("请先在画布上写一个英文单词。")
            return
        image = self.mask()
        original_text = self.english.get()

        def predict_image():
            from crnn_ctc import recognize_word

            return recognize_word(image)

        def show_prediction(candidates):
            if self.english.get() != original_text or self.mask().tobytes() != image.tobytes():
                return "英文栏或笔迹已改动。请重新识别。"
            word, probability = candidates[0]
            self.candidate_probabilities = dict(candidates)
            self.english_field.configure(values=tuple(self.candidate_probabilities))
            self.english.set(word)
            print(f'Recognized: "{word}"\nProbability: {probability}', flush=True)
            return "核对拼写，可从下拉列表选择候选，再点击离线查词。"

        self.run_job(predict_image, show_prediction, "正在用 CRNN‑CTC 识别英文单词。")

    def update_calibration(self, pose, now):
        if now >= self.calibration.deadline:
            return self.finish_calibration("校准超时，请重新开始并保持手势稳定。")
        thresholds = self.calibration.sample(pose, now)
        if thresholds is None:
            return self.calibration.instruction
        self.pen.thresholds = thresholds
        try:
            thresholds.save(CALIBRATION_FILE)
        except OSError:
            return self.finish_calibration("本次校准已生效，设置保存失败。请松开指尖后试写。")
        return self.finish_calibration("校准完成。请松开指尖后试写。")


if __name__ == "__main__":
    root = tk.Tk()
    CRNNApp(root)
    root.mainloop()
