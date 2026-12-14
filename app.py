"""Air Pen • Python 3.11"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk, ImageOps
import engine
from hand_tracking import HandPen, PinchCalibration, PinchThresholds, measure_hand


ROOT = Path(__file__).resolve().parent
SIZE = (800, 300)
CALIBRATION_FILE = ROOT / ".airpen-pinch.json"


class App:
    def __init__(self, root):
        self.root = root
        root.title("空中翻译笔")
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.busy=False
        self.strokes = []
        self.active = False
        self.cam = self.hands = None
        self.timer = self.preview = None
        self.calibration = None
        self.pen = HandPen(SIZE, PinchThresholds.load(CALIBRATION_FILE))
        self.result = tk.StringVar()
        self.english=tk.StringVar()
        self.english.trace_add("write",lambda *_:self.result.set(""))
        self.status = tk.StringVar(value="可直接用鼠标试写，或开启摄像头后捏合落笔。")
        ttk.Label(root,text="空中翻译笔", font=("Microsoft YaHei",24,"bold")).pack(anchor="w",padx=18,pady=8)
        ttk.Label(root,text="每次写一个英文单词。核对拼写后，查看中文释义。").pack(anchor="w",padx=18)
        self.canvas=tk.Canvas(root,width=800,height=300,bg="#102c32",highlightthickness=0)
        self.canvas.pack(padx=18,pady=10)
        self.canvas.bind("<Button-1>",lambda e:self.point(e.x,e.y,True))
        self.canvas.bind("<B1-Motion>",lambda e:self.point(e.x,e.y,True))
        self.canvas.bind("<ButtonRelease-1>",lambda e:self.end())
        self.canvas.bind("<Leave>",lambda e:self.end())
        bar=ttk.Frame(root); bar.pack(anchor="w",padx=18)
        for title,fn in [("开关摄像头",self.camera),("撤销一笔",self.undo),("清空",self.clear),("识别单词",self.predict),("追加字母",self.append_letter),("导出笔迹",self.export)]:
            ttk.Button(bar,text=title,command=fn).pack(side="left",padx=2)
        ttk.Label(root,textvariable=self.result,font=("Microsoft YaHei",15),wraplength=790,
                  justify="left").pack(anchor="w",padx=18,pady=8)
        row=ttk.Frame(root);row.pack(anchor="w",padx=18)
        ttk.Label(row,text="英文").pack(side="left")
        self.english_field = ttk.Combobox(row, textvariable=self.english, width=50)
        self.english_field.pack(side="left")
        ttk.Button(row,text="离线查词",command=self.translate).pack(side="left")
        ttk.Button(row,text="重置文本",command=self.reset_text).pack(side="left")
        ttk.Label(root,textvariable=self.status,wraplength=790).pack(anchor="w",padx=18,pady=10)
        root.protocol("WM_DELETE_WINDOW",self.close)

    def end(self):
        self.active=False

    def point(self,x,y,down):
        if not down:
            self.end(); return
        if not self.active:
            self.strokes.append([]); self.active=True
            self.result.set("")
        stroke=self.strokes[-1]
        x,y=int(x),int(y)
        if stroke:
            px,py=stroke[-1]
            if (x, y) == (px, py):
                return
            self.canvas.create_line(px,py,x,y,fill="#91edcf",width=5,capstyle="round",tags="ink")
        else:
            self.canvas.create_oval(x-2,y-2,x+2,y+2,fill="#91edcf",outline="",tags="ink")
        stroke.append((x,y))

    def mask(self):
        return engine.ink_image(self.strokes, SIZE)

    def clear(self):
        self.end();self.strokes.clear();self.canvas.delete("ink");self.result.set("")

    def undo(self):
        kept=self.strokes[:-1];self.clear()
        for stroke in kept:
            for x,y in stroke:self.point(x,y,True)
            self.end()

    def run_job(self, fn, on_result, pending_message):
        if self.busy:
            self.status.set("正在处理上一项任务。")
            return
        self.busy = True
        self.status.set(pending_message)
        future = self.pool.submit(fn)

        def poll():
            if not future.done():
                self.root.after(120, poll)
                return
            self.busy = False
            try:
                self.status.set(on_result(future.result()))
            except Exception as err:
                self.status.set("处理失败：" + str(err)[:180])

        self.root.after(120, poll)

    def predict(self):
        if not self.strokes:
            return self.status.set("请先在画布上写一个英文单词。")
        strokes = tuple(tuple(stroke) for stroke in self.strokes)
        image = engine.ink_image(strokes, SIZE)
        original_text = self.english.get()

        def recognized(candidates):
            if self.english.get() != original_text or self.mask().tobytes() != image.tobytes():
                return "英文栏或笔迹已改动。请重新识别。"
            self.english_field.configure(values=candidates if len(candidates) > 1 else ())
            self.english.set(candidates[0])
            if len(candidates) > 1:
                return "核对拼写，必要时从下拉列表选择候选，再离线查词。"
            return "核对拼写后，点击离线查词。"

        self.run_job(lambda: engine.line_candidates(image, strokes), recognized,
                     "正在识别英文单词。首次使用可能需要下载手写模型。")

    def append_letter(self):
        if not self.strokes:
            return self.status.set("请先写一个英文字母。")
        image = self.mask()

        def recognized(letter):
            if self.mask().tobytes() != image.tobytes():
                return "笔迹已改动。请重新追加字母。"
            self.english_field.configure(values=())
            self.english.set(self.english.get() + letter)
            self.clear()
            return f"已追加 {letter}，请继续写下一个字母。"

        self.run_job(lambda: engine.letter(image), recognized, "正在识别英文字母。")

    def reset_text(self):
        self.english_field.configure(values=())
        self.english.set("")

    def translate(self):
        text = self.english.get().strip()
        if not text:
            return self.status.set("请先识别或输入一个英文单词。")

        def translated(value):
            if self.english.get().strip() != text:
                return "单词已改动。请重新查词。"
            self.result.set(value)
            return "已找到中文释义。"

        self.run_job(lambda: engine.translate(text), translated, "正在查找中文释义。")

    def export(self):
        if not self.strokes:return self.status.set("请先书写。")
        path=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png")])
        if path:ImageOps.invert(self.mask()).save(path)

    def stop(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.end()
        self.pen.reset()
        self.calibration = None
        if self.cam is not None:
            self.cam.release()
            self.cam = None
        if self.hands is not None:
            self.hands.close()
            self.hands = None
        if self.preview is not None:
            self.preview.destroy()
            self.preview = None
            self.preview_image = self.preview_status = self.calibration_button = None
        self.canvas.delete("pointer")

    def close_camera(self):
        self.stop()
        self.status.set("摄像头已关闭，可用鼠标书写。")

    def calibrate_pinch(self):
        if self.calibration is not None:
            self.finish_calibration("已取消校准。")
            return
        self.end()
        self.pen.reset()
        self.calibration = PinchCalibration(time.monotonic())
        self.calibration_button.configure(text="取消校准")
        self.preview_status.configure(text=self.calibration.instruction)

    def finish_calibration(self, message):
        self.calibration = None
        self.calibration_button.configure(text="校准捏合")
        self.status.set(message)
        return message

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

    def camera(self):
        if self.cam is not None:
            self.close_camera()
            return
        try:
            import cv2, mediapipe as mp
            self.cv = cv2
            self.cam = cv2.VideoCapture(0)
            if not self.cam.isOpened():
                raise RuntimeError("无法打开默认摄像头，请检查权限及占用。")
            self.hands = mp.solutions.hands.Hands(max_num_hands=1)
            self.draw_landmarks = mp.solutions.drawing_utils.draw_landmarks
            self.hand_connections = mp.solutions.hands.HAND_CONNECTIONS
            self.preview = tk.Toplevel(self.root)
            self.preview.title("手部追踪 · 空中翻译笔")
            self.preview.protocol("WM_DELETE_WINDOW", self.close_camera)
            self.preview_image = ttk.Label(self.preview)
            self.preview_image.pack()
            controls = ttk.Frame(self.preview, padding=8)
            controls.pack(fill="x")
            self.calibration_button = ttk.Button(controls, text="校准捏合",
                                                 command=self.calibrate_pinch)
            self.calibration_button.pack(side="right")
            self.preview_status = ttk.Label(controls, wraplength=430, padding=(0, 0, 8, 0))
            self.preview_status.pack(side="left", fill="x", expand=True)
            self.status.set("用食指瞄准，轻捏落笔。落笔后，笔尖跟随两指接触点。")
            self.tick()
        except Exception as err:
            self.stop()
            messagebox.showerror("摄像头未启动", str(err))

    def tick(self):
        self.timer = None
        if self.cam is None:
            return
        try:
            ok, frame = self.cam.read()
            if not ok:
                raise RuntimeError("摄像头画面中断")
            frame = self.cv.flip(frame, 1)
            height, width = frame.shape[:2]
            rgb = self.cv.cvtColor(frame, self.cv.COLOR_BGR2RGB)
            output = self.hands.process(rgb)
            now = time.monotonic()
            was_down = self.pen.down
            pose = None
            drawing = False
            if output.multi_hand_landmarks:
                hand = output.multi_hand_landmarks[0]
                world = output.multi_hand_world_landmarks
                pose = measure_hand(hand.landmark, world[0].landmark if world else None,
                                    width, height)
                if pose is not None:
                    self.draw_landmarks(frame, hand, self.hand_connections)

            if self.calibration is not None:
                tracking_status = self.update_calibration(pose, now)
            else:
                drawing = self.pen.update(pose, now)
                if pose is None:
                    tracking_status = "未检测到手"
                elif drawing:
                    tracking_status = "落笔中"
                elif self.pen.armed:
                    tracking_status = "抬笔 · 捏合拇指和食指落笔"
                else:
                    tracking_status = "先松开拇指和食指"

            if was_down != self.pen.down:
                self.end()
            self.canvas.delete("pointer")
            if self.pen.cursor is not None:
                x, y = map(round, self.pen.cursor)
                if drawing:
                    self.point(x, y, True)
                color = "#91edcf" if drawing else "#ffd16f"
                self.canvas.create_oval(x - 7, y - 7, x + 7, y + 7,
                                        outline=color, width=2, tags="pointer")
                preview_cursor = self.pen.cursor / self.pen.extent * (width - 1, height - 1)
                tip_pixel = tuple(map(round, preview_cursor))
                marker = (207, 237, 145) if drawing else (111, 209, 255)
                self.cv.circle(frame, tip_pixel, 9, marker, 2, self.cv.LINE_AA)

            scale = min(1, 640 / width, 480 / height)
            if scale < 1:
                frame = self.cv.resize(frame, (max(1, round(width * scale)),
                                               max(1, round(height * scale))),
                                       interpolation=self.cv.INTER_AREA)
            rgb = self.cv.cvtColor(frame, self.cv.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.preview)
            self.preview_image.configure(image=photo)
            self.preview_image.image = photo
            self.preview_status.configure(text=tracking_status)
            self.timer = self.root.after(20, self.tick)
        except Exception as err:
            self.stop()
            self.status.set(str(err))

    def close(self):
        self.stop();self.pool.shutdown(wait=False,cancel_futures=True);self.root.destroy()

if __name__=="__main__":
    root=tk.Tk();App(root);root.mainloop()
