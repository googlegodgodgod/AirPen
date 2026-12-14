空中翻译笔｜英文单词版
Windows：完整解压到可写目录后双击 start.bat。脚本优先复用项目的 .venv，其次用项目内的 .airpen-python311 创建 .venv。若只有自己的 Python 3.11 环境，可先激活该环境，再从同一个终端运行 start.bat。首次安装依赖需要联网，可能耗时数分钟。
其他系统：Python 3.11（含 Tk），在项目目录运行 python -m pip install -r requirements.txt，再运行 python app.py。
逐字母书写｜每次写一个英文字母，点击「追加字母」自动清空画布，然后继续写。字母会追加到英文栏，合并大小写并输出小写。
单词识别｜在画布上写一个英文单词，点击「识别单词」。可从英文栏右侧的下拉菜单选择识别候选，也可直接编辑或输入拼写。点击「离线查词」查看对应的中文释义。
摄像头｜点击「开关摄像头」查看镜像画面和手部关键点。点击预览中的「校准捏合」，按提示先分开拇指和食指，再轻碰指尖。程序会记住这次校准。用食指瞄准，轻捏落笔，笔尖跟随两指接触点。圆圈标记实际笔尖位置，黄色表示抬笔，绿色表示书写。关闭预览会关闭摄像头。没有摄像头也能用鼠标拖动试写。导出笔迹保存白底黑字 PNG。
模型｜逐字识别使用 EMNIST Letters 训练的 letters_cnn.pt，缺少新权重时复用旧的 letters.npz。单词识别优先用本机的 TrOCR Base，结合笔画顺序、字距和逐字证据排序候选。缺少本机 Base 权重时使用 TrOCR Small。两个 TrOCR 模型都在 IAM 英文手写数据上微调过。
离线查词｜SQLite 在本地词库 ecdict.sqlite3 中按拼写查找中文释义，保留词典提供的多个意思。查词时一次输入一个英文单词，也支持带连字符或撇号的单词。复制项目时包含 ecdict.sqlite3 和 ECDICT-LICENSE.txt。若要重建词库，在 Python 3.11 环境中运行 python word_dictionary.py，并传入 ECDICT 的 ecdict.csv。
训练复现｜在 Python 3.11 虚拟环境中运行 python -m pip install pyarrow==19.0.1，再运行 python train_emnist.py。脚本使用固定版本的 EMNIST Letters、独立的训练和测试划分以及固定随机种子。已有数据时可指定 --data，输出路径可通过 --output 指定，默认保存为 letters_cnn.pt。
数据来源｜https://www.nist.gov/itl/products-and-services/emnist-dataset 与 https://huggingface.co/datasets/tanganke/emnist_letters
手写 OCR｜https://huggingface.co/microsoft/trocr-base-handwritten 与 https://huggingface.co/microsoft/trocr-small-handwritten
离线英汉词库｜https://github.com/skywind3000/ECDICT （MIT 许可证）
