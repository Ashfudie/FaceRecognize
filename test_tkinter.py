import tkinter as tk
from tkinter import ttk
import subprocess

def run_script(script_name):
    """运行指定的Python脚本"""
    subprocess.run(["python", script_name])

# 创建主窗口
root = tk.Tk()
root.title("Python Script Launcher")
root.geometry("480x320")  # 设置窗口大小
root.resizable(False, False)  # 锁定窗口大小
root.configure(bg='#f0f0f0')  # 设置背景颜色

# 创建主框架
main_frame = ttk.Frame(root, padding="20")
main_frame.pack(expand=True)

# 按钮样式配置
style = ttk.Style()
style.configure("TButton", font=('Helvetica', 12), padding=6)

# 创建按钮并关联到特定的Python脚本
button1 = ttk.Button(main_frame, text="采集图像", command=lambda: run_script("get_face.py"))
button1.pack(pady=10, fill=tk.X)

button2 = ttk.Button(main_frame, text="提取特征", command=lambda: run_script("get_feature.py"))
button2.pack(pady=10, fill=tk.X)

button3 = ttk.Button(main_frame, text="人脸识别", command=lambda: run_script("recognize.py"))
button3.pack(pady=10, fill=tk.X)

button4 = ttk.Button(main_frame, text="加速识别", command=lambda: run_script("OT_accelerate.py"))
button4.pack(pady=10, fill=tk.X)

# 运行主循环
root.mainloop()
