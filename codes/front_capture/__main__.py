"""python -m front_capture starts a disconnected, synthetic UI."""
from __future__ import annotations

import argparse
import multiprocessing
import sys


def main():
    parser = argparse.ArgumentParser(description='RM75 第一阶段人工辅助采集')
    parser.add_argument('--mode', choices=('demo','check','field'), default='demo')
    args = parser.parse_args()
    if args.mode != 'demo' and sys.platform != 'win32':
        parser.error('现场请用 Windows pi05_client 环境')
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    import tkinter as tk
    from .controller import Controller
    from .field import Field
    from .simulation import Simulation
    from .ui import Window
    controller = Controller(Simulation if args.mode == 'demo' else lambda: Field(args.mode=='field'))
    root = tk.Tk()
    window = Window(root,controller)
    root.mainloop()


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
