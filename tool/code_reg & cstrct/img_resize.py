"""按指定的像素宽高缩放单张图片。"""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2

if __package__:
    from .img_rotate import IMAGE_SUFFIXES, RotationOptions, atomic_write, encode_image, read_image
else:
    from img_rotate import IMAGE_SUFFIXES, RotationOptions, atomic_write, encode_image, read_image


INPUT_FILE_TYPES = (("图像文件", tuple(f"*{suffix}" for suffix in sorted(IMAGE_SUFFIXES))),)
OUTPUT_FILE_TYPES = (
    ("PNG", ("*.png",)),
    ("JPEG", ("*.jpg", "*.jpeg")),
    ("TIFF", ("*.tif", "*.tiff")),
)
OUTPUT_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def save_resized_image(image, source: Path, destination: Path, width: int, height: int) -> None:
    if width < 1 or height < 1:
        raise ValueError("目标宽度和高度必须是正整数。")
    if destination.resolve() == source.resolve():
        raise ValueError("请选择与原图不同的输出文件名。")
    suffix = destination.suffix.lower()
    if suffix not in OUTPUT_SUFFIXES:
        raise ValueError("请选择 PNG、JPEG 或 TIFF 格式。")

    original_height, original_width = image.shape[:2]
    if (width, height) != (original_width, original_height):
        interpolation = (
            cv2.INTER_AREA if width <= original_width and height <= original_height else cv2.INTER_LINEAR
        )
        image = cv2.resize(image, (width, height), interpolation=interpolation)
    atomic_write(destination, encode_image(image, suffix, RotationOptions()))


def main() -> None:
    root = tk.Tk()
    root.title("单张图片缩放")
    root.resizable(False, False)

    source = None
    image = None
    source_info = tk.StringVar(root, "请选择图片")
    target_width = tk.StringVar(root)
    target_height = tk.StringVar(root)

    def choose_image() -> None:
        nonlocal source, image
        filename = filedialog.askopenfilename(parent=root, title="选择图片", filetypes=INPUT_FILE_TYPES)
        if not filename:
            return
        try:
            selected = Path(filename)
            selected_image = read_image(selected)
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror("读取失败", str(error), parent=root)
            return
        source, image = selected, selected_image
        height, width = image.shape[:2]
        source_info.set(f"{source.name}\n原图尺寸 {width} × {height} 像素")
        target_width.set(str(width))
        target_height.set(str(height))
        width_entry.focus_set()
        width_entry.selection_range(0, tk.END)
        save_button.state(["!disabled"])

    def save_image() -> None:
        if source is None:
            return
        try:
            width, height = int(target_width.get()), int(target_height.get())
            if width < 1 or height < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("尺寸无效", "目标宽度和高度必须是正整数。", parent=root)
            return

        suffix = source.suffix.lower()
        if suffix not in OUTPUT_SUFFIXES:
            suffix = ".png"
        filename = filedialog.asksaveasfilename(
            parent=root, title="保存缩放图", filetypes=OUTPUT_FILE_TYPES, defaultextension=suffix,
            initialdir=source.parent, initialfile=f"{source.stem}_{width}x{height}{suffix}",
        )
        if not filename:
            return
        try:
            save_resized_image(image, source, Path(filename), width, height)
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror("保存失败", str(error), parent=root)
            return
        messagebox.showinfo("保存完成", f"已保存 {width} × {height} 像素的图片\n{filename}", parent=root)

    form = ttk.Frame(root, padding=16)
    form.grid(sticky="nsew")
    ttk.Button(form, text="选择图片…", command=choose_image).grid(row=0, columnspan=2, sticky="w")
    ttk.Label(form, textvariable=source_info, wraplength=300).grid(row=1, columnspan=2, sticky="w", pady=(8, 12))
    ttk.Label(form, text="目标宽度（像素）").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=4)
    width_entry = ttk.Entry(form, textvariable=target_width, width=14)
    width_entry.grid(row=2, column=1, sticky="w")
    ttk.Label(form, text="目标高度（像素）").grid(row=3, column=0, sticky="w", pady=4)
    ttk.Entry(form, textvariable=target_height, width=14).grid(row=3, column=1, sticky="w")
    save_button = ttk.Button(form, text="保存缩放图…", command=save_image, state="disabled")
    save_button.grid(row=4, columnspan=2, sticky="w", pady=(12, 0))
    root.mainloop()


if __name__ == "__main__":
    main()
