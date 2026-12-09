import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import pandas as pd
from pathlib import Path


class ImageLabelingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Labeling Tool")
        self.root.geometry("1100x800")
        self.root.minsize(800, 600)

        self.image_dir = None
        self.csv_path = None

        self.image_files = []
        self.current_index = 0
        self.photo = None

        self.create_widgets()

        self.select_folder()

    def create_widgets(self):

        # Верхняя область: информация
        self.info_frame = tk.Frame(self.root, height=70)
        self.info_frame.pack(side=tk.TOP, fill=tk.X)
        self.info_frame.pack_propagate(False)

        self.info_label = tk.Label(
            self.info_frame, text="Select image folder", font=("Arial", 14)
        )
        self.info_label.pack(expand=True)

        # Центральная область: изображение
        self.image_frame = tk.Frame(self.root, bg="gray20")
        self.image_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.image_label = tk.Label(self.image_frame, bg="gray20")
        self.image_label.pack(fill=tk.BOTH, expand=True)

        # Нижняя область: кнопки фиксированной высоты
        self.button_frame = tk.Frame(self.root, height=110)
        self.button_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.button_frame.pack_propagate(False)

        self.whole_button = tk.Button(
            self.button_frame,
            text="WHOLE",
            font=("Arial", 16, "bold"),
            width=15,
            height=2,
            bg="lightgreen",
            command=lambda: self.label_image("whole"),
        )
        self.whole_button.place(relx=0.2, rely=0.5, anchor="center")

        self.damage_button = tk.Button(
            self.button_frame,
            text="DAMAGE",
            font=("Arial", 16, "bold"),
            width=15,
            height=2,
            bg="salmon",
            command=lambda: self.label_image("damage"),
        )
        self.damage_button.place(relx=0.5, rely=0.5, anchor="center")

        self.unrelated_button = tk.Button(
            self.button_frame,
            text="UNRELATED",
            font=("Arial", 16, "bold"),
            width=15,
            height=2,
            bg="lightblue",
            command=lambda: self.label_image("unrelated"),
        )
        self.unrelated_button.place(relx=0.8, rely=0.5, anchor="center")

        # Выбор папки
        self.folder_button = tk.Button(
            self.root, text="Choose folder", command=self.select_folder
        )
        self.folder_button.place(relx=0.98, rely=0.02, anchor="ne")

    def load_dataframe(self):

        if self.csv_path.exists():
            self.df = pd.read_csv(self.csv_path)
        else:
            self.df = pd.DataFrame(columns=["path", "class"])

    def save_dataframe(self):

        self.df.to_csv(self.csv_path, index=False, encoding="utf-8")

    def select_folder(self):

        folder = filedialog.askdirectory(title="Select folder with images")

        if not folder:
            return

        self.image_dir = Path(folder).resolve()

        # CSV находится в выбранной директории
        self.csv_path = self.image_dir / "labels.csv"

        self.load_dataframe()

        # Рекурсивный поиск jpg
        self.image_files = sorted(self.image_dir.rglob("*.jpg"))

        if not self.image_files:
            messagebox.showwarning("Warning", "No JPG images found!")
            return

        # Относительные пути уже размеченных изображений
        labeled_paths = set(self.df["path"].dropna().astype(str))

        # Находим первое неразмеченное фото
        self.current_index = next(
            (
                i
                for i, path in enumerate(self.image_files)
                if path.relative_to(self.image_dir).as_posix() not in labeled_paths
            ),
            len(self.image_files),
        )

        self.show_image()

    def show_image(self):

        if self.current_index >= len(self.image_files):
            self.image_label.config(image="")
            self.info_label.config(text="All images have been labeled!")

            messagebox.showinfo("Finished", "All images have been labeled!")
            return

        image_path = self.image_files[self.current_index]

        image = Image.open(image_path).convert("RGB")

        # Получаем доступную область для изображения
        self.root.update_idletasks()

        max_width = self.image_frame.winfo_width()
        max_height = self.image_frame.winfo_height()

        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)

        self.photo = ImageTk.PhotoImage(image)

        self.image_label.config(image=self.photo)

        relative_path = image_path.relative_to(self.image_dir).as_posix()

        self.info_label.config(
            text=(
                f"Image {self.current_index + 1} "
                f"/ {len(self.image_files)}\n"
                f"{relative_path}"
            )
        )

    def label_image(self, image_class):

        if self.current_index >= len(self.image_files):
            return

        image_path = self.image_files[self.current_index]

        # Путь относительно выбранной директории
        relative_path = image_path.relative_to(self.image_dir).as_posix()

        new_row = pd.DataFrame([{"path": relative_path, "class": image_class}])

        self.df = pd.concat([self.df, new_row], ignore_index=True)

        # Сохраняем сразу после разметки
        self.save_dataframe()

        self.current_index += 1

        self.show_image()


if __name__ == "__main__":
    root = tk.Tk()

    app = ImageLabelingApp(root)

    root.mainloop()
