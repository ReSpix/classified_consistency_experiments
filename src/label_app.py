from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import pandas as pd
from PIL import Image, ImageTk


LABEL_GROUPS = (
    ("exterior", ("clean", "light_damage", "heavy_damage")),
    ("exterior_crop", ("clean", "light_damage", "heavy_damage")),
    ("interior", ("clean", "damage", "garbage")),
    ("", ("document", "screenshot")),
    ("", ("engine", "unrelated")),
)
CSV_COLUMNS = ["path", "label", "refined_label"]


class ImageLabelingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Labeling Tool")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 600)

        self.image_dir = None
        self.csv_path = None
        self.df = pd.DataFrame(columns=CSV_COLUMNS)
        self.image_files = []
        self.current_index = 0
        self.photo = None
        self.current_image = None
        self.resize_job = None

        self.create_widgets()
        self.select_folder()

    def create_widgets(self):
        self.root.rowconfigure(1, weight=1)
        self.root.columnconfigure(0, weight=1)

        self.info_frame = tk.Frame(self.root, height=70)
        self.info_frame.grid(row=0, column=0, sticky="ew")
        self.info_frame.grid_propagate(False)
        self.info_label = tk.Label(
            self.info_frame, text="Select image folder", font=("Arial", 14)
        )
        self.info_label.pack(expand=True)
        self.folder_button = tk.Button(
            self.info_frame, text="Choose folder", command=self.select_folder
        )
        self.folder_button.place(relx=0.98, rely=0.5, anchor="e")

        self.content_frame = tk.Frame(self.root)
        self.content_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)
        self.content_frame.rowconfigure(0, weight=1)
        self.content_frame.columnconfigure(0, weight=1)
        self.content_frame.columnconfigure(1, weight=0)

        self.image_frame = tk.Frame(self.content_frame, bg="gray20")
        self.image_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.image_label = tk.Label(self.image_frame, bg="gray20")
        self.image_label.pack(fill=tk.BOTH, expand=True)
        self.image_frame.bind("<Configure>", self.schedule_image_resize)

        self.button_frame = tk.Frame(self.content_frame, width=470)
        self.button_frame.grid(row=0, column=1, sticky="ns")
        self.button_frame.grid_propagate(False)

        colors = {
            "clean": "lightgreen",
            "light_damage": "khaki",
            "heavy_damage": "salmon",
            "damage": "salmon",
            "garbage": "lightgray",
            "engine": "lightblue",
            "unrelated": "lightgray",
            "document": "khaki",
            "screenshot": "lightblue",
        }
        for group_name, refined_labels in LABEL_GROUPS:
            group_frame = tk.Frame(
                self.button_frame, bd=1, relief=tk.GROOVE, padx=6, pady=6
            )
            group_frame.pack(fill=tk.X, pady=5)

            if group_name:
                tk.Label(
                    group_frame, text=group_name, font=("Arial", 12, "bold")
                ).pack(anchor="w", pady=(0, 4))

            buttons_frame = tk.Frame(group_frame)
            buttons_frame.pack(fill=tk.X)
            for refined_label in refined_labels:
                label = (
                    f"{group_name}/{refined_label}" if group_name else refined_label
                )
                tk.Button(
                    buttons_frame,
                    text=refined_label,
                    font=("Arial", 11, "bold"),
                    width=13,
                    height=2,
                    bg=colors[refined_label],
                    command=lambda value=label: self.label_image(value),
                ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        navigation_frame = tk.Frame(self.button_frame)
        navigation_frame.pack(fill=tk.X, pady=(12, 0))
        self.back_button = tk.Button(
            navigation_frame, text="Back", command=self.go_back, state=tk.DISABLED
        )
        self.back_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.forward_button = tk.Button(
            navigation_frame,
            text="Forward",
            command=self.go_forward,
            state=tk.DISABLED,
        )
        self.forward_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    def load_dataframe(self):
        if not self.csv_path.exists():
            self.df = pd.DataFrame(columns=CSV_COLUMNS)
            return

        existing_df = pd.read_csv(self.csv_path)
        if not set(CSV_COLUMNS).issubset(existing_df.columns):
            raise ValueError(
                f"{self.csv_path.name} must contain columns: "
                f"{', '.join(CSV_COLUMNS)}. Rename or convert the existing file "
                "before starting a new labeling session."
            )
        self.df = existing_df[CSV_COLUMNS].copy()

    def save_dataframe(self):
        self.df.to_csv(self.csv_path, index=False, encoding="utf-8")

    def select_folder(self):
        folder = filedialog.askdirectory(title="Select folder with images")
        if not folder:
            return

        self.image_dir = Path(folder).resolve()
        self.csv_path = self.image_dir / "labels.csv"

        try:
            self.load_dataframe()
        except (OSError, ValueError, pd.errors.ParserError) as error:
            messagebox.showerror("Invalid labels file", str(error))
            return

        self.image_files = sorted(self.image_dir.rglob("*.jpg"))
        if not self.image_files:
            messagebox.showwarning("Warning", "No JPG images found!")
            return

        labeled_paths = set(self.df["path"].dropna().astype(str))
        self.current_index = next(
            (
                i
                for i, path in enumerate(self.image_files)
                if path.relative_to(self.image_dir).as_posix() not in labeled_paths
            ),
            len(self.image_files),
        )
        self.show_image()

    def labeled_indices(self):
        labeled_paths = set(self.df["path"].dropna().astype(str))
        return [
            i
            for i, image_path in enumerate(self.image_files)
            if image_path.relative_to(self.image_dir).as_posix() in labeled_paths
        ]

    def first_unlabeled_index(self):
        labeled_paths = set(self.df["path"].dropna().astype(str))
        return next(
            (
                i
                for i, image_path in enumerate(self.image_files)
                if image_path.relative_to(self.image_dir).as_posix()
                not in labeled_paths
            ),
            None,
        )

    def next_forward_index(self):
        first_unlabeled = self.first_unlabeled_index()
        if first_unlabeled is not None and self.current_index >= first_unlabeled:
            return None

        candidates = [
            index for index in self.labeled_indices() if index > self.current_index
        ]
        if first_unlabeled is not None:
            candidates.append(first_unlabeled)
        return min(candidates) if candidates else None

    def update_navigation(self):
        labeled = self.labeled_indices()
        previous = any(index < self.current_index for index in labeled)
        following = self.next_forward_index() is not None
        self.back_button.config(state=tk.NORMAL if previous else tk.DISABLED)
        self.forward_button.config(state=tk.NORMAL if following else tk.DISABLED)

    def go_back(self):
        previous_indices = [
            index
            for index in self.labeled_indices()
            if index < self.current_index
        ]
        if previous_indices:
            self.current_index = previous_indices[-1]
            self.show_image()

    def go_forward(self):
        next_index = self.next_forward_index()
        if next_index is not None:
            self.current_index = next_index
            self.show_image()

    def schedule_image_resize(self, _event=None):
        if self.current_image is None:
            return
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(100, self.resize_image)

    def resize_image(self):
        self.resize_job = None
        if self.current_image is None:
            return

        max_width = self.image_frame.winfo_width()
        max_height = self.image_frame.winfo_height()
        if max_width <= 1 or max_height <= 1:
            return

        image = self.current_image.copy()
        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.config(image=self.photo)

    def show_image(self):
        self.update_navigation()
        if self.current_index >= len(self.image_files):
            self.current_image = None
            self.image_label.config(image="")
            self.info_label.config(text="All images have been labeled!")
            messagebox.showinfo("Finished", "All images have been labeled!")
            return

        image_path = self.image_files[self.current_index]
        with Image.open(image_path) as image:
            self.current_image = image.convert("RGB")

        relative_path = image_path.relative_to(self.image_dir).as_posix()
        matching_rows = self.df[self.df["path"] == relative_path]
        if matching_rows.empty:
            current_label = "not labeled"
        else:
            row = matching_rows.iloc[-1]
            label = str(row["label"]) if pd.notna(row["label"]) else ""
            refined_label = (
                str(row["refined_label"])
                if pd.notna(row["refined_label"])
                else "none"
            )
            current_label = (
                f"{label}/{refined_label}"
                if refined_label.lower() != "none"
                else label
            )
        self.info_label.config(
            text=(
                f"Image {self.current_index + 1} / {len(self.image_files)}\n"
                f"{relative_path}\n"
                f"Label: {current_label}"
            )
        )
        self.resize_image()

    def label_image(self, selected_label):
        if self.current_index >= len(self.image_files):
            return

        image_path = self.image_files[self.current_index]
        relative_path = image_path.relative_to(self.image_dir).as_posix()
        label, separator, refined_label = selected_label.partition("/")
        new_row = pd.DataFrame(
            [
                {
                    "path": relative_path,
                    "label": label,
                    "refined_label": refined_label if separator else "none",
                }
            ],
            columns=CSV_COLUMNS,
        )
        previous_df = self.df
        existing_rows = self.df["path"] == relative_path
        if existing_rows.any():
            self.df = self.df.copy()
            self.df.loc[existing_rows, ["label", "refined_label"]] = [
                new_row.iloc[0]["label"],
                new_row.iloc[0]["refined_label"],
            ]
        else:
            self.df = pd.concat([self.df, new_row], ignore_index=True)
        try:
            self.save_dataframe()
        except OSError as error:
            self.df = previous_df
            messagebox.showerror("Could not save labels", str(error))
            return

        if existing_rows.any():
            self.show_image()
            return

        labeled_paths = set(self.df["path"].dropna().astype(str))
        self.current_index = next(
            (
                index
                for index in range(self.current_index + 1, len(self.image_files))
                if self.image_files[index]
                .relative_to(self.image_dir)
                .as_posix()
                not in labeled_paths
            ),
            len(self.image_files),
        )
        self.show_image()


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageLabelingApp(root)
    root.mainloop()
