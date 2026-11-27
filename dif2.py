
import os
import cv2
import numpy as np
import tkinter as tk

from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ==========================================
# SETTINGS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "flowers")
IMAGE_SIZE = (256, 256)
TOP_K = 4

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

COLOR_SPACES = ["GRAYSCALE", "RGB", "CMYK", "HSV"]


# ==========================================
# GLOBAL VARIABLES
# ==========================================

dataset = []
current_image = None
current_space = None

root = tk.Tk()

root.title("Flower Image Similarity System")
root.geometry("1400x900")
root.configure(bg="#eeeeee")


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(image_path):

    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)

    features = {}

    # ---------------- GRAYSCALE ----------------

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hist_gray = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256]
    )

    cv2.normalize(hist_gray, hist_gray)

    features["GRAYSCALE"] = hist_gray

    # ---------------- RGB ----------------

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    hist_rgb = cv2.calcHist(
        [rgb],
        [0, 1, 2],
        None,
        [16, 16, 16],
        [0, 256, 0, 256, 0, 256]
    )

    cv2.normalize(hist_rgb, hist_rgb)

    features["RGB"] = hist_rgb

    # ---------------- CMYK ----------------

    # OpenCV does not directly support CMYK.
    # Convert RGB image to CMYK using Pillow.

    pil_image = Image.fromarray(rgb)

    cmyk = np.array(pil_image.convert("CMYK"))

    hist_cmyk = cv2.calcHist(
        [cmyk],
        [0, 1, 2, 3],
        None,
        [8, 8, 8, 8],
        [0, 256, 0, 256, 0, 256, 0, 256]
    )

    cv2.normalize(hist_cmyk, hist_cmyk)

    features["CMYK"] = hist_cmyk

    # ---------------- HSV ----------------

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist_hsv = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [50, 60],
        [0, 180, 0, 256]
    )

    cv2.normalize(hist_hsv, hist_hsv)

    features["HSV"] = hist_hsv

    return features


# ==========================================
# SIMILARITY CALCULATION
# ==========================================

def calculate_similarity(hist1, hist2):

    distance = cv2.compareHist(
        hist1,
        hist2,
        cv2.HISTCMP_BHATTACHARYYA
    )

    similarity = (1 - distance) * 100

    return max(0, min(100, similarity))


# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset():

    data = []

    if not os.path.isdir(DATASET_PATH):
        raise FileNotFoundError(
            "Dataset folder not found:\n" + DATASET_PATH
        )

    for folder, dirs, files in os.walk(DATASET_PATH):

        for file in files:

            if file.lower().endswith(EXTENSIONS):

                path = os.path.join(folder, file)

                features = extract_features(path)

                if features is not None:

                    data.append({
                        "path": path,
                        "features": features
                    })

    return data


# ==========================================
# IMAGE DISPLAY
# ==========================================

def show_image(path, parent, size=(170, 170)):

    img = Image.open(path).convert("RGB")

    img.thumbnail(size)

    photo = ImageTk.PhotoImage(img)

    label = tk.Label(
        parent,
        image=photo,
        bg="white"
    )

    label.image = photo

    label.pack(pady=5)

    return label


# ==========================================
# HISTOGRAM PLOT
# ==========================================

def plot_histogram(path, parent, color_space):

    image = cv2.imread(path)

    image = cv2.resize(image, IMAGE_SIZE)

    fig, ax = plt.subplots(figsize=(3.3, 2.2))

    if color_space == "GRAYSCALE":

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        hist = cv2.calcHist(
            [gray], [0], None, [256], [0, 256]
        )

        ax.plot(hist, color="black")
        ax.set_title("Grayscale Histogram")

    elif color_space == "RGB":

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        colors = ["red", "green", "blue"]

        for i, color in enumerate(colors):

            hist = cv2.calcHist(
                [rgb], [i], None, [256], [0, 256]
            )

            ax.plot(hist, color=color, label=color)

        ax.legend(fontsize=7)
        ax.set_title("RGB Histogram")

    elif color_space == "CMYK":

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        cmyk = np.array(
            Image.fromarray(rgb).convert("CMYK")
        )

        colors = ["cyan", "magenta", "gold", "black"]
        names = ["Cyan", "Magenta", "Yellow", "Black"]

        for i in range(4):

            hist = cv2.calcHist(
                [cmyk], [i], None, [256], [0, 256]
            )

            ax.plot(
                hist,
                color=colors[i],
                label=names[i]
            )

        ax.legend(fontsize=7)
        ax.set_title("CMYK Histogram")

    elif color_space == "HSV":

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )

        colors = ["red", "green", "blue"]
        names = ["Hue", "Saturation", "Value"]

        for i in range(3):

            hist = cv2.calcHist(
                [hsv], [i], None, [256], [0, 256]
            )

            ax.plot(
                hist,
                color=colors[i],
                label=names[i]
            )

        ax.legend(fontsize=7)
        ax.set_title("HSV Histogram")

    ax.set_xlabel("Bins")
    ax.set_ylabel("Frequency")

    fig.tight_layout()

    canvas = FigureCanvasTkAgg(
        fig,
        master=parent
    )

    canvas.draw()

    canvas.get_tk_widget().pack(fill="both", expand=True)

    plt.close(fig)


# ==========================================
# CLEAR SCREEN
# ==========================================

def clear_screen():

    for widget in root.winfo_children():
        widget.destroy()


# ==========================================
# MAIN PAGE
# ==========================================

def main_page():

    clear_screen()

    root.title("Flower Similarity - Main Page")

    tk.Label(
        root,
        text="FLOWER IMAGE SIMILARITY",
        font=("Arial", 24, "bold"),
        bg="#eeeeee"
    ).pack(pady=35)

    tk.Label(
        root,
        text="Select Color Space",
        font=("Arial", 16),
        bg="#eeeeee"
    ).pack(pady=10)

    buttons_frame = tk.Frame(
        root,
        bg="#eeeeee"
    )

    buttons_frame.pack(pady=30)

    button_colors = {
        "GRAYSCALE": "#555555",
        "RGB": "#d9534f",
        "CMYK": "#337ab7",
        "HSV": "#5cb85c"
    }

    for space in COLOR_SPACES:

        btn = tk.Button(
            buttons_frame,
            text=space,
            width=20,
            height=3,
            font=("Arial", 14, "bold"),
            bg=button_colors[space],
            fg="white",
            command=lambda s=space: search_page(s)
        )

        btn.pack(pady=12)

    tk.Label(
        root,
        text=f"Dataset Images: {len(dataset)}",
        font=("Arial", 12),
        bg="#eeeeee"
    ).pack(pady=15)


# ==========================================
# SEARCH FUNCTION
# ==========================================

def search_similar_images(query_path, color_space):

    query_features = extract_features(query_path)

    if query_features is None:
        return None, None

    results = []

    for item in dataset:

        score = calculate_similarity(
            query_features[color_space],
            item["features"][color_space]
        )

        results.append({
            "path": item["path"],
            "score": score
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return query_features, results[:TOP_K]


# ==========================================
# DISPLAY RESULTS
# ==========================================

def display_results(query_path, color_space):

    if not dataset:
        messagebox.showerror(
            "Error",
            "Dataset is empty."
        )
        return

    query_features, results = search_similar_images(
        query_path,
        color_space
    )

    if results is None:
        messagebox.showerror(
            "Error",
            "Cannot read selected image."
        )
        return

    clear_screen()

    tk.Button(
        root,
        text="← Back to Main Page",
        command=main_page,
        font=("Arial", 11, "bold")
    ).pack(anchor="nw", padx=15, pady=10)

    tk.Label(
        root,
        text=f"{color_space} SIMILARITY RESULTS",
        font=("Arial", 20, "bold"),
        bg="#eeeeee"
    ).pack(pady=10)

    # Scrollable content
    container = tk.Frame(root, bg="#eeeeee")
    container.pack(fill="both", expand=True)

    canvas = tk.Canvas(container, bg="#eeeeee")

    scrollbar = tk.Scrollbar(
        container,
        orient="vertical",
        command=canvas.yview
    )

    scroll_frame = tk.Frame(
        canvas,
        bg="#eeeeee"
    )

    scroll_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")
        )
    )

    window_id = canvas.create_window(
        (0, 0),
        window=scroll_frame,
        anchor="nw"
    )

    canvas.bind(
        "<Configure>",
        lambda e: canvas.itemconfig(
            window_id,
            width=e.width
        )
    )

    canvas.configure(
        yscrollcommand=scrollbar.set
    )

    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    # INPUT IMAGE

    input_frame = tk.LabelFrame(
        scroll_frame,
        text="INPUT IMAGE",
        font=("Arial", 12, "bold"),
        bg="white",
        padx=10,
        pady=10
    )

    input_frame.pack(fill="x", padx=20, pady=10)

    input_inner = tk.Frame(
        input_frame,
        bg="white"
    )

    input_inner.pack()

    show_image(
        query_path,
        input_inner,
        (220, 220)
    )

    plot_histogram(
        query_path,
        input_inner,
        color_space
    )

    # FOUR RESULTS

    tk.Label(
        scroll_frame,
        text="TOP 4 SIMILAR IMAGES",
        font=("Arial", 15, "bold"),
        bg="#eeeeee"
    ).pack(pady=15)

    results_frame = tk.Frame(
        scroll_frame,
        bg="#eeeeee"
    )

    results_frame.pack(pady=10)

    for index, result in enumerate(results):

        card = tk.LabelFrame(
            results_frame,
            text=f"RESULT {index + 1}",
            font=("Arial", 11, "bold"),
            bg="white",
            padx=8,
            pady=8
        )

        card.grid(
            row=0,
            column=index,
            padx=8,
            pady=8,
            sticky="n"
        )

        show_image(
            result["path"],
            card,
            (180, 180)
        )

        tk.Label(
            card,
            text=os.path.basename(result["path"]),
            bg="white",
            wraplength=170
        ).pack(pady=4)

        tk.Label(
            card,
            text=f"Similarity: {result['score']:.2f}%",
            font=("Arial", 11, "bold"),
            fg="green",
            bg="white"
        ).pack(pady=5)

        # Histogram
        histogram_frame = tk.LabelFrame(
            card,
            text=f"{color_space} Histogram",
            bg="white"
        )

        histogram_frame.pack(pady=5)

        plot_histogram(
            result["path"],
            histogram_frame,
            color_space
        )


# ==========================================
# SEARCH PAGE
# ==========================================

def search_page(color_space):

    clear_screen()

    root.title(f"{color_space} Image Search")

    tk.Button(
        root,
        text="← Back to Main Page",
        command=main_page,
        font=("Arial", 11, "bold")
    ).pack(anchor="nw", padx=15, pady=10)

    tk.Label(
        root,
        text=f"{color_space} IMAGE SEARCH",
        font=("Arial", 22, "bold"),
        bg="#eeeeee"
    ).pack(pady=30)

    tk.Label(
        root,
        text="Select an image to find the 4 most similar flowers",
        font=("Arial", 13),
        bg="#eeeeee"
    ).pack(pady=15)

    tk.Button(
        root,
        text="SELECT IMAGE",
        font=("Arial", 14, "bold"),
        bg="#4CAF50",
        fg="white",
        padx=30,
        pady=15,
        command=lambda: select_image(color_space)
    ).pack(pady=30)


# ==========================================
# SELECT IMAGE
# ==========================================

def select_image(color_space):

    path = filedialog.askopenfilename(
        title="Select Flower Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")
        ]
    )

    if path:

        display_results(
            path,
            color_space
        )


# ==========================================
# START PROGRAM
# ==========================================

try:

    dataset = load_dataset()

    print("Dataset loaded:", len(dataset))

    main_page()

except Exception as error:

    messagebox.showerror(
        "Dataset Error",
        str(error)
    )

    root.destroy()


root.mainloop()
