import tkinter as tk
from tkinter import ttk

from logic import Logic

class PageInit(ttk.Frame):
    def __init__(self, parent, logic):
        super().__init__(parent)
        self.label = ttk.Label(self, text="Welcome to Aura!")
        self.label.grid(row=0, column=0, padx=10, pady=10)
        self.button = ttk.Button(self, text="Go to Page 1", command=lambda: parent.update_page(Page1))
        self.button.grid(row=1, column=0, padx=10, pady=10)

class Page1(ttk.Frame):
    def __init__(self, parent, logic):
        super().__init__(parent)
        self.label = ttk.Label(self, text="This is Page 1")
        self.label.grid(row=0, column=0, padx=10, pady=10)
        self.button = ttk.Button(self, text="Go to PageInit", command=lambda: parent.update_page(PageInit))
        self.button.grid(row=1, column=0, padx=10, pady=10)

class App(tk.Tk):
    def __init__(self, logic):
        super().__init__()
        self.logic = logic
        self.title("Aura")
        self.geometry("800x600")
        self.pages_cache = {}
        self.update_page(PageInit)

        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(2, weight=1)

    def update_page(self, page_class):
        page = self.pages_cache.get(page_class)
        if page is None:
            page = page_class(self, self.logic)
            page.grid(row=1, column=1, sticky="nsew")
            self.pages_cache[page_class] = page
        page.tkraise() # Raise the frame to the top

if __name__ == "__main__":
    logic = Logic()
    app = App(logic)
    app.mainloop()
