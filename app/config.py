BASE = 900 

class Config:
    class Tk:
        title = "Aura"
        width = BASE
        height = BASE + 100
        geometry = f"{width}x{height}"
        resizable = (False, False)
        heading_font = ("Arial", 18, "bold")

    class P300:
        width = height = BASE
        rec_width = rec_height = width // 6
        rec_gap = width * 0.06 
        canvas_bg = "gray"
        rec_basic_color = "white"
        rec_stim_color = "blue"
        rec_stim_duration = 5 # seconds
        rec_stim_interval = 5 # seconds
        rec_blink_speed = 0.05 # seconds

    class MI:
        pass
