import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import librosa
import soundfile as sf
import pyaudio
import os
import threading
import time

class AudioPlayer:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.is_playing = False
        self.current_position = 0
        self.audio_data = None
        self.sample_rate = None
        self.playlist = []
        self.current_track = 0
        self.gains = [1.0, 1.0, 1.0, 1.0]
        self.stop_flag = False
        self.pause_flag = False
        self.visualization_buffer = np.array([]) # Buffer for real-time visualization
        self.buffer_size = 4096 # Number of samples to keep in the buffer for visualization (adjust as needed)

    def load_audio(self, file_path):
        try:
            self.audio_data, self.sample_rate = librosa.load(file_path, sr=None)
            if len(self.audio_data.shape) > 1:  # Convert to mono if stereo
                self.audio_data = np.mean(self.audio_data, axis=1)
            self.current_position = 0
            self.visualization_buffer = np.array([]) # Clear buffer on new load
            return self.audio_data, self.sample_rate
        except Exception as e:
            messagebox.showerror("Error Loading Audio", f"Could not load audio file: {e}")
            self.audio_data = None
            self.sample_rate = None
            return None, None

    def apply_equalizer(self, audio_data, gains):
        processed_audio = np.zeros_like(audio_data)

        # A simplified approach for applying gains to overall signal.
        # For a true equalizer, you would use more sophisticated filtering (e.g., IIR/FIR filters
        # for specific frequency bands). This approach applies a weighted sum.
        # It's a compromise for real-time performance without complex filter design.
        total_gain = sum(gains) / len(gains) # Average gain for a simple blending effect
        processed_audio = audio_data * total_gain

        # Normalize to prevent clipping, ensuring output stays within valid range [-1.0, 1.0]
        processed_audio = np.clip(processed_audio, -1.0, 1.0)
        return processed_audio

    def play(self):
        if self.audio_data is None:
            messagebox.showinfo("No Audio", "Please load an audio file first or select from playlist.")
            return

        self.stop_flag = False
        self.pause_flag = False
        self.is_playing = True

        def callback(in_data, frame_count, time_info, status):
            if self.stop_flag:
                return (None, pyaudio.paComplete)

            if self.pause_flag:
                return (b'\x00' * frame_count * 4, pyaudio.paContinue)

            start_pos = self.current_position
            end_pos = start_pos + frame_count
            
            # Check if we've reached the end of the audio
            if start_pos >= len(self.audio_data):
                self.stop_flag = True # Signal end of playback
                return (b'\x00' * frame_count * 4, pyaudio.paComplete) # Return silence and signal completion

            chunk = self.audio_data[start_pos:min(end_pos, len(self.audio_data))]
            
            # If the chunk is shorter than frame_count (at the end of the file), pad with zeros
            if len(chunk) < frame_count:
                padding = np.zeros(frame_count - len(chunk), dtype=chunk.dtype)
                chunk = np.concatenate((chunk, padding))
                self.stop_flag = True # Also signal stop when near the end

            processed_chunk = self.apply_equalizer(chunk, self.gains)

            # Update the visualization buffer
            self.visualization_buffer = np.concatenate((self.visualization_buffer, processed_chunk))
            if len(self.visualization_buffer) > self.buffer_size:
                self.visualization_buffer = self.visualization_buffer[-self.buffer_size:]

            self.current_position += frame_count
            return (processed_chunk.astype(np.float32).tobytes(), pyaudio.paContinue)

        if self.stream: # Close previous stream if it exists
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None

        try:
            self.stream = self.p.open(format=pyaudio.paFloat32,
                                      channels=1,
                                      rate=self.sample_rate,
                                      output=True,
                                      stream_callback=callback)
            self.stream.start_stream()
        except Exception as e:
            messagebox.showerror("Playback Error", f"Could not start audio stream: {e}")
            self.is_playing = False


    def stop(self):
        self.stop_flag = True
        self.is_playing = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        self.current_position = 0
        self.visualization_buffer = np.array([]) # Clear buffer on stop

    def pause(self):
        if self.is_playing:
            self.pause_flag = not self.pause_flag
            self.is_playing = not self.pause_flag # Update is_playing state based on pause_flag

    def seek(self, position):
        if self.audio_data is not None:
            new_position_samples = int(position * len(self.audio_data))
            # Ensure new_position_samples is within bounds
            self.current_position = max(0, min(new_position_samples, len(self.audio_data) - 1))

            was_playing = self.is_playing and not self.pause_flag
            if was_playing:
                self.stop()
            self.visualization_buffer = np.array([]) # Clear buffer on seek
            if was_playing:
                self.play()


    def update_gains(self, gains):
        self.gains = gains

    def add_to_playlist(self, file_path):
        if file_path and os.path.exists(file_path):
            if file_path not in self.playlist: # Avoid adding duplicates
                self.playlist.append(file_path)
            return True
        return False

    def next_track(self):
        if self.playlist:
            self.stop()
            self.current_track = (self.current_track + 1) % len(self.playlist)
            self.load_audio(self.playlist[self.current_track])
            self.play()

    def prev_track(self):
        if self.playlist:
            self.stop()
            self.current_track = (self.current_track - 1 + len(self.playlist)) % len(self.playlist) # Handles negative modulo correctly
            self.load_audio(self.playlist[self.current_track])
            self.play()

    def get_visualization_data(self):
        return self.visualization_buffer

class AudioEqualizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced Audio Equalizer")
        self.player = AudioPlayer()

        self.fig, self.ax = None, None # For visualization
        self.line = None # For visualization
        self.canvas = None # Reference to the Matplotlib canvas

        self.create_widgets()
        self.setup_updater()
        self.setup_realtime_plot() # Setup the plot when the app starts

    def create_widgets(self):
        # Frame for File Selection and Playlist
        file_playlist_frame = tk.LabelFrame(self.root, text="Audio Files & Playlist", padx=10, pady=10)
        file_playlist_frame.grid(row=0, column=0, columnspan=2, sticky='ew', padx=10, pady=10)

        tk.Label(file_playlist_frame, text="Input Audio File:").grid(row=0, column=0, sticky='w')
        self.entry = tk.Entry(file_playlist_frame, width=60)
        self.entry.grid(row=0, column=1, padx=5, pady=5)
        tk.Button(file_playlist_frame, text="Browse", command=self.open_file).grid(row=0, column=2, padx=5, pady=5)
        tk.Button(file_playlist_frame, text="Add to Playlist", command=self.add_to_playlist).grid(row=0, column=3, padx=5, pady=5)

        tk.Label(file_playlist_frame, text="Playlist:").grid(row=1, column=0, sticky='nw', pady=5)
        self.playlist_box = tk.Listbox(file_playlist_frame, height=6, width=80)
        self.playlist_box.grid(row=1, column=1, columnspan=3, pady=5, sticky='ew')
        self.playlist_box.bind('<<ListboxSelect>>', self.playlist_select)

        # Frame for Equalizer Bands
        eq_frame = tk.LabelFrame(self.root, text="Equalizer Bands", padx=10, pady=10)
        eq_frame.grid(row=1, column=0, sticky='nsew', padx=10, pady=10)

        self.band_vars = []
        band_labels = ["Bass (60Hz)", "Midrange (250Hz)", "Upper Mid (2kHz)", "Treble (6kHz)"]
        for i, label_text in enumerate(band_labels):
            tk.Label(eq_frame, text=label_text).grid(row=i, column=0, sticky='w', pady=2)
            var = tk.DoubleVar(value=1.0)
            slider = tk.Scale(eq_frame, from_=0.0, to=2.0, resolution=0.1,
                             orient=tk.HORIZONTAL, variable=var, length=250, # Set a fixed length
                             command=lambda v, idx=i: self.update_equalizer())
            slider.grid(row=i, column=1, sticky='ew', padx=5, pady=2)
            self.band_vars.append(var)

        # Frame for Controls (Seek Bar, Time, Playback Buttons)
        controls_frame = tk.LabelFrame(self.root, text="Playback Controls", padx=10, pady=10)
        controls_frame.grid(row=2, column=0, columnspan=2, sticky='ew', padx=10, pady=10)

        # Seek Bar
        self.seek_var = tk.DoubleVar()
        self.seek_bar = ttk.Scale(controls_frame, from_=0, to=100, orient=tk.HORIZONTAL,
                                 variable=self.seek_var, command=self.on_seek)
        self.seek_bar.grid(row=0, column=0, columnspan=4, sticky='ew', pady=5, padx=5)

        # Time Display
        self.time_label = tk.Label(controls_frame, text="00:00 / 00:00", font=("Helvetica", 10))
        self.time_label.grid(row=1, column=0, columnspan=4, pady=2)

        # Control Buttons
        button_frame = tk.Frame(controls_frame)
        button_frame.grid(row=2, column=0, columnspan=4, pady=10)

        tk.Button(button_frame, text="⏮ Prev", command=self.prev_track, width=8).pack(side=tk.LEFT, padx=5)
        self.play_pause_button = tk.Button(button_frame, text="⏯ Play", command=self.toggle_play, width=8)
        self.play_pause_button.pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="⏹ Stop", command=self.stop, width=8).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="⏭ Next", command=self.next_track, width=8).pack(side=tk.LEFT, padx=5)

        # Frame for Real-time Visualization
        visualization_frame = tk.LabelFrame(self.root, text="Real-time Waveform", padx=5, pady=5)
        visualization_frame.grid(row=1, column=1, sticky='nsew', padx=10, pady=10) # Positioned next to EQ
        
        # Configure grid weights to allow frames to expand
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=2) # Visualization panel can take more space

        # Matplotlib Figure and Canvas (initialized in setup_realtime_plot)
        # We will embed the canvas directly here
        self.fig, self.ax = plt.subplots(figsize=(6, 3)) # Adjust figsize as needed
        self.ax.set_title('Real-time Audio Waveform')
        self.ax.set_xlabel('Samples')
        self.ax.set_ylabel('Amplitude')
        self.ax.set_xlim(0, self.player.buffer_size)
        self.ax.set_ylim(-1.0, 1.0) # Assuming audio is normalized between -1 and 1
        self.ax.tick_params(axis='x', labelsize=8) # Smaller x-axis labels
        self.ax.tick_params(axis='y', labelsize=8) # Smaller y-axis labels
        self.ax.grid(True, linestyle=':', alpha=0.6) # Add a subtle grid

        self.line, = self.ax.plot(np.zeros(self.player.buffer_size), color='dodgerblue', linewidth=1.0) # Initialize an empty line

        self.canvas = FigureCanvasTkAgg(self.fig, master=visualization_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        # Optional: Matplotlib Toolbar (can be helpful for debugging/interaction)
        # toolbar = NavigationToolbar2Tk(self.canvas, visualization_frame)
        # toolbar.update()
        # self.canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=1)


    def setup_updater(self):
        # This thread updates the seek bar and time display
        def update_gui_loop():
            while True:
                # Update play/pause button text
                if self.player.is_playing:
                    self.play_pause_button.config(text="⏸ Pause")
                else:
                    self.play_pause_button.config(text="⏯ Play")

                if self.player.audio_data is not None:
                    if self.player.is_playing and not self.player.pause_flag:
                        progress = self.player.current_position / len(self.player.audio_data)
                        self.seek_var.set(progress * 100)

                        current_time_sec = self.player.current_position / self.player.sample_rate
                        total_time_sec = len(self.player.audio_data) / self.player.sample_rate
                        current_time = self.format_time(current_time_sec)
                        total_time = self.format_time(total_time_sec)
                        self.time_label.config(text=f"{current_time} / {total_time}")
                    elif not self.player.is_playing and not self.player.pause_flag and self.player.current_position >= len(self.player.audio_data):
                        # If playback completed
                        self.stop()
                        self.seek_var.set(0) # Reset seek bar
                        if self.player.audio_data is not None:
                            total_time = self.format_time(len(self.player.audio_data) / self.player.sample_rate)
                            self.time_label.config(text=f"00:00 / {total_time}")
                else:
                    self.time_label.config(text="00:00 / 00:00")
                    self.seek_var.set(0)

                self.root.update_idletasks() # Update pending GUI events
                time.sleep(0.05) # Reduced delay for smoother updates (50ms)

        threading.Thread(target=update_gui_loop, daemon=True).start()

    def setup_realtime_plot(self):
        # This function sets up the periodic update for the plot
        def update_plot():
            if self.player.audio_data is not None and self.player.is_playing and not self.player.pause_flag:
                data = self.player.get_visualization_data()
                if len(data) > 0:
                    # Pad with zeros if buffer is not full yet
                    if len(data) < self.player.buffer_size:
                        padded_data = np.pad(data, (self.player.buffer_size - len(data), 0), 'constant')
                        self.line.set_ydata(padded_data)
                    else:
                        self.line.set_ydata(data)
                    self.canvas.draw_idle() # Redraw the canvas
            # Schedule the next update
            self.root.after(50, update_plot) # Update every 50ms (adjust for smoothness vs. CPU)

        self.root.after(50, update_plot) # Start the update loop when the app begins

    def format_time(self, seconds):
        minutes = int(seconds // 60)
        seconds = int(seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"

    def open_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.ogg *.flac")])
        if file_path:
            self.entry.delete(0, tk.END)
            self.entry.insert(0, file_path)
            self.stop() # Stop any current playback
            loaded_data, loaded_sr = self.player.load_audio(file_path)
            if loaded_data is not None:
                # Update total time after loading a new file
                total_time = self.format_time(len(loaded_data) / loaded_sr)
                self.time_label.config(text=f"00:00 / {total_time}")
                # Automatically add to playlist if loaded successfully
                self.add_to_playlist()


    def add_to_playlist(self):
        file_path = self.entry.get()
        if self.player.add_to_playlist(file_path):
            self.playlist_box.insert(tk.END, os.path.basename(file_path))
            messagebox.showinfo("Playlist", f"'{os.path.basename(file_path)}' added to playlist.")
        elif file_path and not os.path.exists(file_path):
            messagebox.showerror("Error", "File does not exist.")
        elif file_path in self.player.playlist:
             messagebox.showinfo("Playlist", "File already in playlist.")

    def playlist_select(self, event):
        selection = self.playlist_box.curselection()
        if selection:
            selected_index = selection[0]
            if selected_index != self.player.current_track or not self.player.is_playing:
                self.player.stop()
                self.player.current_track = selected_index
                loaded_data, loaded_sr = self.player.load_audio(self.player.playlist[self.player.current_track])
                if loaded_data is not None:
                    total_time = self.format_time(len(loaded_data) / loaded_sr)
                    self.time_label.config(text=f"00:00 / {total_time}")
                self.play_pause_button.config(text="⏯ Play") # Reset button text


    def update_equalizer(self):
        gains = [var.get() for var in self.band_vars]
        self.player.update_gains(gains)

    def toggle_play(self):
        if not self.player.is_playing:
            # If nothing loaded, try playing the first item in playlist
            if self.player.audio_data is None and self.player.playlist:
                self.player.load_audio(self.player.playlist[0])
                if self.player.audio_data is None: # Still no audio loaded
                    return
                # Update time label for the first track if loaded
                total_time = self.format_time(len(self.player.audio_data) / self.player.sample_rate)
                self.time_label.config(text=f"00:00 / {total_time}")

            if self.player.audio_data is not None:
                self.player.play()
                self.play_pause_button.config(text="⏸ Pause")
        else:
            self.player.pause()
            if self.player.pause_flag: # If paused
                self.play_pause_button.config(text="⏯ Play")
            else: # If unpaused
                self.play_pause_button.config(text="⏸ Pause")


    def stop(self):
        self.player.stop()
        self.seek_var.set(0)
        self.play_pause_button.config(text="⏯ Play")
        if self.player.audio_data is not None: # Reset time label on stop
            total_time = self.format_time(len(self.player.audio_data) / self.player.sample_rate)
            self.time_label.config(text=f"00:00 / {total_time}")
        else:
            self.time_label.config(text="00:00 / 00:00")


    def on_seek(self, value):
        # Convert value from 0-100 scale to 0-1 scale for player.seek
        self.player.seek(float(value) / 100.0)

    def next_track(self):
        self.player.next_track()
        # Update time label after changing track
        if self.player.audio_data is not None:
            total_time = self.format_time(len(self.player.audio_data) / self.player.sample_rate)
            self.time_label.config(text=f"00:00 / {total_time}")
            self.playlist_box.selection_clear(0, tk.END)
            self.playlist_box.selection_set(self.player.current_track)
            self.playlist_box.see(self.player.current_track) # Scroll to selected item

    def prev_track(self):
        self.player.prev_track()
        # Update time label after changing track
        if self.player.audio_data is not None:
            total_time = self.format_time(len(self.player.audio_data) / self.player.sample_rate)
            self.time_label.config(text=f"00:00 / {total_time}")
            self.playlist_box.selection_clear(0, tk.END)
            self.playlist_box.selection_set(self.player.current_track)
            self.playlist_box.see(self.player.current_track) # Scroll to selected item


if __name__ == "__main__":
    root = tk.Tk()
    app = AudioEqualizerApp(root)
    root.mainloop()