"""
ClipVO desktop - Target 1, Phases 1-2.

Video playback + tier-1 scene marking + tier-2 sub-cut marking, plus
per-cut voiceover recording, final-video assembly, and local
transcription. No config-repo sync yet (Phase 3).

Global hotkeys (work even if the window doesn't have focus, via the
`keyboard` package's low-level Windows hook -- suppressed while a text
entry inside THIS app has focus, but note they can still fire while a
*different* application is focused, since the hook is OS-wide):

    Space  - play / pause
    F9     - mark tier-1 SCENE start (at current playback position)
    F10    - mark tier-1 SCENE end   -> finalizes the scene, prompts for
             an optional label, and enters "scene-locked" view: the
             seek bar and playback are confined to that scene's range
             only, like a trim view, until you exit it (Esc)
    Esc    - exit scene-locked view back to the full video, so a new
             scene can be marked with F9/F10 (only one scene is
             "entered" at a time)

Marking tier-2 sub-cuts is only possible while scene-locked, and has
two mutually-exclusive modes controlled by the "Cut Mode" switch:

    Cut Mode ON  (default) - press C once per boundary. Each press
        closes the sub-cut that started at the previous boundary (or
        the scene start, for the first press) and immediately opens
        the next one at that same position, so sub-cuts chain
        back-to-back with no gaps -- good for consecutive dialogue
        lines. F11/F12 do nothing in this mode.
    Cut Mode OFF (manual) - F11 marks a sub-cut start, F12 marks its
        end, as independent pairs that can have gaps or overlap.
        C does nothing in this mode.

Click a scene row in the Guide panel to re-enter scene-locked view for
it; click a sub-cut row to also seek to that sub-cut's start and select
it as the current voiceover recording target.

Recording a take (Voiceover panel, right side): "Record VO" plays the
selected sub-cut's clip while capturing your mic for EXACTLY that
clip's duration, then auto-stops and saves the take -- there is no
manual stop, so a saved take's audio is always exactly as long as the
clip it belongs to (this is what lets "Assemble Final Video" avoid any
video/audio length-mismatch handling). Re-recording adds a new take;
pick which one is active from the dropdown. "Cancel" aborts and
discards the in-progress take.

"Assemble Final Video" renders the active scene: for every sub-cut
that has an active take (others are skipped), it trims that clip's
video, replaces its audio with the take, and concatenates the results
in order into one output file per scene (via ffmpeg, bundled through
imageio-ffmpeg -- no separate ffmpeg install needed). "Play Final
Video" opens that file in your system's default video player.

Transcribe switch (top bar): when ON, entering a scene for the first
time transcribes its WHOLE tier-1 range in one faster-whisper call
(with word-level timestamps), rather than one call per sub-cut --
cheaper, more accurate (more context per call), and it means sub-cuts
made or edited later can be re-sliced from the same cached words with
no re-transcription. Runs on CUDA if an NVIDIA GPU is available,
otherwise CPU, both with int8 quantization; model size ("base"/"small")
is the dropdown next to the switch. "Transcribe Scene" re-runs it
manually (e.g. if you turned the switch on after already entering the
scene). The transcript shown per sub-cut is editable -- editing it
clears that sub-cut's word-level timing (the text and timings would
otherwise silently drift apart).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, ttk
import tkinter as tk

import customtkinter as ctk
import imageio_ffmpeg
import keyboard
import sounddevice as sd
import soundfile as sf
import vlc
from faster_whisper import WhisperModel

SCHEMA_VERSION = 1
APP_VERSION = "0.1.0"
REC_SAMPLERATE = 48000
WHISPER_SAMPLERATE = 16000
WHISPER_MODEL_SIZES = ["base", "small"]

HOTKEY_PLAY_PAUSE = "space"
HOTKEY_SCENE_START = "f9"
HOTKEY_SCENE_END = "f10"
HOTKEY_SUBCUT_START = "f11"
HOTKEY_SUBCUT_END = "f12"
HOTKEY_CUT = "c"
HOTKEY_EXIT_SCENE = "escape"

PRESET_SPEEDS = ["0.25x", "0.5x", "0.75x", "1x", "1.5x", "2x", "3x", "Custom..."]

# Loaded Whisper models are cached by size for the process lifetime --
# loading (and the first-ever download from the Hugging Face hub) takes a
# few seconds.
_WHISPER_MODEL_CACHE: dict[str, tuple[WhisperModel, str]] = {}


def _load_whisper_model(size: str) -> tuple[WhisperModel, str]:
    if size in _WHISPER_MODEL_CACHE:
        return _WHISPER_MODEL_CACHE[size]
    try:
        model = WhisperModel(size, device="cuda", compute_type="int8")
        device_used = "cuda"
    except Exception:
        model = WhisperModel(size, device="cpu", compute_type="int8")
        device_used = "cpu"
    _WHISPER_MODEL_CACHE[size] = (model, device_used)
    return _WHISPER_MODEL_CACHE[size]


def fmt_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


# --------------------------------------------------------------------------
# Data model - shape mirrors schemas/config.schema.json so a later "save to
# config repo" phase can serialize these dataclasses with no field renaming.
# --------------------------------------------------------------------------

@dataclass
class SubCut:
    subcut_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    label: str | None = None
    start_seconds: float = 0.0
    end_seconds: float = 0.0
    transcript: str | None = None

    # Local-only recording state -- never part of the shared config JSON
    # (that repo intentionally never stores audio/video bytes). `takes` are
    # WAV file paths in creation order; `active_take` is the one used by
    # "Assemble Final Video".
    takes: list[str] = field(default_factory=list)
    active_take: str | None = None

    # Word-level timestamps (original video time) for this sub-cut's slice
    # of the scene's cached transcript. Cleared whenever the transcript
    # text is hand-edited, since edited text no longer corresponds to them.
    words: list[dict] | None = None

    def to_dict(self) -> dict:
        return {
            "subcut_id": self.subcut_id,
            "label": self.label,
            "start_seconds": round(self.start_seconds, 3),
            "end_seconds": round(self.end_seconds, 3),
            "transcript": self.transcript,
            "words": (
                [{"w": w["w"], "start": round(w["start"], 3), "end": round(w["end"], 3)} for w in self.words]
                if self.words else None
            ),
        }


@dataclass
class Scene:
    scene_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    label: str | None = None
    tier1_start_seconds: float = 0.0
    tier1_end_seconds: float = 0.0
    subcuts: list[SubCut] = field(default_factory=list)

    # Local-only cache: the whole scene's word-level ASR transcript (original
    # video time), fetched once and re-sliced into sub-cuts as they're
    # created/edited. None until "Transcribe" has actually run for this scene.
    words_cache: list[dict] | None = None

    def to_dict(self) -> dict:
        transcribed = self.words_cache is not None
        return {
            "scene_id": self.scene_id,
            "label": self.label,
            "tier1_start_seconds": round(self.tier1_start_seconds, 3),
            "tier1_end_seconds": round(self.tier1_end_seconds, 3),
            "transcribed": transcribed,
            "transcript_strategy": "scene_level" if transcribed else None,
            "subcuts": [sc.to_dict() for sc in self.subcuts],
        }


class ConfigDraft:
    """In-memory draft for the video currently loaded. Saved locally as
    JSON shaped like schemas/config.schema.json; video_id is left as a
    local placeholder here because assigning/matching a real video_id
    against the shared index.json is a Phase 3 concern."""

    def __init__(self, title: str, duration_seconds: float, source_path: str):
        self.title = title
        self.duration_seconds = duration_seconds
        self.source_path = source_path
        self.scenes: list[Scene] = []

    def to_files(self) -> list[dict]:
        return [
            {
                "schema_version": SCHEMA_VERSION,
                "video": {
                    "video_id": "PENDING-LOCAL",
                    "title": self.title,
                    "duration_seconds": round(self.duration_seconds, 3),
                    "audio_fingerprint": None,
                },
                "scene": scene.to_dict(),
                "submission": {
                    "submitted_at": datetime.now(timezone.utc).isoformat(),
                    "app": "desktop",
                    "app_version": APP_VERSION,
                },
            }
            for scene in self.scenes
        ]


# --------------------------------------------------------------------------
# VLC playback, embedded into a plain tk.Frame via its HWND.
# --------------------------------------------------------------------------

class VideoPlayer:
    def __init__(self, video_frame: tk.Frame):
        self.instance = vlc.Instance()
        self.media_player: vlc.MediaPlayer = self.instance.media_player_new()
        video_frame.update_idletasks()
        self.media_player.set_hwnd(video_frame.winfo_id())

    def load(self, path: str) -> None:
        media = self.instance.media_new(path)
        self.media_player.set_media(media)
        self.media_player.play()
        self.media_player.pause()  # start paused, sized to first frame
        self.media_player.set_rate(1.0)

    def set_rate(self, rate: float) -> None:
        self.media_player.set_rate(rate)

    def toggle_play_pause(self) -> None:
        if self.media_player.is_playing():
            self.pause()
        else:
            self.media_player.play()

    def pause(self) -> None:
        # set_pause(1) unconditionally pauses; media_player.pause() is a
        # toggle in libVLC and would resume playback if already paused.
        self.media_player.set_pause(1)

    def set_muted(self, muted: bool) -> None:
        self.media_player.audio_set_mute(muted)

    def seek_seconds(self, seconds: float) -> None:
        self.media_player.set_time(int(seconds * 1000))

    def current_seconds(self) -> float:
        return max(0, self.media_player.get_time()) / 1000.0

    def duration_seconds(self) -> float:
        return max(0, self.media_player.get_length()) / 1000.0


# --------------------------------------------------------------------------
# Main app window.
# --------------------------------------------------------------------------

class ClipVOApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("ClipVO")
        self.geometry("1180x720")
        ctk.set_appearance_mode("dark")

        self.player: VideoPlayer | None = None
        self.draft: ConfigDraft | None = None
        self.active_scene: Scene | None = None
        self.pending_scene_start: float | None = None
        self.pending_subcut_start: float | None = None

        # Scene-locked view: while True, the seek bar/playback are confined
        # to active_scene's [tier1_start, tier1_end], and last_cut_boundary
        # tracks where the next Cut Mode boundary chains from.
        self.scene_locked: bool = False
        self.last_cut_boundary: float | None = None

        # Voiceover recording + final-render state.
        self.selected_subcut: SubCut | None = None
        self.recording: bool = False
        self.rendering: bool = False
        self._rec_cancelled: bool = False
        self._rec_array = None
        self._last_render_path: Path | None = None

        # Transcription state.
        self.transcribing: bool = False
        self._whisper_device_used: str | None = None

        self._build_layout()
        self._register_hotkeys()
        self._tick()

    # -- layout -----------------------------------------------------------

    def _build_layout(self) -> None:
        top = ctk.CTkFrame(self)
        top.pack(side="top", fill="x", padx=8, pady=8)

        ctk.CTkButton(top, text="Open Video...", command=self.on_open_video).pack(side="left")

        ctk.CTkLabel(top, text="Title:").pack(side="left", padx=(16, 4))
        self.title_var = tk.StringVar()
        ctk.CTkEntry(top, textvariable=self.title_var, width=280).pack(side="left")

        self.transcribe_var = tk.BooleanVar(value=False)
        ctk.CTkSwitch(
            top, text="Transcribe", variable=self.transcribe_var,
            onvalue=True, offvalue=False,
        ).pack(side="left", padx=(24, 8))

        self.whisper_size_var = tk.StringVar(value="small")
        ctk.CTkOptionMenu(
            top, values=WHISPER_MODEL_SIZES, variable=self.whisper_size_var, width=80,
        ).pack(side="left", padx=(0, 16))

        self.cut_mode_var = tk.BooleanVar(value=True)
        ctk.CTkSwitch(
            top, text="Cut Mode (C)", variable=self.cut_mode_var,
            onvalue=True, offvalue=False, command=self.on_cut_mode_toggle,
        ).pack(side="left", padx=(0, 24))

        ctk.CTkButton(top, text="Save Draft JSON", command=self.on_save_draft).pack(side="right")

        body = ctk.CTkFrame(self)
        body.pack(side="top", fill="both", expand=True, padx=8, pady=(0, 8))

        left = ctk.CTkFrame(body)
        left.pack(side="left", fill="both", expand=True)

        self.video_frame = tk.Frame(left, bg="black", height=480)
        self.video_frame.pack(side="top", fill="both", expand=True, padx=8, pady=8)

        transport = ctk.CTkFrame(left)
        transport.pack(side="top", fill="x", padx=8, pady=(0, 8))

        ctk.CTkButton(transport, text="Play/Pause (Space)", command=self.on_play_pause).pack(side="left", padx=4)

        self.speed_var = tk.StringVar(value="1x")
        self._last_speed_label = "1x"
        ctk.CTkOptionMenu(
            transport, values=PRESET_SPEEDS, variable=self.speed_var,
            command=self.on_speed_preset, width=90,
        ).pack(side="left", padx=(12, 8))

        self.seek_var = tk.DoubleVar(value=0.0)
        self.seek_slider = ctk.CTkSlider(
            transport, from_=0, to=1, variable=self.seek_var,
            command=self.on_seek_drag,
        )
        self.seek_slider.pack(side="left", fill="x", expand=True, padx=8)

        self.time_label = ctk.CTkLabel(transport, text="00:00:00.000 / 00:00:00.000", width=220)
        self.time_label.pack(side="left", padx=4)

        marks = ctk.CTkFrame(left)
        marks.pack(side="top", fill="x", padx=8, pady=(0, 8))
        self.scene_start_btn = ctk.CTkButton(marks, text="Scene Start (F9)", command=self.on_scene_start)
        self.scene_start_btn.pack(side="left", padx=4)
        self.scene_end_btn = ctk.CTkButton(marks, text="Scene End (F10)", command=self.on_scene_end)
        self.scene_end_btn.pack(side="left", padx=4)
        self.exit_scene_btn = ctk.CTkButton(marks, text="Exit Scene (Esc)", command=self.exit_scene_lock)
        self.exit_scene_btn.pack(side="left", padx=(4, 20))

        self.cut_btn = ctk.CTkButton(marks, text="Cut (C)", command=self.on_cut_mark)
        self.cut_btn.pack(side="left", padx=4)
        self.subcut_start_btn = ctk.CTkButton(marks, text="Sub-cut Start (F11)", command=self.on_subcut_start)
        self.subcut_start_btn.pack(side="left", padx=4)
        self.subcut_end_btn = ctk.CTkButton(marks, text="Sub-cut End (F12)", command=self.on_subcut_end)
        self.subcut_end_btn.pack(side="left", padx=4)

        self.transcribe_scene_btn = ctk.CTkButton(marks, text="Transcribe Scene", command=self.on_transcribe_scene)
        self.transcribe_scene_btn.pack(side="left", padx=(20, 4))

        self.status_var = tk.StringVar(value="Open a video to begin.")
        ctk.CTkLabel(left, textvariable=self.status_var, anchor="w").pack(side="top", fill="x", padx=8, pady=(0, 4))

        right = ctk.CTkFrame(body, width=380)
        right.pack(side="left", fill="y", padx=(8, 0))
        ctk.CTkLabel(right, text="Guide", font=ctk.CTkFont(weight="bold")).pack(side="top", anchor="w", padx=8, pady=(8, 0))

        self.tree = ttk.Treeview(right, columns=("range", "takes", "transcript"), show="tree headings", height=20)
        self.tree.heading("#0", text="Scene / Sub-cut")
        self.tree.heading("range", text="Time range")
        self.tree.heading("takes", text="Takes")
        self.tree.heading("transcript", text="Transcript")
        self.tree.column("range", width=150)
        self.tree.column("takes", width=60, anchor="center")
        self.tree.column("transcript", width=160)
        self.tree.pack(side="top", fill="both", expand=True, padx=8, pady=(8, 4))
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)

        vo_frame = ctk.CTkFrame(right)
        vo_frame.pack(side="top", fill="x", padx=8, pady=4)
        ctk.CTkLabel(vo_frame, text="Voiceover", font=ctk.CTkFont(weight="bold")).pack(side="top", anchor="w", padx=4, pady=(4, 0))
        self.vo_selection_label = ctk.CTkLabel(vo_frame, text="No cut selected.", anchor="w", justify="left")
        self.vo_selection_label.pack(side="top", anchor="w", fill="x", padx=4, pady=(2, 6))

        self.transcript_box = ctk.CTkTextbox(vo_frame, height=70)
        self.transcript_box.pack(side="top", fill="x", padx=4, pady=(0, 4))
        self.save_transcript_btn = ctk.CTkButton(
            vo_frame, text="Save Transcript Edit", command=self.on_save_transcript_edit,
        )
        self.save_transcript_btn.pack(side="top", anchor="e", padx=4, pady=(0, 6))

        vo_buttons = ctk.CTkFrame(vo_frame, fg_color="transparent")
        vo_buttons.pack(side="top", fill="x", padx=4, pady=(0, 6))
        self.record_btn = ctk.CTkButton(vo_buttons, text="Record VO", command=self.on_record_vo)
        self.record_btn.pack(side="left", padx=(0, 4))
        self.cancel_record_btn = ctk.CTkButton(vo_buttons, text="Cancel", command=self.on_cancel_recording)
        self.cancel_record_btn.pack(side="left", padx=4)

        vo_takes = ctk.CTkFrame(vo_frame, fg_color="transparent")
        vo_takes.pack(side="top", fill="x", padx=4, pady=(0, 6))
        self.take_var = tk.StringVar(value="")
        self.take_menu = ctk.CTkOptionMenu(
            vo_takes, values=[""], variable=self.take_var,
            command=self.on_take_selected, width=100,
        )
        self.take_menu.pack(side="left", padx=(0, 4))
        self.play_take_btn = ctk.CTkButton(vo_takes, text="Play Take", command=self.on_play_take)
        self.play_take_btn.pack(side="left", padx=4)

        render_frame = ctk.CTkFrame(right)
        render_frame.pack(side="top", fill="x", padx=8, pady=(0, 8))
        ctk.CTkLabel(render_frame, text="Final Video", font=ctk.CTkFont(weight="bold")).pack(side="top", anchor="w", padx=4, pady=(4, 4))
        self.assemble_btn = ctk.CTkButton(render_frame, text="Assemble Final Video", command=self.on_assemble_scene)
        self.assemble_btn.pack(side="top", fill="x", padx=4, pady=2)
        self.play_final_btn = ctk.CTkButton(render_frame, text="Play Final Video", command=self.on_play_final)
        self.play_final_btn.pack(side="top", fill="x", padx=4, pady=(2, 6))

        self._refresh_controls_state()

    def _guarded_hotkey(self, fn):
        """Wrap a hotkey callback so it's ignored while a text entry
        *inside this app* has focus (e.g. typing the title or a scene
        label) -- otherwise Space/C would fire while typing.
        `keyboard`'s hook is still OS-wide, so hotkeys can fire while a
        different application is focused; that's an inherent trade-off
        of global hotkeys and not something this guard can fix."""

        def wrapped():
            if isinstance(self.focus_get(), (tk.Entry, tk.Text)):
                return
            self.after(0, fn)

        return wrapped

    def _register_hotkeys(self) -> None:
        keyboard.add_hotkey(HOTKEY_PLAY_PAUSE, self._guarded_hotkey(self.on_play_pause))
        keyboard.add_hotkey(HOTKEY_SCENE_START, self._guarded_hotkey(self.on_scene_start))
        keyboard.add_hotkey(HOTKEY_SCENE_END, self._guarded_hotkey(self.on_scene_end))
        keyboard.add_hotkey(HOTKEY_SUBCUT_START, self._guarded_hotkey(self.on_subcut_start))
        keyboard.add_hotkey(HOTKEY_SUBCUT_END, self._guarded_hotkey(self.on_subcut_end))
        keyboard.add_hotkey(HOTKEY_CUT, self._guarded_hotkey(self.on_cut_mark))
        keyboard.add_hotkey(HOTKEY_EXIT_SCENE, self._guarded_hotkey(self.exit_scene_lock))

    # -- video open / transport -------------------------------------------

    def on_open_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[("Video files", "*.mp4 *.mkv *.mov *.avi *.webm"), ("All files", "*.*")],
        )
        if not path:
            return
        if not self.title_var.get().strip():
            self.title_var.set(Path(path).stem)

        if self.player is None:
            self.player = VideoPlayer(self.video_frame)
        self.player.load(path)

        # Give VLC a moment to parse media so get_length() is populated.
        self.after(300, lambda: self._finish_open(path))

    def _finish_open(self, path: str) -> None:
        duration = self.player.duration_seconds()
        if duration <= 0:
            self.after(300, lambda: self._finish_open(path))
            return
        self.draft = ConfigDraft(self.title_var.get().strip(), duration, path)
        self.active_scene = None
        self.pending_scene_start = None
        self.pending_subcut_start = None
        self.scene_locked = False
        self.last_cut_boundary = None
        self.selected_subcut = None
        self.recording = False
        self.rendering = False
        self.transcribing = False
        self._last_render_path = None
        self.speed_var.set("1x")
        self._last_speed_label = "1x"
        self._apply_slider_range(0, duration)
        self._refresh_tree()
        self._refresh_controls_state()
        self.status_var.set(f"Loaded '{self.draft.title}' ({fmt_ts(duration)}).")

    def _apply_slider_range(self, lo: float, hi: float) -> None:
        self.seek_slider.configure(from_=lo, to=hi)

    def on_play_pause(self) -> None:
        if self.player and not self.recording:
            self.player.toggle_play_pause()

    def on_speed_preset(self, choice: str) -> None:
        if choice == "Custom...":
            dialog = ctk.CTkInputDialog(text="Custom speed (e.g. 1.25):", title="Custom speed")
            text = dialog.get_input()
            if not text:
                self.speed_var.set(self._last_speed_label)
                return
            self._apply_speed(text)
            return
        self._apply_speed(choice)

    def _apply_speed(self, text: str) -> None:
        try:
            rate = float(text.strip().rstrip("xX"))
        except ValueError:
            self.status_var.set(f"'{text}' isn't a valid speed -- try e.g. 1.25 or 1.25x.")
            self.speed_var.set(self._last_speed_label)
            return
        if rate <= 0:
            self.status_var.set("Speed must be greater than 0.")
            self.speed_var.set(self._last_speed_label)
            return
        if self.player:
            self.player.set_rate(rate)
        self._last_speed_label = f"{rate:g}x"
        self.speed_var.set(self._last_speed_label)
        self.status_var.set(f"Playback speed set to {rate:g}x.")

    def on_seek_drag(self, value) -> None:
        if self.player:
            self.player.seek_seconds(float(value))

    def _tick(self) -> None:
        if self.player and self.draft:
            cur = self.player.current_seconds()
            dur = self.player.duration_seconds() or self.draft.duration_seconds

            if self.scene_locked and self.active_scene:
                lo, hi = self.active_scene.tier1_start_seconds, self.active_scene.tier1_end_seconds
                if cur >= hi:
                    self.player.pause()
                    self.player.seek_seconds(hi)
                    cur = hi
                elif cur < lo:
                    self.player.seek_seconds(lo)
                    cur = lo

            self.seek_var.set(cur)
            if self.scene_locked and self.active_scene:
                lo = self.active_scene.tier1_start_seconds
                hi = self.active_scene.tier1_end_seconds
                self.time_label.configure(
                    text=f"{fmt_ts(cur)} / {fmt_ts(dur)}  (scene {fmt_ts(cur - lo)} / {fmt_ts(hi - lo)})"
                )
            else:
                self.time_label.configure(text=f"{fmt_ts(cur)} / {fmt_ts(dur)}")
        self.after(150, self._tick)

    # -- tier-1 scene marking ----------------------------------------------

    def _busy(self) -> bool:
        return self.recording or self.rendering or self.transcribing

    def on_scene_start(self) -> None:
        if not self.draft or not self.player:
            self.status_var.set("Open a video first.")
            return
        if self._busy():
            self.status_var.set("Busy recording/rendering -- wait for it to finish.")
            return
        if self.scene_locked:
            self.status_var.set("Already inside a scene -- exit it (Esc) before marking a new one.")
            return
        self.pending_scene_start = self.player.current_seconds()
        self.status_var.set(f"Scene start marked at {fmt_ts(self.pending_scene_start)}. Press F10 to end it.")

    def on_scene_end(self) -> None:
        if self.scene_locked or self._busy():
            return
        if self.pending_scene_start is None:
            self.status_var.set("No scene start pending -- press F9 first.")
            return
        end = self.player.current_seconds()
        start = self.pending_scene_start
        if end <= start:
            self.status_var.set("Scene end must be after scene start -- ignored.")
            return

        dialog = ctk.CTkInputDialog(text="Optional scene label:", title="Scene label")
        label = (dialog.get_input() or "").strip() or None

        scene = Scene(label=label, tier1_start_seconds=start, tier1_end_seconds=end)
        self.draft.scenes.append(scene)
        self.pending_scene_start = None
        self._refresh_tree(select_scene_id=scene.scene_id)
        self.enter_scene_lock(scene, seek_to=start)
        self.status_var.set(
            f"Scene '{label or scene.scene_id[:8]}' saved: {fmt_ts(start)} - {fmt_ts(end)}. "
            f"Now scene-locked -- mark sub-cuts, or Esc to work on a different scene."
        )

    # -- scene-locked view --------------------------------------------------

    def enter_scene_lock(self, scene: Scene, seek_to: float | None = None) -> None:
        self.active_scene = scene
        self.scene_locked = True
        self.pending_subcut_start = None
        self.last_cut_boundary = (
            scene.subcuts[-1].end_seconds if scene.subcuts else scene.tier1_start_seconds
        )
        self._apply_slider_range(scene.tier1_start_seconds, scene.tier1_end_seconds)
        if self.player is not None:
            self.player.seek_seconds(seek_to if seek_to is not None else scene.tier1_start_seconds)
        self._refresh_controls_state()

        if self.transcribe_var.get() and scene.words_cache is None and not self.transcribing:
            self._transcribe_scene_async(scene)

    def _close_trailing_cut(self, scene: Scene) -> bool:
        """Cut Mode only creates a sub-cut when you press C; whatever's left
        between the last press and the scene's end is otherwise never
        covered. Auto-close that remainder as one final sub-cut so the
        whole scene ends up divided, with nothing left over."""
        if not self.cut_mode_var.get() or self.last_cut_boundary is None:
            return False
        remainder = scene.tier1_end_seconds - self.last_cut_boundary
        if remainder <= 0.05:
            return False
        trailing = SubCut(start_seconds=self.last_cut_boundary, end_seconds=scene.tier1_end_seconds)
        scene.subcuts.append(trailing)
        self._slice_transcript_into(scene, trailing)
        self.selected_subcut = trailing
        self.last_cut_boundary = scene.tier1_end_seconds
        self._refresh_tree(select_scene_id=scene.scene_id)
        return True

    def exit_scene_lock(self) -> None:
        if not self.scene_locked or not self.draft or self._busy():
            return
        scene = self.active_scene
        added_trailing = scene is not None and self._close_trailing_cut(scene)
        self.pending_subcut_start = None
        self.scene_locked = False
        duration = self.player.duration_seconds() if self.player else self.draft.duration_seconds
        self._apply_slider_range(0, duration)
        self._refresh_controls_state()
        if added_trailing:
            self.status_var.set("Auto-added a closing cut to reach the scene end, then exited to the full video.")
        else:
            self.status_var.set("Exited scene-locked view -- back to the full video.")

    # -- tier-2 sub-cut marking (manual Start/End mode) ----------------------

    def on_subcut_start(self) -> None:
        if self.cut_mode_var.get() or self._busy():
            return
        if not self.scene_locked:
            self.status_var.set("Mark or select a scene first (Cut Mode is off, use F11/F12).")
            return
        self.pending_subcut_start = self.player.current_seconds()
        self.status_var.set(f"Sub-cut start marked at {fmt_ts(self.pending_subcut_start)}. Press F12 to end it.")

    def on_subcut_end(self) -> None:
        if self.cut_mode_var.get() or self._busy():
            return
        if self.pending_subcut_start is None:
            self.status_var.set("No sub-cut start pending -- press F11 first.")
            return
        end = self.player.current_seconds()
        start = self.pending_subcut_start
        if end <= start:
            self.status_var.set("Sub-cut end must be after sub-cut start -- ignored.")
            return

        subcut = SubCut(start_seconds=start, end_seconds=end)
        self.active_scene.subcuts.append(subcut)
        self._slice_transcript_into(self.active_scene, subcut)
        self.pending_subcut_start = None
        self.selected_subcut = subcut
        self._refresh_tree(select_scene_id=self.active_scene.scene_id)
        self._refresh_controls_state()
        self.status_var.set(f"Sub-cut saved: {fmt_ts(start)} - {fmt_ts(end)}.")

    # -- tier-2 sub-cut marking (chained Cut Mode) ---------------------------

    def on_cut_mark(self) -> None:
        if not self.cut_mode_var.get() or self._busy():
            return
        if not self.scene_locked or not self.active_scene:
            self.status_var.set("Mark or select a scene first, then press C to cut.")
            return
        pos = min(self.player.current_seconds(), self.active_scene.tier1_end_seconds)
        boundary = self.last_cut_boundary
        if boundary is None or pos <= boundary:
            self.status_var.set("Move forward before cutting again.")
            return

        subcut = SubCut(start_seconds=boundary, end_seconds=pos)
        self.active_scene.subcuts.append(subcut)
        self._slice_transcript_into(self.active_scene, subcut)
        self.last_cut_boundary = pos
        self.selected_subcut = subcut
        self._refresh_tree(select_scene_id=self.active_scene.scene_id)
        self._refresh_controls_state()
        self.status_var.set(f"Cut: {fmt_ts(boundary)} - {fmt_ts(pos)}.")

    def on_cut_mode_toggle(self) -> None:
        self._refresh_controls_state()

    def _refresh_controls_state(self) -> None:
        def state(enabled: bool) -> str:
            return "normal" if enabled else "disabled"

        has_video = self.draft is not None
        cutting = self.cut_mode_var.get()
        busy = self._busy()

        self.scene_start_btn.configure(state=state(has_video and not self.scene_locked and not busy))
        self.scene_end_btn.configure(state=state(has_video and not self.scene_locked and not busy))
        self.exit_scene_btn.configure(state=state(self.scene_locked and not busy))
        self.cut_btn.configure(state=state(self.scene_locked and cutting and not busy))
        self.subcut_start_btn.configure(state=state(self.scene_locked and not cutting and not busy))
        self.subcut_end_btn.configure(state=state(self.scene_locked and not cutting and not busy))
        self.transcribe_scene_btn.configure(state=state(self.scene_locked and not busy))

        self._refresh_voiceover_panel()

    def _refresh_voiceover_panel(self) -> None:
        sc = self.selected_subcut
        busy = self._busy()

        if not sc:
            self.vo_selection_label.configure(text="No cut selected -- click a sub-cut in the Guide.")
            self.take_menu.configure(values=[""])
            self.take_var.set("")
            self.transcript_box.delete("1.0", "end")
        else:
            duration = sc.end_seconds - sc.start_seconds
            self.vo_selection_label.configure(
                text=(
                    f"Cut: {fmt_ts(sc.start_seconds)} - {fmt_ts(sc.end_seconds)} "
                    f"({duration:.2f}s)\n{len(sc.takes)} take(s) recorded."
                )
            )
            take_labels = [f"Take {i + 1}" for i in range(len(sc.takes))] or [""]
            self.take_menu.configure(values=take_labels)
            if sc.active_take in sc.takes:
                self.take_var.set(f"Take {sc.takes.index(sc.active_take) + 1}")
            else:
                self.take_var.set(take_labels[0])
            self.transcript_box.delete("1.0", "end")
            self.transcript_box.insert("1.0", sc.transcript or "")

        self.record_btn.configure(state="normal" if (sc and not busy) else "disabled")
        self.cancel_record_btn.configure(state="normal" if self.recording else "disabled")
        self.take_menu.configure(state="normal" if (sc and sc.takes and not busy) else "disabled")
        self.play_take_btn.configure(state="normal" if (sc and sc.active_take and not busy) else "disabled")
        self.save_transcript_btn.configure(state="normal" if (sc and not busy) else "disabled")

        has_any_take = bool(self.active_scene and any(s.active_take for s in self.active_scene.subcuts))
        self.assemble_btn.configure(state="normal" if (self.scene_locked and has_any_take and not busy) else "disabled")
        self.play_final_btn.configure(state="normal" if (self._last_render_path and not busy) else "disabled")

    # -- guide panel ----------------------------------------------------------

    def _refresh_tree(self, select_scene_id: str | None = None) -> None:
        self.tree.delete(*self.tree.get_children())
        if not self.draft:
            return
        select_iid = None
        for scene in self.draft.scenes:
            scene_text = scene.label or f"Scene {scene.scene_id[:8]}"
            scene_status = "transcribing..." if self.transcribing and self.active_scene is scene else (
                f"{len(scene.words_cache)} words" if scene.words_cache is not None else ""
            )
            scene_iid = self.tree.insert(
                "", "end", iid=scene.scene_id, text=scene_text,
                values=(f"{fmt_ts(scene.tier1_start_seconds)} - {fmt_ts(scene.tier1_end_seconds)}", "", scene_status),
            )
            if scene.scene_id == select_scene_id:
                select_iid = scene_iid
            for i, sc in enumerate(scene.subcuts, start=1):
                sub_text = sc.label or f"Sub-cut {i}"
                takes_text = f"{len(sc.takes)}" + (" *" if sc.active_take else "") if sc.takes else ""
                transcript_preview = ""
                if sc.transcript:
                    transcript_preview = sc.transcript if len(sc.transcript) <= 40 else sc.transcript[:37] + "..."
                self.tree.insert(
                    scene_iid, "end", iid=sc.subcut_id, text=sub_text,
                    values=(
                        f"{fmt_ts(sc.start_seconds)} - {fmt_ts(sc.end_seconds)}",
                        takes_text,
                        transcript_preview,
                    ),
                )
            self.tree.item(scene_iid, open=True)
        if select_iid:
            self.tree.selection_set(select_iid)

    def on_tree_select(self, _event) -> None:
        if not self.draft or not self.player:
            return
        selected = self.tree.selection()
        if not selected:
            return
        iid = selected[0]

        if self._busy():
            return

        already_here = self.active_scene is not None and self.scene_locked

        for scene in self.draft.scenes:
            if scene.scene_id == iid:
                # _refresh_tree() re-selects the active scene's row after
                # every cut/save just to keep it highlighted -- that must
                # NOT re-seek to the scene start (or clear the just-created
                # sub-cut's selection), or every cut would look like it
                # "restarts" the scene.
                if already_here and self.active_scene.scene_id == scene.scene_id:
                    return
                self.selected_subcut = None
                self.enter_scene_lock(scene, seek_to=scene.tier1_start_seconds)
                self.status_var.set(f"Scene-locked: {scene.label or scene.scene_id[:8]}.")
                return
            for sc in scene.subcuts:
                if sc.subcut_id == iid:
                    self.selected_subcut = sc
                    if already_here and self.active_scene.scene_id == scene.scene_id:
                        self.player.seek_seconds(sc.start_seconds)
                        self._refresh_voiceover_panel()
                        return
                    self.enter_scene_lock(scene, seek_to=sc.start_seconds)
                    self.status_var.set(f"Scene-locked: {scene.label or scene.scene_id[:8]} (seeked to sub-cut).")
                    return

    # -- transcription (faster-whisper) --------------------------------------

    def on_transcribe_scene(self) -> None:
        if self._busy() or not self.scene_locked or not self.active_scene:
            return
        scene = self.active_scene
        scene.words_cache = None  # force a re-run even if already cached
        self._transcribe_scene_async(scene)

    def _transcribe_scene_async(self, scene: Scene) -> None:
        self.transcribing = True
        self._refresh_controls_state()
        self._refresh_tree(select_scene_id=scene.scene_id)
        self.status_var.set(
            f"Transcribing scene ({fmt_ts(scene.tier1_start_seconds)} - {fmt_ts(scene.tier1_end_seconds)})..."
        )
        threading.Thread(target=self._transcribe_scene_worker, args=(scene,), daemon=True).start()

    def _transcribe_scene_worker(self, scene: Scene) -> None:
        try:
            words = self._transcribe_scene_blocking(scene)
        except Exception as exc:
            self.after(0, lambda: self._transcribe_scene_done(scene, None, exc))
        else:
            self.after(0, lambda: self._transcribe_scene_done(scene, words, None))

    def _transcribe_scene_blocking(self, scene: Scene) -> list[dict]:
        audio_dir = self._project_dir() / "transcribe_audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_path = audio_dir / f"{scene.scene_id}.wav"
        self._run_ffmpeg([
            "-ss", f"{scene.tier1_start_seconds:.3f}", "-to", f"{scene.tier1_end_seconds:.3f}",
            "-i", self.draft.source_path,
            "-vn", "-ac", "1", "-ar", str(WHISPER_SAMPLERATE),
            str(audio_path),
        ])

        model, device_used = _load_whisper_model(self.whisper_size_var.get())
        self._whisper_device_used = device_used
        segments, _info = model.transcribe(str(audio_path), word_timestamps=True)

        words: list[dict] = []
        for segment in segments:
            for w in (segment.words or []):
                words.append({
                    "w": w.word.strip(),
                    "start": scene.tier1_start_seconds + w.start,
                    "end": scene.tier1_start_seconds + w.end,
                })
        return words

    def _transcribe_scene_done(self, scene: Scene, words: list[dict] | None, error: Exception | None) -> None:
        self.transcribing = False
        if error is not None:
            self._refresh_controls_state()
            self.status_var.set(f"Transcription failed: {error}")
            return

        scene.words_cache = words
        for sc in scene.subcuts:
            self._slice_transcript_into(scene, sc)
        self._refresh_tree(select_scene_id=scene.scene_id)
        self._refresh_controls_state()
        self.status_var.set(f"Transcribed scene on {self._whisper_device_used} -- {len(words)} words.")

    def _slice_transcript_into(self, scene: Scene, subcut: SubCut) -> None:
        if scene.words_cache is None:
            return
        words_in_range = [
            w for w in scene.words_cache
            if w["start"] < subcut.end_seconds and w["end"] > subcut.start_seconds
        ]
        subcut.words = words_in_range or None
        subcut.transcript = " ".join(w["w"] for w in words_in_range) or None

    def on_save_transcript_edit(self) -> None:
        sc = self.selected_subcut
        if not sc:
            return
        text = self.transcript_box.get("1.0", "end").strip()
        sc.transcript = text or None
        sc.words = None
        self._refresh_tree(select_scene_id=self.active_scene.scene_id if self.active_scene else None)
        self.status_var.set("Transcript updated.")

    # -- voiceover recording ----------------------------------------------

    def _project_dir(self) -> Path:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", self.draft.title.strip()).strip("_") or "untitled"
        return Path.home() / "ClipVO_Projects" / slug

    @staticmethod
    def _pick_input_device() -> int | None:
        # Prefer a WASAPI-hosted input device over the sounddevice/PortAudio
        # default (usually MME). Many laptop "Smart Sound"-style microphone
        # arrays only deliver real signal through the modern WASAPI stack --
        # over MME/legacy DirectSound they can silently record near-zero
        # amplitude with no error, which is otherwise very hard to notice.
        try:
            hostapis = sd.query_hostapis()
            wasapi_index = next((i for i, h in enumerate(hostapis) if "WASAPI" in h["name"]), None)
            if wasapi_index is None:
                return None
            for idx, dev in enumerate(sd.query_devices()):
                if dev["hostapi"] == wasapi_index and dev["max_input_channels"] > 0:
                    return idx
        except Exception:
            pass
        return None

    def on_record_vo(self) -> None:
        if self.recording or self.rendering:
            return
        sc = self.selected_subcut
        if not sc:
            self.status_var.set("Select a sub-cut in the Guide first.")
            return
        duration = sc.end_seconds - sc.start_seconds
        frames = max(1, int(round(duration * REC_SAMPLERATE)))

        self.recording = True
        self._rec_cancelled = False
        self._refresh_controls_state()
        self.player.seek_seconds(sc.start_seconds)
        self.player.set_muted(True)
        self.player.media_player.play()

        try:
            self._rec_array = sd.rec(
                frames, samplerate=REC_SAMPLERATE, channels=1, dtype="float32",
                device=self._pick_input_device(),
            )
        except Exception as exc:
            self.recording = False
            self.player.pause()
            self.player.set_muted(False)
            self._refresh_controls_state()
            self.status_var.set(f"Couldn't start recording (check your microphone): {exc}")
            return

        self.status_var.set(f"Recording {duration:.2f}s -- speak now, it will stop automatically.")
        threading.Thread(target=self._await_recording, args=(sc,), daemon=True).start()

    def _await_recording(self, subcut: SubCut) -> None:
        sd.wait()
        self.after(0, lambda: self._finish_recording(subcut))

    def _finish_recording(self, subcut: SubCut) -> None:
        self.recording = False
        self.player.pause()
        self.player.set_muted(False)

        if self._rec_cancelled:
            self._rec_cancelled = False
            self._rec_array = None
            self._refresh_controls_state()
            self.status_var.set("Recording cancelled -- nothing saved.")
            return

        project_dir = self._project_dir()
        takes_dir = project_dir / "takes"
        takes_dir.mkdir(parents=True, exist_ok=True)
        take_path = takes_dir / f"{subcut.subcut_id}_take{len(subcut.takes) + 1}.wav"
        sf.write(str(take_path), self._rec_array, REC_SAMPLERATE)
        self._rec_array = None

        subcut.takes.append(str(take_path))
        subcut.active_take = str(take_path)
        self._refresh_tree(select_scene_id=self.active_scene.scene_id if self.active_scene else None)
        self._refresh_controls_state()
        self.status_var.set(f"Saved take {len(subcut.takes)} for this cut.")

    def on_cancel_recording(self) -> None:
        if not self.recording:
            return
        self._rec_cancelled = True
        sd.stop()
        self.player.pause()
        self.player.set_muted(False)
        self.status_var.set("Cancelling recording...")

    def on_take_selected(self, choice: str) -> None:
        sc = self.selected_subcut
        if not sc or not choice:
            return
        try:
            index = int(choice.split()[1]) - 1
        except (IndexError, ValueError):
            return
        if 0 <= index < len(sc.takes):
            sc.active_take = sc.takes[index]
            self._refresh_tree(select_scene_id=self.active_scene.scene_id if self.active_scene else None)
            self._refresh_controls_state()
            self.status_var.set(f"Active take set to Take {index + 1}.")

    def on_play_take(self) -> None:
        sc = self.selected_subcut
        if sc and sc.active_take and Path(sc.active_take).exists():
            os.startfile(sc.active_take)

    # -- final render (ffmpeg) ---------------------------------------------

    def _run_ffmpeg(self, args: list[str]) -> None:
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        result = subprocess.run(
            [exe, "-y", *args], capture_output=True, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-2000:])

    def on_assemble_scene(self) -> None:
        if self.recording or self.rendering:
            return
        if not self.scene_locked or not self.active_scene:
            self.status_var.set("Enter a scene first.")
            return
        scene = self.active_scene
        self._close_trailing_cut(scene)
        recorded = [sc for sc in sorted(scene.subcuts, key=lambda s: s.start_seconds) if sc.active_take]
        if not recorded:
            self.status_var.set("No cuts with a recorded take in this scene yet.")
            return
        skipped = len(scene.subcuts) - len(recorded)

        self.rendering = True
        self._refresh_controls_state()
        self.status_var.set(
            f"Rendering scene: {len(recorded)} cut(s)"
            + (f", {skipped} skipped (no take)" if skipped else "") + "..."
        )
        threading.Thread(target=self._render_scene, args=(scene, recorded), daemon=True).start()

    def _render_scene(self, scene: Scene, subcuts: list[SubCut]) -> None:
        try:
            out_path = self._render_scene_video(scene, subcuts)
        except Exception as exc:
            self.after(0, lambda: self._render_done(None, exc))
        else:
            self.after(0, lambda: self._render_done(out_path, None))

    def _render_scene_video(self, scene: Scene, subcuts: list[SubCut]) -> Path:
        project_dir = self._project_dir()
        work_dir = project_dir / "renders" / scene.scene_id
        work_dir.mkdir(parents=True, exist_ok=True)

        segment_paths: list[Path] = []
        for i, sc in enumerate(subcuts):
            video_only = work_dir / f"seg_{i:03d}_video.mp4"
            muxed = work_dir / f"seg_{i:03d}.mp4"
            # Re-encode (not stream-copy) so -ss/-to trims exactly on the
            # requested boundary instead of snapping to the nearest keyframe --
            # important since the take's audio is exactly the clip's length.
            self._run_ffmpeg([
                "-ss", f"{sc.start_seconds:.3f}", "-to", f"{sc.end_seconds:.3f}",
                "-i", self.draft.source_path,
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                str(video_only),
            ])
            self._run_ffmpeg([
                "-i", str(video_only), "-i", sc.active_take,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-shortest",
                str(muxed),
            ])
            segment_paths.append(muxed)

        list_file = work_dir / "concat_list.txt"
        list_file.write_text(
            "\n".join(f"file '{p.resolve().as_posix()}'" for p in segment_paths),
            encoding="utf-8",
        )
        final_path = project_dir / "renders" / f"{scene.scene_id}.mp4"
        self._run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(final_path)])
        return final_path

    def _render_done(self, out_path: Path | None, error: Exception | None) -> None:
        self.rendering = False
        self._refresh_controls_state()
        if error is not None:
            self.status_var.set(f"Render failed: {error}")
            return
        self._last_render_path = out_path
        self._refresh_controls_state()
        self.status_var.set(f"Scene rendered: {out_path.name}. Click 'Play Final Video' to watch it.")

    def on_play_final(self) -> None:
        if self._last_render_path and self._last_render_path.exists():
            os.startfile(str(self._last_render_path))

    # -- saving ----------------------------------------------------------------

    def on_save_draft(self) -> None:
        if not self.draft or not self.draft.scenes:
            self.status_var.set("Nothing to save yet -- mark at least one scene.")
            return
        out_dir = filedialog.askdirectory(title="Choose folder to save draft config(s)")
        if not out_dir:
            return
        files = self.draft.to_files()
        for scene, payload in zip(self.draft.scenes, files):
            out_path = Path(out_dir) / f"{scene.scene_id}.json"
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.status_var.set(f"Saved {len(files)} scene config file(s) to {out_dir}.")


if __name__ == "__main__":
    app = ClipVOApp()
    app.mainloop()
