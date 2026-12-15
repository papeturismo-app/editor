"""editor.py - Motor de edição de vídeo programático baseado em FFmpeg.

Recursos: múltiplos clipes (corte e velocidade), normalização para o formato
do YouTube, transições (xfade + acrossfade), textos na tela, legendas .srt,
música de fundo com fade e mixagem, fade global, progresso e cancelamento.
"""
from __future__ import annotations

import logging
import json
import os
import re
import shlex
import subprocess
import tempfile
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# (largura, altura, fps)
PRESETS: Dict[str, Tuple[int, int, int]] = {
    "YouTube 1080p (16:9)": (1920, 1080, 30),
    "YouTube 1080p 60 fps": (1920, 1080, 60),
    "YouTube 4K (16:9)": (3840, 2160, 30),
    "YouTube 720p (16:9)": (1280, 720, 30),
    "Shorts / Vertical (9:16)": (1080, 1920, 30),
    "Quadrado (1:1)": (1080, 1080, 30),
}

TRANSITIONS: List[str] = [
    "fade", "fadeblack", "fadewhite", "dissolve",
    "wipeleft", "wiperight", "wipeup", "wipedown",
    "slideleft", "slideright", "slideup", "slidedown",
    "circleopen", "circleclose", "radial", "smoothleft", "smoothright", "pixelize",
]

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
]

_PROGRESS_KEYS = re.compile(
    r"^(frame|fps|stream_\d+_\d+_q|bitrate|total_size|out_time\w*|dup_frames|drop_frames|speed|progress)=")


class ExportCancelled(Exception):
    """Exportação cancelada pelo usuário."""


def find_font() -> Optional[str]:
    for f in _FONT_CANDIDATES:
        if os.path.exists(f):
            return f
    return None


def _esc_path(path: str) -> str:
    """Escapa caminho para uso dentro de aspas simples num filtro FFmpeg."""
    return path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def probe(path: str) -> dict:
    """Retorna duração e presença de áudio usando ffprobe."""
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
           "-of", "json", path]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    duration = float(data.get("format", {}).get("duration", 0) or 0)
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    return {"duration": duration, "has_audio": has_audio}


def _atempo_chain(speed: float) -> List[str]:
    """atempo só aceita 0.5–2.0 por filtro; encadeia quando necessário."""
    if abs(speed - 1.0) < 1e-6:
        return []
    chain, s = [], speed
    while s < 0.5:
        chain.append("atempo=0.5")
        s /= 0.5
    while s > 2.0:
        chain.append("atempo=2.0")
        s /= 2.0
    chain.append(f"atempo={s:.5f}")
    return chain


@dataclass
class Clip:
    """Representa um clipe de mídia de entrada."""
    path: str
    trim_start: float = 0.0
    trim_end: Optional[float] = None
    speed: float = 1.0
    label: str = ""
    _info: Optional[dict] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if not self.label:
            self.label = f"clip_{uuid.uuid4().hex[:6]}"
        if not 0.25 <= self.speed <= 4.0:
            raise ValueError("A velocidade deve estar entre 0.25 e 4.0.")

    @property
    def info(self) -> dict:
        if self._info is None:
            self._info = probe(self.path)
        return self._info

    @property
    def has_audio(self) -> bool:
        return self.info["has_audio"]

    @property
    def source_end(self) -> float:
        total = self.info["duration"]
        return min(self.trim_end, total) if self.trim_end else total

    @property
    def duration(self) -> float:
        """Duração do clipe na linha do tempo (já considerando corte e velocidade)."""
        d = (self.source_end - self.trim_start) / self.speed
        if d <= 0:
            raise ValueError(f"Trecho inválido em '{os.path.basename(self.path)}'.")
        return d


@dataclass
class TextOverlay:
    text: str
    start: float = 0.0
    end: Optional[float] = None          # None = até o fim do vídeo
    font_size: int = 48
    color: str = "white"
    x: str = "(w-text_w)/2"
    y: str = "h-text_h-60"
    box: bool = True
    box_color: str = "black@0.5"


@dataclass
class MusicTrack:
    path: str
    volume: float = 0.3
    fade_in: float = 2.0
    fade_out: float = 2.0


class VideoEditor:
    """Editor de vídeo programático baseado em FFmpeg (timeline linear)."""

    def __init__(self, output_path: str, fps: int = 30, width: int = 1920, height: int = 1080):
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        self.clips: List[Clip] = []
        self.transitions: Dict[str, Tuple[str, float]] = {}   # label do clipe seguinte -> (nome, duração)
        self.texts: List[TextOverlay] = []
        self.music: Optional[MusicTrack] = None
        self.subtitles: Optional[str] = None
        self.fade_in = 0.0
        self.fade_out = 0.0
        # Codecs padrão
        self.video_codec = "libx264"
        self.audio_codec = "aac"
        self.audio_bitrate = "192k"
        self.crf = 18          # 18-28 é bom; menor = melhor qualidade
        self.preset = "medium"
        self._proc: Optional[subprocess.Popen] = None
        self._cancelled = False
        self._validate_ffmpeg()

    # ------------------------------------------------------------------ setup
    def _validate_ffmpeg(self):
        for exe in ("ffmpeg", "ffprobe"):
            try:
                subprocess.run([exe, "-version"], check=True, capture_output=True)
            except FileNotFoundError:
                raise EnvironmentError(f"{exe} não encontrado. Verifique se o FFmpeg está instalado e no PATH.")

    def add_clip(self, clip: Clip) -> Clip:
        self.clips.append(clip)
        return clip

    def add_video(self, path: str, trim_start: float = 0, trim_end: Optional[float] = None,
                  speed: float = 1.0) -> Clip:
        """Adiciona um arquivo de vídeo à timeline."""
        clip = Clip(path=path, trim_start=trim_start, trim_end=trim_end, speed=speed)
        self.clips.append(clip)
        logger.info(f"Adicionado vídeo: {path} (Clip ID: {clip.label})")
        return clip

    def add_background_music(self, music_path: str, volume: float = 0.3,
                             fade_in: float = 2.0, fade_out: float = 2.0) -> MusicTrack:
        """Música de fundo (repete se for menor que o vídeo) mixada com o áudio existente."""
        self.music = MusicTrack(music_path, volume, fade_in, fade_out)
        return self.music

    add_audio = add_background_music   # compatibilidade com a API original

    def add_text_overlay(self, text: str, start_time: float = 0, end_time: Optional[float] = None,
                         font_size: int = 48, font_color: str = "white",
                         x: str = "(w-text_w)/2", y: str = "h-text_h-60") -> TextOverlay:
        """Adiciona texto na tela (tempos relativos ao vídeo final)."""
        t = TextOverlay(text, start_time, end_time, font_size, font_color, x, y)
        self.texts.append(t)
        return t

    def add_subtitles(self, srt_path: str):
        self.subtitles = srt_path

    def _find_clip_idx(self, label: str) -> int:
        for i, c in enumerate(self.clips):
            if c.label == label:
                return i
        return -1

    def set_transition(self, prev_clip_label: str, next_clip_label: str,
                       transition: str = "fade", duration: float = 1.0):
        """Aplica uma transição entre dois clipes adjacentes."""
        p, n = self._find_clip_idx(prev_clip_label), self._find_clip_idx(next_clip_label)
        if p == -1 or n == -1 or n != p + 1:
            raise ValueError("Transições sequenciais requerem clipes adjacentes.")
        if transition not in TRANSITIONS:
            raise ValueError(f"Transição desconhecida: {transition}")
        self.transitions[next_clip_label] = (transition, float(duration))

    # ------------------------------------------------------------ filter graph
    def _build_graph(self, width: int, height: int, fps: int):
        if not self.clips:
            raise ValueError("Adicione ao menos um clipe.")
        g: List[str] = []
        tmp_files: List[str] = []
        n = len(self.clips)

        # 1) Normaliza cada clipe (corte, velocidade, tamanho, fps, áudio estéreo 48k)
        for i, c in enumerate(self.clips):
            end = f":end={c.source_end:.3f}"
            vf = [f"trim=start={c.trim_start:.3f}{end}", f"setpts=(PTS-STARTPTS)/{c.speed}",
                  f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                  f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2", f"fps={fps}", "setsar=1", "format=yuv420p"]
            g.append(f"[{i}:v]" + ",".join(vf) + f"[v{i}]")
            if c.has_audio:
                af = [f"atrim=start={c.trim_start:.3f}{end}", "asetpts=PTS-STARTPTS"] + _atempo_chain(c.speed) + \
                     ["aresample=48000", "aformat=sample_fmts=fltp:channel_layouts=stereo"]
                g.append(f"[{i}:a]" + ",".join(af) + f"[a{i}]")
            else:  # clipe sem áudio -> silêncio
                g.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={c.duration:.3f},"
                         f"asetpts=PTS-STARTPTS[a{i}]")

        # 2) Junta os clipes (concat ou xfade/acrossfade)
        vcur, acur, total = "v0", "a0", self.clips[0].duration
        for i in range(1, n):
            nd = self.clips[i].duration
            tr = self.transitions.get(self.clips[i].label)
            ov, oa = f"cv{i}", f"ca{i}"
            if tr:
                name, d = tr
                d = max(0.05, min(d, total * 0.9, nd * 0.9))
                g.append(f"[{vcur}][v{i}]xfade=transition={name}:duration={d:.3f}:offset={total - d:.3f}[{ov}]")
                g.append(f"[{acur}][a{i}]acrossfade=d={d:.3f}[{oa}]")
                total += nd - d
            else:
                g.append(f"[{vcur}][{acur}][v{i}][a{i}]concat=n=2:v=1:a=1[{ov}][{oa}]")
                total += nd
            vcur, acur = ov, oa

        counter = [0]

        def nxt(prefix: str) -> str:
            counter[0] += 1
            return f"{prefix}{counter[0]}"

        # 3) Fade global
        if self.fade_in > 0:
            v, a = nxt("vf"), nxt("af")
            g.append(f"[{vcur}]fade=t=in:st=0:d={self.fade_in}[{v}]")
            g.append(f"[{acur}]afade=t=in:st=0:d={self.fade_in}[{a}]")
            vcur, acur = v, a
        if self.fade_out > 0:
            st = max(0.0, total - self.fade_out)
            v, a = nxt("vf"), nxt("af")
            g.append(f"[{vcur}]fade=t=out:st={st:.3f}:d={self.fade_out}[{v}]")
            g.append(f"[{acur}]afade=t=out:st={st:.3f}:d={self.fade_out}[{a}]")
            vcur, acur = v, a

        # 4) Textos
        font = find_font()
        for t in self.texts:
            tf = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
            tf.write(t.text)
            tf.close()
            tmp_files.append(tf.name)
            opts = [f"textfile='{_esc_path(tf.name)}'", "expansion=none"]
            if font:
                opts.append(f"fontfile='{_esc_path(font)}'")
            opts += [f"fontsize={t.font_size}", f"fontcolor={t.color}", f"x={t.x}", f"y={t.y}"]
            if t.box:
                opts += ["box=1", f"boxcolor={t.box_color}", "boxborderw=14"]
            end = t.end if t.end is not None else total
            opts.append(f"enable='between(t,{t.start:.3f},{end:.3f})'")
            v = nxt("vt")
            g.append(f"[{vcur}]drawtext=" + ":".join(opts) + f"[{v}]")
            vcur = v

        # 5) Legendas
        if self.subtitles:
            v = nxt("vs")
            g.append(f"[{vcur}]subtitles='{_esc_path(self.subtitles)}'[{v}]")
            vcur = v

        # 6) Música de fundo (última entrada do FFmpeg)
        if self.music:
            m = self.music
            mf = [f"atrim=duration={total:.3f}", "asetpts=PTS-STARTPTS", f"volume={m.volume}"]
            if m.fade_in > 0:
                mf.append(f"afade=t=in:st=0:d={m.fade_in}")
            if m.fade_out > 0:
                mf.append(f"afade=t=out:st={max(0.0, total - m.fade_out):.3f}:d={m.fade_out}")
            mf += ["aresample=48000", "aformat=channel_layouts=stereo"]
            g.append(f"[{n}:a]" + ",".join(mf) + "[mus]")
            a = nxt("am")
            g.append(f"[{acur}][mus]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[{a}]")
            acur = a

        return ";".join(g), vcur, acur, total, tmp_files

    def build_command(self, preview: bool = False):
        """Monta o comando FFmpeg. Retorna (cmd, duração_total, arquivos_temporários)."""
        width, height, fps, out = self.width, self.height, self.fps, self.output_path
        crf, preset = self.crf, self.preset
        if preview:  # versão rápida e leve para conferir a edição
            width, height = 640, max(2, round(self.height * 640 / self.width / 2) * 2)
            fps, crf, preset = min(fps, 30), 30, "ultrafast"
            base, _ = os.path.splitext(out)
            out = f"{base}_preview.mp4"
        graph, vlabel, alabel, total, tmp = self._build_graph(width, height, fps)

        cmd = ["ffmpeg", "-y", "-hide_banner"]
        for c in self.clips:
            cmd += ["-i", c.path]
        if self.music:
            cmd += ["-stream_loop", "-1", "-i", self.music.path]
        cmd += ["-filter_complex", graph, "-map", f"[{vlabel}]", "-map", f"[{alabel}]",
                "-c:v", self.video_codec, "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-c:a", self.audio_codec, "-b:a", self.audio_bitrate,
                "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", out]
        return cmd, total, tmp, out

    # ----------------------------------------------------------------- export
    def cancel(self):
        self._cancelled = True
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    def export(self, progress_cb: Optional[Callable[[float], None]] = None, preview: bool = False) -> str:
        """Constrói e executa o comando FFmpeg. Retorna o caminho do arquivo gerado."""
        self._cancelled = False
        cmd, total, tmp, out = self.build_command(preview)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        logger.info("Comando: " + " ".join(shlex.quote(a) for a in cmd))
        tail: deque = deque(maxlen=25)
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, encoding="utf-8", errors="replace", bufsize=1)
            for line in self._proc.stdout:
                line = line.strip()
                if line.startswith("out_time_us=") and progress_cb and total > 0:
                    try:
                        progress_cb(min(1.0, int(line.split("=")[1]) / 1_000_000 / total))
                    except ValueError:
                        pass
                elif line and not _PROGRESS_KEYS.match(line):
                    tail.append(line)
            rc = self._proc.wait()
        finally:
            for f in tmp:
                try:
                    os.remove(f)
                except OSError:
                    pass
        if self._cancelled:
            if os.path.exists(out):
                try:
                    os.remove(out)
                except OSError:
                    pass
            raise ExportCancelled()
        if rc != 0:
            raise RuntimeError("FFmpeg falhou:\n" + "\n".join(tail))
        if progress_cb:
            progress_cb(1.0)
        logger.info(f"Exportado: {out}")
        return out


if __name__ == "__main__":
    # Exemplo de uso programático
    ed = VideoEditor("saida.mp4", fps=30, width=1920, height=1080)
    a = ed.add_video("intro.mp4")
    b = ed.add_video("aula.mp4", trim_start=5, trim_end=60)
    ed.set_transition(a.label, b.label, "fade", 1.0)
    ed.add_text_overlay("Meu Canal", 0, 4, font_size=64)
    ed.add_background_music("musica.mp3", volume=0.2)
    ed.fade_out = 2
    ed.export(lambda p: print(f"{p:.0%}"))
