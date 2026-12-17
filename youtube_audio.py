
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp
import imageio_ffmpeg


def is_youtube_url(url):
    host = (urlparse(url).hostname or "").lower()

    return (
        host == "youtu.be"
        or host.endswith(".youtube.com")
        or host == "youtube.com"
    )


def download_youtube_audio(url, output_dir):
    if not is_youtube_url(url):
        raise ValueError("Please enter a valid YouTube URL.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "youtube_audio.mp3"

    for old_file in output_dir.glob("youtube_audio.*"):
        old_file.unlink(missing_ok=True)

    def check_duration(info, *, incomplete):
        duration = info.get("duration")

        if duration and duration > 600:
            return "Please use a video that is 10 minutes or shorter."

        return None

    options = {
        "format": "bestaudio/best",
        "outtmpl": str(output_dir / "youtube_audio.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "max_filesize": 40 * 1024 * 1024,
        "match_filter": check_duration,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "128",
        }],
    }

    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)

        if not output_path.exists():
            raise RuntimeError("YouTube audio could not be prepared.")

        return output_path, info.get("title", "YouTube audio")

    except Exception as error:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not process this YouTube video: {error}"
        ) from error
