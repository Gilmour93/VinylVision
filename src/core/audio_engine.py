"""
Audio Engine for VinylVision: Real-time FFT with Auto-Gain, 
Shazam Fingerprinting with Measured Latency Compensation, and Synced Lyrics.
"""

import threading
import time
import asyncio
import numpy as np
import sounddevice as sd
import requests
import io
import wave
import re
from typing import Optional, List, Tuple
from loguru import logger
from shazamio import Shazam


class AudioEngine:
    def __init__(
        self,
        sample_rate: int = 44100,
        block_size: int = 1024,
        n_fft_bands: int = 24,
        silence_rms_threshold: float = 0.015,
        silence_timeout_sec: float = 5.0,
    ):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.n_fft_bands = n_fft_bands
        self.silence_rms_threshold = silence_rms_threshold
        self.silence_timeout_sec = silence_timeout_sec
        
        self.running = False
        self.stream: Optional[sd.InputStream] = None
        self.fft_data = np.zeros(self.n_fft_bands, dtype=np.float32)
        
        # Auto-Gain for FFT equalizer
        self.peak_energy = 0.05
        
        # Track, offset, and lyrics state management
        self.current_artist: Optional[str] = None
        self.current_track: Optional[str] = None
        self.current_duration: float = 0.0
        self.current_offset: float = 0.0
        self.playback_start_time: float = 0.0
        self.lyrics_lines: List[Tuple[float, str]] = []
        self.is_identifying = False
        self.channels = 1

        # Capture audio samples for Shazam directly from the FFT stream
        self._capture_lock = threading.Lock()
        self._capture_chunks: List[np.ndarray] = []
        self._capture_samples = 0
        self._capturing = False

        # Reset current track after N consecutive failed recognitions (fallback when room is noisy)
        self._no_match_count = 0
        self.NO_MATCH_RESET = 3

        # Real-time RMS silence detection
        self.current_rms: float = 0.0
        self._music_rms: float = 0.0
        self.last_audio_activity_time: float = time.time()
        self._last_rms_log_time: float = 0.0
        self.is_audio_active: bool = False

        self.shazam = Shazam()

    def start(self):
        """Start audio streaming capture with automatic supported format detection."""
        if self.running:
            return
            
        fallback_configs = [
            (self.sample_rate, 1),
            (48000, 1),
            (44100, 2),
            (48000, 2),
            (16000, 1)
        ]
        
        try:
            default_device = sd.query_devices(kind='input')
            native_rate = int(default_device.get('default_samplerate', 44100))
            fallback_configs.insert(0, (native_rate, 1))
            fallback_configs.insert(1, (native_rate, 2))
        except Exception:
            pass

        stream_opened = False
        for rate, channels in fallback_configs:
            try:
                self.stream = sd.InputStream(
                    channels=channels,
                    samplerate=rate,
                    blocksize=self.block_size,
                    callback=self._audio_callback
                )
                self.stream.start()
                self.sample_rate = rate
                self.channels = channels
                self.last_audio_activity_time = time.time()
                self.is_audio_active = False
                self.running = True
                stream_opened = True
                logger.info(f"Audio Engine started successfully: {rate} Hz, {channels} ch")
                break
            except Exception as e:
                logger.debug(f"Audio format {rate} Hz / {channels} ch not supported: {e}")
                continue

        if not stream_opened:
            logger.error("Unable to open microphone: no supported audio format found.")
            self.running = False

    def _audio_callback(self, indata, frames, time_info, status):
        """Real-time FFT computation supporting both mono and multi-channel input."""
        if status:
            logger.debug(f"Audio stream status: {status}")
            
        audio_samples = indata[:, 0]

        # Real-time RMS silence detection (smoothed to ignore brief clicks/pops)
        now = time.time()
        rms = float(np.sqrt(np.mean(audio_samples ** 2)))
        self.current_rms = self.current_rms * 0.85 + rms * 0.15
        adaptive_thresh = min(0.06, self._music_rms * 0.25) if self._music_rms > 0.0 else 0.0
        threshold = max(self.silence_rms_threshold, adaptive_thresh)

        if self.current_rms >= threshold:
            self.last_audio_activity_time = now
            self.is_audio_active = True
            if self.current_track:
                self._music_rms = (
                    self.current_rms if self._music_rms == 0.0
                    else (self._music_rms * 0.995 + self.current_rms * 0.005)
                )
        elif (now - self.last_audio_activity_time) >= self.silence_timeout_sec:
            self.is_audio_active = False
            if self.current_track is not None:
                logger.info(
                    f"[⏸] Audio silence detected ({self.silence_timeout_sec:.0f}s): "
                    f"stopping track playback & lyrics."
                )
                self._reset_track_state()

        if now - self._last_rms_log_time >= 3.0:
            self._last_rms_log_time = now
            logger.debug(
                f"[Audio] RMS={self.current_rms:.4f} | threshold={threshold:.4f} | active={self.is_audio_active}"
            )

        # If an identification is in progress, accumulate raw samples
        if self._capturing:
            with self._capture_lock:
                if self._capturing:
                    self._capture_chunks.append(audio_samples.copy())
                    self._capture_samples += len(audio_samples)
        windowed = audio_samples * np.hanning(len(audio_samples))
        fft_vals = np.abs(np.fft.rfft(windowed))
        
        # Logarithmic band grouping
        bands = np.zeros(self.n_fft_bands, dtype=np.float32)
        indices = np.logspace(0, np.log10(len(fft_vals) - 1), self.n_fft_bands + 1).astype(int)
        
        for i in range(self.n_fft_bands):
            start_idx = indices[i]
            end_idx = max(start_idx + 1, indices[i+1])
            band_val = np.mean(fft_vals[start_idx:end_idx])
            bands[i] = band_val

        current_max = float(np.max(bands))
        self.peak_energy = max(self.peak_energy * 0.992, current_max, 0.005)
        
        normalized = bands / self.peak_energy
        normalized = np.clip(normalized, 0.0, 1.0)
        normalized = np.sqrt(normalized)

        self.fft_data = self.fft_data * 0.6 + normalized * 0.4

    def stop(self):
        """Stop audio capture."""
        self.running = False
        self._capturing = False
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        logger.info("Audio Engine stopped")

    def get_fft_spectrum(self) -> np.ndarray:
        """Return bar heights in the range [0.0, 1.0]."""
        return self.fft_data.copy()

    def get_lyrics_state(self) -> Tuple[List[str], int]:
        """Return the full list of lyric lines and the active line index for smooth scrolling."""
        lines = self.lyrics_lines
        if not lines:
            return [], -1

        now = time.time()
        start_t = self.playback_start_time
        elapsed = max(0.0, now - start_t) if start_t > 0.0 else self.current_offset

        texts: List[str] = []
        current_idx = 0
        for idx, item in enumerate(lines):
            t_sec = 0.0
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                try:
                    t_sec = float(item[0])
                except (ValueError, TypeError):
                    t_sec = 0.0
                texts.append(str(item[1]).strip())
            elif isinstance(item, dict):
                t_sec = float(item.get('time', item.get('timestamp', item.get('seconds', 0.0))))
                texts.append(str(item.get('text', item.get('line', ''))).strip())
            else:
                texts.append(str(item).strip())

            if elapsed >= t_sec:
                current_idx = idx

        return texts, current_idx

    def get_7_lyrics_lines(self) -> Tuple[str, str, str, str, str, str, str]:
        """Return the 7 synchronized lines (p3, p2, p1, curr, n1, n2, n3) relative to the measured real offset."""
        texts, current_idx = self.get_lyrics_state()
        if not texts:
            return "", "", "", "", "", "", ""

        def _get(i: int) -> str:
            return texts[i] if 0 <= i < len(texts) else ""

        return (
            _get(current_idx - 3),
            _get(current_idx - 2),
            _get(current_idx - 1),
            _get(current_idx),
            _get(current_idx + 1),
            _get(current_idx + 2),
            _get(current_idx + 3),
        )

    def trigger_background_identify(self):
        """Start Shazam acoustic fingerprinting in a background thread."""
        if self.is_identifying or not self.running or not self.is_audio_active:
            return
        threading.Thread(target=self._run_async_shazam, daemon=True).start()

    def _run_async_shazam(self):
        self.is_identifying = True
        try:
            asyncio.run(self._identify_task())
        except Exception as e:
            logger.error(f"Shazam identification error: {e}")
        finally:
            self.is_identifying = False

    async def _record_from_stream(self, seconds: float) -> Tuple[Optional[np.ndarray], float]:
        """
        Capture `seconds` of audio from the already open stream (same device and
        sample rate as the FFT visualizer), without opening a second stream via sd.rec().

        Returns:
            (mono float32 samples or None, exact recording start timestamp)
        """
        target = int(seconds * self.sample_rate)
        with self._capture_lock:
            self._capture_chunks = []
            self._capture_samples = 0
            self._capturing = True
        t_start = time.time()
        deadline = t_start + seconds + 3.0

        try:
            while time.time() < deadline:
                with self._capture_lock:
                    collected = self._capture_samples
                if collected >= target or not self.running:
                    break
                await asyncio.sleep(0.05)
        finally:
            with self._capture_lock:
                self._capturing = False
                chunks = self._capture_chunks
                self._capture_chunks = []
                self._capture_samples = 0

        if not chunks:
            return None, t_start
        audio = np.concatenate(chunks)
        if len(audio) < int(target * 0.8):
            return None, t_start
        return audio[:target], t_start

    @staticmethod
    def _parse_duration(text: str) -> float:
        """Convert 'm:ss' or 'h:mm:ss' to seconds (0.0 if invalid)."""
        try:
            parts = [float(p) for p in text.strip().split(':')]
        except ValueError:
            return 0.0
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        return 0.0

    def _fetch_duration_itunes(self, artist: str, title: str) -> float:
        """Fallback: fetch track duration from the iTunes Search API."""
        try:
            resp = requests.get(
                "https://itunes.apple.com/search",
                params={"term": f"{artist} {title}", "entity": "song", "limit": 1},
                headers={"User-Agent": "VinylVision/1.0"},
                timeout=3,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("resultCount", 0) > 0:
                    return float(data["results"][0].get("trackTimeMillis", 0)) / 1000.0
        except Exception as e:
            logger.debug(f"iTunes duration unavailable: {e}")
        return 0.0

    def _reset_track_state(self):
        """Clear the current track state (e.g., record stopped or needle lifted)."""
        self.current_track = None
        self.current_artist = None
        self.current_duration = 0.0
        self.current_offset = 0.0
        self.playback_start_time = 0.0
        self.lyrics_lines = []
        self._music_rms = 0.0

    async def _identify_task(self):
        logger.debug("[🎙] Recording 4.0s for Shazam...")
        record_sec = 4.0

        try:
            # 1. Capture samples from the already open stream.
            # t_record_start is the exact start of the sampling window.
            audio_rec, t_record_start = await self._record_from_stream(record_sec)
            if audio_rec is None:
                logger.warning("[✖] Incomplete audio recording, skipping identification.")
                return

            pcm = (np.clip(audio_rec, -1.0, 1.0) * 32767.0).astype(np.int16)

            # 2. Build in-memory WAV buffer
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(self.sample_rate)
                wav_file.writeframes(pcm.tobytes())

            wav_bytes = wav_buffer.getvalue()

            # 3. Send fingerprint and wait for network response
            logger.debug("[🔍] Sending fingerprint to Shazam...")
            t_network_start = time.time()
            out = await self.shazam.recognize(wav_bytes)
            t_response_received = time.time()

            if not self.running or not self.is_audio_active:
                logger.debug("[⏸] Audio stopped while Shazam request was in flight; ignoring result.")
                return

            if not out or not out.get('track'):
                self._no_match_count += 1
                logger.debug("[✖] Shazam: No track recognized in this snippet.")
                if self._no_match_count >= self.NO_MATCH_RESET and self.current_track:
                    logger.info("[⏹] Consecutive misses reached: resetting current track.")
                    self._reset_track_state()
                return

            self._no_match_count = 0
            track_info = out['track']
            title = track_info.get('title', '')
            artist = track_info.get('subtitle', '')
            matches = out.get('matches', [])
            raw_offset = float(matches[0].get('offset', 0.0)) if matches else 0.0

            # 4. ACCURATE TIME MEASUREMENT:
            # raw_offset corresponds to the song timestamp at t_record_start.
            # Lead lyrics by 0.6s to align text with speaker audio.
            SYNC_LEAD_SEC = 0.60

            # Absolute track start time (T0)
            measured_playback_start = t_record_start - raw_offset - SYNC_LEAD_SEC

            # Real-time playback position at rendering time
            current_exact_offset = t_response_received - measured_playback_start
            network_delay = t_response_received - t_network_start

            # 5. Extract track duration from Shazam metadata
            duration_sec = 0.0
            for section in track_info.get('sections', []):
                for meta in section.get('metadata', []):
                    if meta.get('title', '').lower() in ['duration', 'durata', 'length']:
                        parsed = self._parse_duration(meta.get('text', ''))
                        if parsed > 0:
                            duration_sec = parsed

            is_new_song = (self.current_track != title or self.current_artist != artist)

            if is_new_song:
                # Immediately clear previous lyrics so the UI never displays the new
                # title together with lines from the previous track.
                self.lyrics_lines = []
                self.current_duration = duration_sec

            self.current_track = title
            self.current_artist = artist
            self.current_offset = current_exact_offset
            self.playback_start_time = measured_playback_start

            # Duration fallback (only for new songs or when duration is still unknown)
            if duration_sec <= 0.0 and (is_new_song or self.current_duration <= 0.0):
                duration_sec = await asyncio.to_thread(self._fetch_duration_itunes, artist, title)
            if duration_sec > 0.0:
                self.current_duration = duration_sec

            dur_str = (
                f"{int(self.current_duration // 60)}:{int(self.current_duration % 60):02d}"
                if self.current_duration > 0 else "N/A"
            )
            logger.info(
                f"[✔] Shazam Match: {artist} - {title} | "
                f"Real position: {current_exact_offset:.2f}s | "
                f"Duration: {dur_str} | "
                f"Measured network latency: {network_delay:.2f}s"
            )

            if is_new_song:
                await asyncio.to_thread(self._fetch_lyrics, artist, title)

        except Exception as e:
            logger.error(f"Error during audio identification: {e}")

    def _fetch_lyrics(self, artist: str, track: str):
        """Download synchronized lyrics (.lrc) from LRCLIB."""
        try:
            clean_track = re.sub(r'\(.*?\)|\[.*?\]', '', track).strip()
            clean_track = re.sub(r'\s*-\s*(Remaster|Remastered|Live|Mono|Stereo|Edit|Single Version).*$', '', clean_track, flags=re.IGNORECASE).strip()
            clean_artist = artist.split('feat.')[0].split('Featuring')[0].strip()

            logger.info(f"Searching LRCLIB lyrics for: '{clean_artist}' - '{clean_track}'")

            headers = {"User-Agent": "VinylVision/1.0"}
            plain_fallback = None

            # 1. Endpoint /api/get
            resp = requests.get(
                "https://lrclib.net/api/get", 
                params={"artist_name": clean_artist, "track_name": clean_track}, 
                headers=headers, 
                timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("syncedLyrics"):
                    self.lyrics_lines = self._parse_lrc(data["syncedLyrics"])
                    logger.info(f"[✔] Synced lyrics attached (Direct): {len(self.lyrics_lines)} lines")
                    return
                elif data.get("plainLyrics"):
                    plain_fallback = data.get("plainLyrics")

            # 2. Endpoint /api/search
            resp_search = requests.get(
                "https://lrclib.net/api/search", 
                params={"q": f"{clean_artist} {clean_track}"}, 
                headers=headers, 
                timeout=5
            )
            if resp_search.status_code == 200:
                results = resp_search.json()
                if isinstance(results, list):
                    for res in results:
                        if res.get("syncedLyrics"):
                            self.lyrics_lines = self._parse_lrc(res["syncedLyrics"])
                            logger.info(f"[✔] Synced lyrics attached (Search): {len(self.lyrics_lines)} lines")
                            return
                        if not plain_fallback and res.get("plainLyrics"):
                            plain_fallback = res.get("plainLyrics")

            # 3. Distributed plain-text lyrics fallback
            if plain_fallback:
                raw_lines = [l.strip() for l in plain_fallback.splitlines() if l.strip()]
                if raw_lines:
                    self.lyrics_lines = [(i * 4.5, line) for i, line in enumerate(raw_lines)]
                    return

            self.lyrics_lines = [(0.0, "Lyrics not available")]

        except Exception as e:
            logger.error(f"Error fetching lyrics: {e}")
            self.lyrics_lines = [(0.0, "Lyrics connection error")]

    def _parse_lrc(self, lrc_text: str) -> List[Tuple[float, str]]:
        lines = []
        for raw_line in lrc_text.splitlines():
            raw_line = raw_line.strip()
            if raw_line.startswith('[') and ']' in raw_line:
                tag_end = raw_line.find(']')
                time_str = raw_line[1:tag_end]
                text = raw_line[tag_end+1:].strip()
                try:
                    parts = time_str.split(':')
                    if len(parts) == 2:
                        minutes = float(parts[0])
                        seconds = float(parts[1])
                        total_sec = minutes * 60.0 + seconds
                        lines.append((total_sec, text))
                except ValueError:
                    continue
        lines.sort(key=lambda x: x[0])
        return lines