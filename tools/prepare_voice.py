"""Warm up the local open-source recognizer; no user audio is involved."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pddbot.voice import WhisperTranscriber

WhisperTranscriber(os.getenv('WHISPER_MODEL', 'small')).load()
print('Local speech model ready.')
