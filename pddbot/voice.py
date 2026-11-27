"""Local CPU speech recognition: no voice upload to a third-party AI endpoint."""
import asyncio
from io import BytesIO
from .ai import UserError


class WhisperTranscriber:
    def __init__(self, model='small', model_factory=None):
        self.name, self.model, self.factory = model, None, model_factory
        self.inflight = None

    def load(self):
        if self.model is None:
            if self.factory is None:
                from faster_whisper import WhisperModel
                self.factory = WhisperModel
                if self.name == 'small':
                    from huggingface_hub import snapshot_download
                    self.name = snapshot_download('Systran/faster-whisper-small',
                        revision='536b0662742c02347bc0e980a01041f333bce120',
                        allow_patterns=['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.*'])
            self.model = self.factory(self.name, device='cpu', compute_type='int8', cpu_threads=2, num_workers=1)
        return self.model

    def recognize(self, data):
        model = self.load()
        segments, _ = model.transcribe(BytesIO(data), language='ru', beam_size=5,
                                      vad_filter=True, condition_on_previous_text=False)
        result = ' '.join(segment.text.strip() for segment in segments).strip()
        if not result:
            raise UserError('Голос не удалось разобрать. Повторите вопрос или напишите текстом.')
        if len(result) > 6000:
            raise UserError('Голосовой вопрос слишком длинный. Разделите его на несколько вопросов.')
        return result

    async def transcribe(self, data):
        # A cancelled job cannot interrupt native ASR. Wait for its bounded
        # thread before starting another one, without blocking the event loop.
        if self.inflight and not self.inflight.done():
            await asyncio.shield(self.inflight)
        self.inflight = asyncio.create_task(asyncio.to_thread(self.recognize, data))
        return await asyncio.shield(self.inflight)
