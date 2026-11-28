import torch
import librosa
from transformers import pipeline

class ASRModule:
    def __init__(self, model_path="./models/PhoWhisper-medium-finetuned"): 
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_path,
            tokenizer=model_path,
            feature_extractor=model_path,
            device=device,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            generate_kwargs={
                "language": "vi",
                "task": "transcribe",
                "condition_on_prev_tokens": False,
            },
        )

    def transcribe(self, audio_path):
        try:
            # Dùng librosa load âm thanh, ép về 16kHz
            audio_array, sampling_rate = librosa.load(audio_path, sr=16000)
            
            # Truyền mảng âm thanh trực tiếp vào pipeline
            result = self.pipe({"raw": audio_array, "sampling_rate": sampling_rate})
            return result["text"].strip()
        except Exception as e:
            print(f"Lỗi đọc audio {audio_path}: {e}")
            return ""