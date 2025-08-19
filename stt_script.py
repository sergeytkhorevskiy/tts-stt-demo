#!/usr/bin/env python3
"""
stt_script.py

Скрипт для розпізнавання мовлення (STT) з використанням моделей OpenAI Whisper
або NVIDIA NeMo ASR. Результати зберігаються у CSV або JSON.

Варіанти:
1. Простий — розпізнати один .wav
2. Деталізований — обробити всі .wav у папці
3. Додатковий — порахувати WER, якщо є ground truth
"""

import os
import argparse
import pandas as pd
import torch
import librosa
from pathlib import Path

try:
    import whisper
except ImportError:
    whisper = None

try:
    from nemo.collections.asr.models import ASRModel
except ImportError:
    ASRModel = None

try:
    from jiwer import wer
except ImportError:
    wer = None


def load_model(backend: str, model_name: str = "base"):
    if backend == "whisper":
        if whisper is None:
            raise ImportError("Встанови пакет openai-whisper")
        return whisper.load_model(model_name)
    elif backend == "nemo":
        if ASRModel is None:
            raise ImportError("Встанови nemo-toolkit[asr]")
        return ASRModel.from_pretrained(model_name)
    else:
        raise ValueError(f"Невідомий бекенд: {backend}")


def transcribe_file(model, backend: str, file_path: str):
    if backend == "whisper":
        try:
            # Спробуємо стандартний підхід
            result = model.transcribe(file_path)
            return result["text"].strip()
        except FileNotFoundError:
            # Якщо ffmpeg не знайдено, використовуємо librosa
            print(f"[INFO] Використовуємо librosa для завантаження {file_path}")
            audio, sr = librosa.load(file_path, sr=16000)
            result = model.transcribe(audio)
            return result["text"].strip()
    elif backend == "nemo":
        audio, sr = librosa.load(file_path, sr=16000)
        return model.transcribe([audio])[0]
    else:
        raise ValueError(f"Невідомий бекенд: {backend}")


def main():
    parser = argparse.ArgumentParser(description="Speech-to-Text Script")
    parser.add_argument("--backend", type=str, default="whisper",
                        choices=["whisper", "nemo"], help="Який движок STT використовувати")
    parser.add_argument("--model", type=str, default="base",
                        help="Назва моделі (наприклад whisper 'base'/'small'/'large', або NeMo)")
    parser.add_argument("--indir", type=str, required=True,
                        help="Директорія з wav файлами або шлях до одного файлу")
    parser.add_argument("--out", type=str, default="outputs_stt/transcripts.csv",
                        help="Куди зберігати результат (CSV або JSON)")
    parser.add_argument("--gt", type=str, default=None,
                        help="CSV з ground truth (для обчислення WER)")
    args = parser.parse_args()

    model = load_model(args.backend, args.model)

    # Створюємо директорію для виводу, якщо вона не існує
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Визначаємо чи вхід — один файл чи папка
    in_path = Path(args.indir)
    files = []
    if in_path.is_file():
        files = [in_path]
    else:
        files = list(in_path.glob("*.wav"))
    
    print(f"[INFO] Знайдено {len(files)} файлів для обробки")
    for f in files:
        print(f"[INFO] Файл: {f}")

    results = []
    for f in files:
        print(f"[INFO] Обробляємо файл: {f.name}")
        try:
            text = transcribe_file(model, args.backend, str(f))
            results.append({"file": f.name, "transcript": text})
            print(f"[DONE] {f.name} → {text}")
        except Exception as e:
            print(f"[ERROR] Помилка обробки {f.name}: {e}")
            results.append({"file": f.name, "transcript": f"ERROR: {e}"})

    df = pd.DataFrame(results)

    # Якщо ground truth → порахувати WER
    if args.gt:
        if wer is None:
            raise ImportError("Встанови jiwer для підрахунку WER")
        gt_df = pd.read_csv(args.gt)
        merged = df.merge(gt_df, on="file", how="inner")
        merged["wer"] = merged.apply(lambda row: wer(row["ground_truth"], row["transcript"]), axis=1)
        df = merged

    # Збереження
    if args.out.endswith(".json"):
        df.to_json(args.out, orient="records", force_ascii=False, indent=2)
    else:
        df.to_csv(args.out, index=False)

    print(f"Результати збережено у {args.out}")


if __name__ == "__main__":
    main()
