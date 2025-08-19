#!/usr/bin/env python3
"""
tts_script.py

Скрипт для синтезу мовлення (TTS) з використанням відкритих моделей 
(Coqui TTS, XTTS2, FastPitch, тощо). Текст зчитується з CSV/JSON і 
зберігається у вигляді .wav файлів.

Варіанти:
1. Простий — синтез одного рядка тексту.
2. Деталізований — зчитати список речень і зберегти окремі файли.
3. Кілька голосів / кілька мов (якщо підтримується моделлю).
"""

import os
import argparse
import pandas as pd
from pathlib import Path

try:
    from TTS.api import TTS
except ImportError:
    TTS = None


def load_model(model_name: str):
    if TTS is None:
        raise ImportError("Встанови пакет coqui-tts (pip install TTS)")
    print(f"[INFO] Завантаження моделі {model_name}...")
    try:
        return TTS(model_name)
    except Exception as e:
        print(f"[ERROR] Помилка завантаження моделі {model_name}: {e}")
        print("[INFO] Спробуємо завантажити резервну модель...")
        backup_model = "tts_models/en/ljspeech/tacotron2-DDC"
        print(f"[INFO] Завантаження резервної моделі {backup_model}...")
        return TTS(backup_model)


def get_supported_languages(model_name: str):
    """Отримує список підтримуваних мов для моделі"""
    try:
        tts = TTS(model_name)
        if hasattr(tts, 'languages') and tts.languages:
            return tts.languages
        else:
            return ["en"]  # За замовчуванням англійська
    except:
        return ["en"]


def get_available_multilingual_models():
    """Повертає список доступних мультимовних моделей"""
    if TTS is None:
        return []
    
    models = TTS.list_models()
    multilingual_models = [
        "tts_models/multilingual/multi-dataset/xtts_v2",
        "tts_models/multilingual/multi-dataset/your_tts",
        "tts_models/en/ljspeech/tacotron2-DDC",
    ]
    return [m for m in models if any(mm in m for mm in multilingual_models)]


def get_available_speakers_for_model(tts):
    """Безпечно отримує список доступних спікерів для моделі"""
    try:
        if hasattr(tts, 'speakers') and tts.speakers:
            return tts.speakers
        return []
    except:
        return []

def synthesize_text(tts, text: str, out_path: str, speaker: str = None, language: str = None):
    """
    Синтезує аудіо з тексту.
    """
    try:
        # Перевіряємо чи модель мультиспікерна
        available_speakers = get_available_speakers_for_model(tts)
        
        if available_speakers and len(available_speakers) > 0:
            # Модель мультиспікерна
            if speaker and speaker != "None":
                # Використовуємо вказаного спікера
                tts.tts_to_file(text=text, speaker=speaker, language=language, file_path=out_path)
            else:
                # Використовуємо першого доступного спікера
                default_speaker = available_speakers[0]
                print(f"[INFO] Використовуємо спікера: {default_speaker}")
                tts.tts_to_file(text=text, speaker=default_speaker, language=language, file_path=out_path)
        else:
            # Модель не мультиспікерна
            if speaker and speaker != "None" and language:
                tts.tts_to_file(text=text, speaker=speaker, language=language, file_path=out_path)
            elif speaker and speaker != "None":
                tts.tts_to_file(text=text, speaker=speaker, file_path=out_path)
            elif language:
                tts.tts_to_file(text=text, language=language, file_path=out_path)
            else:
                tts.tts_to_file(text=text, file_path=out_path)
        return True
    except Exception as e:
        print(f"[ERROR] Помилка синтезу: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Text-to-Speech Script")
    parser.add_argument("--model", type=str, default="tts_models/multilingual/multi-dataset/your_tts",
                        help="Назва моделі з HuggingFace або Coqui TTS")
    parser.add_argument("--infile", type=str, required=False,
                        help="Вхідний файл (CSV або JSON)")
    parser.add_argument("--input_file", type=str, required=False,
                        help="Вхідний файл (альтернатива до --infile)")
    parser.add_argument("--input_text", type=str, required=False,
                        help="Текст для синтезу (альтернатива до --infile)")
    parser.add_argument("--outdir", type=str, default="tts_out",
                        help="Директорія для збереження wav")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Альтернативна назва для --outdir")
    parser.add_argument("--output", type=str, default=None,
                        help="Альтернативна назва для --outdir")
    parser.add_argument("--column", type=str, default="text",
                        help="Назва колонки з текстом у CSV/JSON")
    parser.add_argument("--speaker", type=str, default=None,
                        help="Ім'я спікера (якщо модель мультіспікерна)")
    parser.add_argument("--language", type=str, default=None,
                        help="Мова (якщо модель мультимовна)")
    parser.add_argument("--list_models", action="store_true",
                        help="Показати доступні мультимовні моделі")
    parser.add_argument("--list_languages", action="store_true",
                        help="Показати підтримувані мови для моделі")
    parser.add_argument("--check_languages", type=str, default=None,
                        help="Перевірити підтримувані мови для конкретної моделі")
    parser.add_argument("--list_speakers", action="store_true",
                        help="Показати доступних спікерів для моделі")
    args = parser.parse_args()

    # Показати доступні моделі
    if args.list_models:
        print("[INFO] Доступні мультимовні моделі:")
        models = get_available_multilingual_models()
        for i, model in enumerate(models, 1):
            languages = get_supported_languages(model)
            print(f"  {i}. {model} - мови: {languages}")
        return

    # Перевірити мови конкретної моделі
    if args.check_languages:
        languages = get_supported_languages(args.check_languages)
        print(f"[INFO] Модель {args.check_languages} підтримує мови: {languages}")
        return

    # Показати мови поточної моделі
    if args.list_languages:
        languages = get_supported_languages(args.model)
        print(f"[INFO] Модель {args.model} підтримує мови: {languages}")
        return

    # Показати спікерів поточної моделі
    if args.list_speakers:
        try:
            tts = load_model(args.model)
            speakers = get_available_speakers_for_model(tts)
            if speakers:
                print(f"[INFO] Модель {args.model} має спікерів: {speakers}")
            else:
                print(f"[INFO] Модель {args.model} не має спікерів")
        except Exception as e:
            print(f"[ERROR] Помилка завантаження моделі: {e}")
        return

    # Перевірка аргументів
    if not args.infile and not args.input_file and not args.input_text:
        parser.error("Потрібно вказати або --infile/--input_file, або --input_text")

    # Визначення вхідного файлу
    input_file = args.input_file if args.input_file else args.infile

    # Визначення вихідної директорії
    outdir = args.output if args.output else (args.output_dir if args.output_dir else args.outdir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    tts = load_model(args.model)

    # Обробка тексту
    if args.input_text:
        # Прямий текст
        texts = [{"text": args.input_text, "language": args.language, "speaker": args.speaker}]
        print(f"[INFO] Синтез тексту: {args.input_text}")
    else:
        # Файл з текстом
        infile = Path(input_file)
        if infile.suffix.lower() == ".csv":
            df = pd.read_csv(infile)
            texts = []
            for _, row in df.iterrows():
                text_data = {
                    "text": row[args.column],
                    "language": row.get("language", args.language),
                    "speaker": row.get("speaker", args.speaker)
                }
                texts.append(text_data)
        elif infile.suffix.lower() == ".json":
            df = pd.read_json(infile)
            texts = []
            for _, row in df.iterrows():
                text_data = {
                    "text": row[args.column],
                    "language": row.get("language", args.language),
                    "speaker": row.get("speaker", args.speaker)
                }
                texts.append(text_data)
        else:
            raise ValueError("Підтримуються тільки CSV та JSON")

    # Генерація
    successful = 0
    for i, text_data in enumerate(texts, start=1):
        txt = text_data["text"]
        language = text_data["language"]
        speaker = text_data["speaker"]
        
        # Створюємо назву файлу з мовою
        lang_suffix = f"_{language}" if language else ""
        out_path = outdir / f"tts_{i}{lang_suffix}.wav"
        
        print(f"[INFO] Синтез {i}: {txt[:50]}... (мова: {language}, спікер: {speaker})")
        
        if synthesize_text(tts, txt, str(out_path), speaker, language):
            print(f"[DONE] {i}: {txt[:50]}... → {out_path}")
            successful += 1
        else:
            print(f"[FAILED] {i}: {txt[:50]}...")
    
    print(f"[INFO] Успішно згенеровано {successful}/{len(texts)} файлів у {outdir}")

    print(f"[INFO] Всі файли збережено у {outdir}")


if __name__ == "__main__":
    main()
