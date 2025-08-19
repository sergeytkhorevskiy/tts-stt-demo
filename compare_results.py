#!/usr/bin/env python3
"""
compare_results.py

Скрипт для порівняння оригінальних текстів з розпізнаними STT результатами
"""

import pandas as pd
from pathlib import Path

def compare_transcripts():
    # Завантажуємо дані
    transcripts_df = pd.read_csv("outputs_stt/transcripts.csv")
    ground_truth_df = pd.read_csv("outputs_stt/ground_truth.csv")
    
    # Об'єднуємо дані
    merged_df = transcripts_df.merge(ground_truth_df, on="file", how="inner")
    
    print("=" * 80)
    print("ПОРІВНЯННЯ ОРИГІНАЛЬНИХ ТЕКСТІВ З РОЗПІЗНАНИМИ")
    print("=" * 80)
    
    total_files = len(merged_df)
    perfect_matches = 0
    
    for idx, row in merged_df.iterrows():
        file_name = row['file']
        original = row['ground_truth']
        recognized = row['transcript']
        
        # Перевіряємо чи тексти ідентичні
        is_perfect = original.strip() == recognized.strip()
        if is_perfect:
            perfect_matches += 1
            status = "✅ ІДЕНТИЧНО"
        else:
            status = "❌ РІЗНІ"
        
        print(f"\n{idx+1}. {file_name} - {status}")
        print(f"   Оригінал:    {original}")
        print(f"   Розпізнано:  {recognized}")
        
        if not is_perfect:
            # Показуємо різниці
            orig_words = set(original.lower().split())
            rec_words = set(recognized.lower().split())
            missing = orig_words - rec_words
            extra = rec_words - orig_words
            
            if missing:
                print(f"   Пропущено:   {missing}")
            if extra:
                print(f"   Додано:      {extra}")
    
    print("\n" + "=" * 80)
    print(f"ЗАГАЛЬНА СТАТИСТИКА:")
    print(f"Всього файлів: {total_files}")
    print(f"Ідеальних збігів: {perfect_matches}")
    print(f"Точність: {perfect_matches/total_files*100:.1f}%")
    print("=" * 80)

if __name__ == "__main__":
    compare_transcripts()
