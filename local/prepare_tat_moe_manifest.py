#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Sequence, Tuple, Union
from tqdm import tqdm
import unicodedata
import logging
from transformers import logging as hf_logging

from lhotse import RecordingSet, SupervisionSet
from lhotse.audio import Recording, AudioSource
from lhotse.supervision import SupervisionSegment
from lhotse.recipes.utils import read_manifests_if_cached
from lhotse.utils import Pathlike
from lhotse.qa import fix_manifests, validate_recordings_and_supervisions

hf_logging.set_verbosity_debug()
hf_logging.enable_default_handler()
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

from transformers import AutoModelForCausalLM, AutoTokenizer, TextGenerationPipeline
import torch
import accelerate



'''
python prepare_tat_moe_manifest.py \
    --corpus-dir /share/nas169/jasonsung/tat_finetune/data/TAT-MOE-selected \
    --json-dir /share/nas169/jasonsung/tat_finetune/data/TAT-MOE-json-selected_fixed \
    --output-dir data/manifests \
'''
def get_pipeline(path: str, tokenizer: AutoTokenizer, accelerator: accelerate.Accelerator) -> TextGenerationPipeline:
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16, device_map='auto', trust_remote_code=True)
    terminators = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    pipeline = TextGenerationPipeline(
        model=model, tokenizer=tokenizer, 
        num_workers=accelerator.state.num_processes*4, 
        pad_token_id=tokenizer.pad_token_id, eos_token_id=terminators)
    return pipeline

model_dir = "Bohanlu/Taigi-Llama-2-Translator-13B"
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
accelerator = accelerate.Accelerator()
pipe = get_pipeline(model_dir, tokenizer, accelerator)

PROMPT_TEMPLATE = "[TRANS]\n{source_sentence}\n[/TRANS]\n[ZH]\n"
def translate(source_sentence: str) -> str:
    prompt = PROMPT_TEMPLATE.format(source_sentence=source_sentence)
    out = pipe(prompt, max_new_tokens=64, return_full_text=False, 
               repetition_penalty=1.1, do_sample=False)[0]['generated_text']
    return out[:out.rfind("[/")].strip() if "[/" in out else out.strip()

def get_args():
    parser = argparse.ArgumentParser(description="準備 TAT-MOE manifest (台語+中文雙標籤)")
    parser.add_argument("--corpus-dir", type=str, required=True, help="整理後的音頻目錄路徑")
    parser.add_argument("--json-dir", type=str, required=True, help="整理後的 JSON 目錄路徑")
    parser.add_argument("--output-dir", type=str, default="data/manifests", help="輸出 Manifest 的目錄路徑")
    parser.add_argument("--text-field", type=str, default="漢羅台文", help="從 JSON 中提取哪個字段作為轉錄文本")
    parser.add_argument("--num-jobs", type=int, default=1, help="並行處理的線程數 (建議1測試)")
    parser.add_argument("--lang-dir", type=str, required=True, help="保存 transcription_words.txt 的語言目錄")
    return parser.parse_args()

import re
num_to_chinese = {'0': '空','1': '一','2': '二','3': '三','4': '四','5': '五','6': '六','7': '七','8': '八','9': '九'}

def is_cjk_character(ch):
    try:
        return 'CJK UNIFIED IDEOGRAPH' in unicodedata.name(ch)
    except ValueError:
        return False

def is_all_chinese(text):
    return bool(text) and all(is_cjk_character(ch) for ch in text if not ch.isspace())

def filter_all_cjk_hanzi(text):
    return ''.join(ch for ch in text if is_cjk_character(ch) or ch.isspace())

def clean_taiwanese_text_for_asr(text):
    if not text: return ""
    text = text.replace("𪜶", "怹").replace("臺", "台")
    text = re.sub(r'--|-', ' ', text)
    text = re.sub(r'\d', lambda m: num_to_chinese[m.group()], text)
    punctuation_to_remove = r'[、，。？！：；""''\.「」『』（）”()‘【】“《》’…〈〉,?!:;"\'(){}[\]<>]'
    text = re.sub(punctuation_to_remove, ' ', text)
    text = filter_all_cjk_hanzi(text)
    return re.sub(r'\s+', ' ', text).strip()

def find_json_for_audio(audio_path: str, json_dir: str) -> Optional[str]:
    basename_no_ext = os.path.splitext(os.path.basename(audio_path))[0]
    json_path = os.path.join(json_dir, f"{basename_no_ext}.json")
    return json_path if os.path.exists(json_path) else None
    
def load_translation_cache(check_path: Path) -> Dict[str, str]:
    cache = {}
    if check_path.exists():
        print(f"🔍 偵測到現有翻譯進度，正在載入快取自: {check_path}")
        with open(check_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    # 儲存 ID 對應的中文翻譯
                    cache[data['id']] = data['zh']
                except Exception:
                    continue
        print(f"✅ 成功載入 {len(cache)} 筆已完成的翻譯。")
    return cache

def process_tat_moe_file(wav_path: str, json_dir: str, text_field: str = "漢羅台文", cache: dict = None) -> Optional[Tuple[Recording, SupervisionSegment, bool]]:
    try:
        recording_id = os.path.splitext(os.path.basename(wav_path))[0]
        json_path = find_json_for_audio(wav_path, json_dir)
        if not json_path:
            print(f"警告: 找不到 {wav_path} 對應的 JSON")
            return None
        
        with open(json_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        duration = float(metadata.get("音檔長度", 0))
        if not duration:
            import torchaudio
            info = torchaudio.info(wav_path)
            duration = info.num_frames / info.sample_rate
        
        raw_text = metadata.get(text_field, "")
        if not raw_text: return None
        
        # ✅ 台語清理 (ASR text)
        cleaned_tai = clean_taiwanese_text_for_asr(raw_text)
        if not is_all_chinese(cleaned_tai) or len(cleaned_tai) < 2:
            print(f"警告: {recording_id} 台語非全漢字，跳過")
            return None

        is_from_cache = False
        if cache and recording_id in cache:
            translated_zh = cache[recording_id]
            is_from_cache = True
        else:
            # 快取沒有，才呼叫 LLM
            translated_zh = translate(raw_text)
            translated_zh = clean_taiwanese_text_for_asr(translated_zh)
            if not translated_zh or len(translated_zh) < 2:
                print(f"警告: {recording_id} 翻譯失敗，跳過")
                return None

        if not is_from_cache:
            # ✅ 即時檢查
            print(f"✅ 翻譯 [{recording_id}]:")
            print(f"   台語: {cleaned_tai}")
            print(f"   中文: {translated_zh}")
        
        recording = Recording(
            id=recording_id,
            sources=[AudioSource(type="file", channels=[0], source=wav_path)],
            sampling_rate=16000, num_samples=int(duration * 16000), duration=duration
        )
        
        segment = SupervisionSegment(
            id=recording_id, recording_id=recording_id, start=0.0, duration=duration,
            channel=0, language="taiwanese", speaker=metadata.get("發音人", "unknown"),
            text=cleaned_tai,  # 台語漢字 (ASR)
            gender=metadata.get("性別", None),
            custom={
                "原始文本": raw_text,
                "台羅": metadata.get("台羅", ""), "台羅數字調": metadata.get("台羅數字調", ""),
                "白話字": metadata.get("白話字", ""), "字數": metadata.get("字數", ""),
                "腔調": metadata.get("腔調", ""), "出生地": metadata.get("出生地", ""),
                "現居地": metadata.get("現居地", ""), "年齡": metadata.get("年齡", ""),
                "提示卡編號": metadata.get("提示卡編號", ""), "全漢字": is_all_chinese(cleaned_tai),
                "translated_text": {"zh": translated_zh}  # ✅ 中文翻譯 (ST)
            }
        )
        return recording, segment, is_from_cache
        
    except Exception as e:
        print(f"❌ 錯誤 {wav_path}: {e}")
        return None

def prepare_tat_moe_manifests(args):
    corpus_dir, json_dir, output_dir, lang_dir = map(Path, [args.corpus_dir, args.json_dir, args.output_dir, args.lang_dir])
    output_dir.mkdir(parents=True, exist_ok=True)
    lang_dir.mkdir(parents=True, exist_ok=True)
    
    splits = [d.name for d in corpus_dir.iterdir() if d.is_dir()] or (["train"] if list(corpus_dir.glob("*.wav")) else [])
    print(f"找到分割: {splits}")
    
    for split in splits:
        print(f"\n🔄 處理 {split}")
        check_path = output_dir / f"translation_check_{split}.jsonl"
        translation_cache = load_translation_cache(check_path)
        
        recordings_path = output_dir / f"tat_moe_recordings_{split}.jsonl.gz"
        supervisions_path = output_dir / f"tat_moe_supervisions_{split}.jsonl.gz"
        
        if recordings_path.exists() and supervisions_path.exists():
            print(f"⏭️  {split} 已存在，跳過")
            continue
        
        wav_dir = corpus_dir / split
        json_split_dir = json_dir / split if (json_dir / split).exists() else json_dir
        
        wav_files = list(wav_dir.glob("*.wav"))
        print(f"找到 {len(wav_files)} WAV")
        if not wav_files: continue
        
        recordings, supervisions, romanization_transcriptions = [], [], []
        cleaned_count = total_count = all_hanzi_count = 0
        
        with ThreadPoolExecutor(max_workers=args.num_jobs) as ex:
            futures = [ex.submit(process_tat_moe_file, str(w), str(json_split_dir), args.text_field, translation_cache) for w in wav_files]
            for future in tqdm(futures, desc=f"處理 {split}"):
                result = future.result()
                if result:
                    rec, seg, is_from_cache = result
                    recordings.append(rec)
                    supervisions.append(seg)
                    romanization_transcriptions.append(seg.text)
                    
                    total_count += 1
                    raw = seg.custom.get("原始文本", "")
                    if raw != seg.text: cleaned_count += 1
                    if seg.custom.get("全漢字"): all_hanzi_count += 1
                    
                    # ✅ 儲存翻譯檢查
                    check_path = output_dir / f"translation_check_{split}.jsonl"
                    if not is_from_cache:
                        check_data = {
                            "id": seg.id, "raw": raw, "tai": seg.text, "zh": seg.custom["translated_text"]["zh"]
                        }
                        with open(check_path, 'a', encoding='utf-8') as f:
                            json.dump(check_data, f, ensure_ascii=False)
                            f.write('\n')
        
        print(f"✅ 成功 {len(recordings)}/{len(wav_files)}")
        if total_count:
            print(f"全漢字: {all_hanzi_count}/{total_count} ({all_hanzi_count/total_count:.1%})")
            good_trans = sum(len(s.custom['translated_text']['zh']) >= 3 and is_all_chinese(s.custom['translated_text']['zh']) for s in supervisions)
            print(f"✅ 翻譯品質: {good_trans}/{len(supervisions)} ({good_trans/len(supervisions)*100:.1f}%)")
            print(f"📋 檢查: {output_dir / f'translation_check_{split}.jsonl'}")
        
        if split == "train" and romanization_transcriptions:
            tai_path = lang_dir / "transcription_words_tai.txt"
            with open(tai_path, "w", encoding="utf-8") as f:
                f.write('\n'.join(romanization_transcriptions) + '\n')
            print(f"💾 台語詞表: {tai_path} ({len(romanization_transcriptions)} 行)")
        
        if not recordings: continue
        
        rec_set = RecordingSet.from_recordings(recordings)
        sup_set = SupervisionSet.from_segments(supervisions)
        rec_set, sup_set = fix_manifests(rec_set, sup_set)
        validate_recordings_and_supervisions(rec_set, sup_set)
        
        rec_set.to_file(recordings_path)
        sup_set.to_file(supervisions_path)
        print(f"✨ 保存: {recordings_path.name}, {supervisions_path.name}")

if __name__ == "__main__":
    args = get_args()
    prepare_tat_moe_manifests(args)
