#!/usr/bin/env bash

# fix segmentation fault reported in https://github.com/k2-fsa/icefall/issues/674
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

set -eou pipefail

nj=15
# run step 0 to step 2 by default
stage=1
stop_stage=4

# TAT-MOE 數據目錄
tat_moe_dir=$PWD/data/TAT-MOE
tat_moe_selected_dir=$PWD/data/TAT-MOE-selected
tat_moe_json_selected_dir=$PWD/data/TAT-MOE-json-selected_fixed

suffix="cleaned_translate_zh"  # 
manifest_dir=$PWD/data/manifests_${suffix}
text_field="台文"  # 使用台文文本
gpuid=0


# 下載目錄 (用於 musan 噪音)
dl_dir=$PWD/download

. shared/parse_options.sh || exit 1

# BPE 模型詞彙大小
vocab_sizes=(
  # 500
  # 1000
  500
)

export CUDA_VISIBLE_DEVICES=$gpuid

for vocab_size in ${vocab_sizes[@]}; do
    lang_dir=data/lang_bpe_${vocab_size}_${suffix}
    mkdir -p $lang_dir
done

# 所有生成的文件都保存在 "data" 目錄
mkdir -p data

log() {
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

log "運行 prepare.sh"

log "tat_moe_dir: $tat_moe_dir"
log "tat_moe_selected_dir: $tat_moe_selected_dir"
log "tat_moe_json_selected_dir: $tat_moe_json_selected_dir"

if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
  log "Stage 0: 複製和整理 TAT-MOE 數據"
  
  mkdir -p $tat_moe_selected_dir/{train,dev,test}
  mkdir -p $tat_moe_json_selected_dir/{train,dev,test}
  
  # 處理 train 目錄的 wav 檔
  if [ ! -e $tat_moe_selected_dir/.train.done ]; then
    log "處理 train 目錄的 wav 檔"
    ./local/copy_tat_moe_data.sh \
      --src-dir $tat_moe_dir/TAT-MOE-train/condenser \
      --dst-dir $tat_moe_selected_dir/train \
      --file-ext wav
    touch $tat_moe_selected_dir/.train.done
  fi
  
  # 處理 train 目錄的 json 檔
  if [ ! -e $tat_moe_json_selected_dir/.train.done ]; then
    log "處理 train 目錄的 json 檔"
    ./local/copy_tat_moe_data.sh \
      --src-dir $tat_moe_dir/TAT-MOE-train/json \
      --dst-dir $tat_moe_json_selected_dir/train \
      --file-ext json
    touch $tat_moe_json_selected_dir/.train.done
  fi
  
  # 處理 dev 目錄的 wav 檔
  if [ ! -e $tat_moe_selected_dir/.dev.done ]; then
    log "處理 dev 目錄的 wav 檔"
    ./local/copy_tat_moe_data.sh \
      --src-dir $tat_moe_dir/TAT-MOE-dev/condenser \
      --dst-dir $tat_moe_selected_dir/dev \
      --file-ext wav
    touch $tat_moe_selected_dir/.dev.done
  fi
  
  # 處理 dev 目錄的 json 檔
  if [ ! -e $tat_moe_json_selected_dir/.dev.done ]; then
    log "處理 dev 目錄的 json 檔"
    ./local/copy_tat_moe_data.sh \
      --src-dir $tat_moe_dir/TAT-MOE-dev/json \
      --dst-dir $tat_moe_json_selected_dir/dev \
      --file-ext json
    touch $tat_moe_json_selected_dir/.dev.done
  fi
  
  # 處理 test 目錄的 wav 檔
  if [ ! -e $tat_moe_selected_dir/.test.done ]; then
    log "處理 test 目錄的 wav 檔"
    ./local/copy_tat_moe_data.sh \
      --src-dir $tat_moe_dir/TAT-MOE-test/condenser \
      --dst-dir $tat_moe_selected_dir/test \
      --file-ext wav
    touch $tat_moe_selected_dir/.test.done
  fi
  
  # 處理 test 目錄的 json 檔
  if [ ! -e $tat_moe_json_selected_dir/.test.done ]; then
    log "處理 test 目錄的 json 檔"
    ./local/copy_tat_moe_data.sh \
      --src-dir $tat_moe_dir/TAT-MOE-test/json \
      --dst-dir $tat_moe_json_selected_dir/test \
      --file-ext json
    touch $tat_moe_json_selected_dir/.test.done
  fi
  
  # 下載 MUSAN (用於數據增強)
  if [ ! -d $dl_dir/musan ]; then
    log "下載 MUSAN 數據集"
    lhotse download musan $dl_dir
  fi
fi


if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
  log "Stage 1: 準備 TAT-MOE Manifest"
  mkdir -p $manifest_dir

  
  
  if [ ! -e $manifest_dir/.tat_moe.done ]; then
    log "生成 TAT-MOE 的 Manifest"
    python3 ./local/prepare_tat_moe_manifest.py \
      --corpus-dir $tat_moe_selected_dir \
      --json-dir $tat_moe_json_selected_dir \
      --output-dir $manifest_dir \
      --lang-dir $lang_dir \

    # 創建訓練集 cuts
    python ./local/combine_manifests.py \
      --recordings ${manifest_dir}/tat_moe_recordings_train.jsonl.gz \
      --supervisions ${manifest_dir}/tat_moe_supervisions_train.jsonl.gz \
      --output ${manifest_dir}/tat_moe_cuts_train.jsonl.gz

    # 創建開發集 cuts
    python ./local/combine_manifests.py \
      --recordings ${manifest_dir}/tat_moe_recordings_dev.jsonl.gz \
      --supervisions ${manifest_dir}/tat_moe_supervisions_dev.jsonl.gz \
      --output ${manifest_dir}/tat_moe_cuts_dev.jsonl.gz

    # 創建測試集 cuts
    python ./local/combine_manifests.py \
      --recordings ${manifest_dir}/tat_moe_recordings_test.jsonl.gz \
      --supervisions ${manifest_dir}/tat_moe_supervisions_test.jsonl.gz \
      --output ${manifest_dir}/tat_moe_cuts_test.jsonl.gz

    echo "所有 cuts 文件準備完成"

    touch $manifest_dir/.tat_moe.done
  fi
fi


if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
  log "Stage 2: 準備基於 BBPE 的語言模型"

  for vocab_size in ${vocab_sizes[@]}; do

    if [ ! -f $lang_dir/bbpe.model ]; then
      # 訓練 BBPE 模型
      python3 ./local/train_bbpe_model.py \
        --lang-dir $lang_dir \
        --transcript $lang_dir/transcripts_words.txt \
        --vocab-size 500 
    fi

  done
fi

if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then
  log "Stage 3: 準備 MUSAN Manifest"
  mkdir -p $manifest_dir
  if [ ! -e $manifest_dir/.musan.done ]; then
    lhotse prepare musan $dl_dir/musan $manifest_dir
    touch $manifest_dir/.musan.done
  fi
fi

if [ $stage -le 4 ] && [ $stop_stage -ge 4 ]; then
  log "Stage 4: 計算 TAT-MOE Fbank 特徵"
  
  if [ ! -f data/fbank_${suffix}/.tat_moe.done ]; then
    mkdir -p data/fbank_${suffix}
    
    python3 ./local/compute_fbank_tat_moe.py \
      --manifest-dir $manifest_dir \
      --output-dir data/fbank_${suffix} \
      --perturb-speed true \
      --num-mel-bins 80 \
      --whisper-fbank false 

    touch data/fbank_${suffix}/.tat_moe.done
  fi
fi

if [ $stage -le 5 ] && [ $stop_stage -ge 5 ]; then
  log "Stage 5: 計算 MUSAN Fbank 特徵"
  echo $suffix
  manifest_dir=data/manifests_cleaned
  if [ ! -f data/fbank_${suffix}/.musan.done ]; then
    python3 ./local/compute_fbank_musan.py \
      --output-dir data/fbank_${suffix} \
      --num-mel-bins 80 \
      --manifest-dir $manifest_dir \
      --whisper-fbank true \

    touch data/fbank_${suffix}/.musan.done
  fi
fi
log "TAT-MOE 數據準備完成!"
