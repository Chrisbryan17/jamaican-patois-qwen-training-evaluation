import os,sys,random,hashlib,json,time,urllib.request,urllib.parse,math,re
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,torch
import transformers,peft,bitsandbytes
from transformers import AutoTokenizer,Qwen3_5ForCausalLM,BitsAndBytesConfig,TrainingArguments,Trainer
from peft import LoraConfig,TaskType,prepare_model_for_kbit_training,get_peft_model
from torch.utils.data import Dataset
SEED=20261120
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
assert torch.cuda.is_available(),"Enable Kaggle Tesla T4"
OUT=Path("/kaggle/working/patois_r9_results");OUT.mkdir(parents=True,exist_ok=True)
START=time.time()
print("GPU",torch.cuda.get_device_name(0),"torch",torch.__version__,
 "transformers",transformers.__version__,"peft",peft.__version__,flush=True)
