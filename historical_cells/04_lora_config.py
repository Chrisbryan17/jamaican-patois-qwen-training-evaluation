bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
model=Qwen3_5ForCausalLM.from_pretrained(MODEL_NAME,
    quantization_config=bnb,device_map="auto",
    dtype=torch.float16,attn_implementation="sdpa")
model.config.use_cache=False
model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
targets=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj",
         "in_proj_qkv","in_proj_z","in_proj_b","in_proj_a","out_proj"]
config=LoraConfig(task_type=TaskType.CAUSAL_LM,r=8,lora_alpha=16,
       lora_dropout=0.0,bias="none",target_modules=targets)
model=get_peft_model(model,config)
trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
assert 1_000_000<trainable<25_000_000
model.print_trainable_parameters()
print("CUDA allocated GB",torch.cuda.memory_allocated()/2**30,flush=True)
