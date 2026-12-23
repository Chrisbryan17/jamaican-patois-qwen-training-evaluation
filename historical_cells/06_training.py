MAX_STEPS=60
args=TrainingArguments(output_dir=str(OUT/"trainer"),
   max_steps=MAX_STEPS,per_device_train_batch_size=1,
   gradient_accumulation_steps=8,learning_rate=0.0001,
   fp16=True,bf16=False,gradient_checkpointing=True,
   optim="adamw_torch",lr_scheduler_type="cosine",warmup_steps=5,
   weight_decay=0.01,logging_steps=5,
   save_strategy="no",eval_strategy="no",report_to="none",
   seed=SEED,remove_unused_columns=False,dataloader_num_workers=0,
   disable_tqdm=True)
trainer=Trainer(model=model,args=args,train_dataset=StoryData(train_items),data_collator=pad_batch)
t=time.time()
res=trainer.train()
assert res.global_step==MAX_STEPS
stats={"steps":res.global_step,"training_loss":float(res.training_loss),
       "seconds":round(time.time()-t,2),
       "peak_vram_gib":round(torch.cuda.max_memory_reserved()/2**30,2),
       "trainable_parameters":trainable}
(OUT/"train_metrics.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
print("TRAINED",stats,flush=True)
adapter_dir=OUT/"private_adapter";model.save_pretrained(adapter_dir,safe_serialization=True)
tokenizer.save_pretrained(adapter_dir)
assert (adapter_dir/"adapter_config.json").exists()
