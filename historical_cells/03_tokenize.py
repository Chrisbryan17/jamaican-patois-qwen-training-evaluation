MODEL_NAME="Qwen/Qwen3.5-4B"
tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:tokenizer.pad_token=tokenizer.eos_token
MAX_LENGTH=320
SYS="Continue naturally in the language and writing style of this story. Preserve its people and events."
def encode_story(item):
    words=item["text"].split()
    cut=min(55,max(35,len(words)//3))
    target=" ".join(words[cut:cut+95])
    user="Continue this story naturally in its own language and style:\n\n"+" ".join(words[:cut])
    prompt=tokenizer.apply_chat_template([{"role":"system","content":SYS},
        {"role":"user","content":user}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if not isinstance(prompt,(list,torch.Tensor)):prompt=prompt["input_ids"]
    if isinstance(prompt,torch.Tensor):prompt=prompt.tolist()
    if isinstance(prompt,list) and prompt and isinstance(prompt[0],list):prompt=prompt[0]
    if len(prompt)>MAX_LENGTH-40:return None
    completion=tokenizer(target+tokenizer.eos_token,add_special_tokens=False)["input_ids"]
    completion=completion[:MAX_LENGTH-len(prompt)]
    if len(completion)<35:return None
    return {"input_ids":prompt+completion,"labels":[-100]*len(prompt)+completion,
           "attention_mask":[1]*(len(prompt)+len(completion))}
def transform(records):
    return [r for x in records if (r:=encode_story(x)) is not None]
train_items=transform(TRAIN);val_items=transform(VAL);test_items=transform(TEST)
assert len(train_items)>550 and len(val_items)>70 and len(test_items)>70
print("PASS prepared",len(train_items),len(val_items),len(test_items),
      "masked completions",flush=True)
class StoryData(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):return self.rows[index]
def pad_batch(examples):
    n=max(len(x["input_ids"]) for x in examples)
    return {k:torch.tensor([x[k]+[val]*(n-len(x[k])) for x in examples],dtype=torch.long)
        for k,val in [("input_ids",tokenizer.pad_token_id),("attention_mask",0),("labels",-100)]}
