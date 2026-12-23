import ast, hashlib, json, pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
for rec in manifest['exact_code_cells']:
    raw=(ROOT/rec['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==rec['sha256'] and len(raw)==rec['bytes']
    ast.parse(raw.decode())
class Tensor: pass
class FakeTokenizer:
    eos_token='[EOS]'
    pad_token_id=9
    def apply_chat_template(self,*a,**kw):return list(range(42))
    def __call__(self,*a,**kw):return {'input_ids':list(range(95))}
class FakeTorch:
    Tensor=Tensor
    long='long'
    def tensor(self,x,dtype=None):return x
class Dataset: pass
t=ast.parse((ROOT/'historical_cells'/'03_tokenize.py').read_text())
ns={'tokenizer':FakeTokenizer(),'torch':FakeTorch(),'Dataset':Dataset,'MAX_LENGTH':320,'SYS':'synthetic'}
selected=[n for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
assert [n.name for n in selected]==['encode_story','transform','StoryData','pad_batch']
exec(compile(ast.Module(body=selected,type_ignores=[]),'original_helpers','exec'),ns)
record={'text':' '.join('synthetic' for _ in range(180))}
x=ns['encode_story'](record)
assert x['labels'][:42]==[-100]*42 and x['labels'][42:]==list(range(95))
assert len(x['input_ids'])==len(x['attention_mask'])==len(x['labels'])
assert all(v==1 for v in x['attention_mask'])
short={k:v[:-3] for k,v in x.items()}
b=ns['pad_batch']([x,short])
assert b['input_ids'][1][-3:]==[9]*3 and b['labels'][1][-3:]==[-100]*3 and b['attention_mask'][1][-3:]==[0]*3
d=ns['StoryData']([x]);assert len(d)==1 and d[0] is x
assert len(ns['transform']([record]))==1
print('PASS six exact cell hashes and AST; completion masking, length, padding, dataset, transform')
