@torch.inference_mode()
def nll(records):
    model.eval()
    values=[]
    for item in records:
        data={k:v.to(model.device) for k,v in pad_batch([item]).items()}
        loss=float(model(**data,use_cache=False).loss.item())
        assert np.isfinite(loss)
        values.append(loss)
    return float(np.mean(values))
VAL_SUBSET=val_items[:24]
TEST_SUBSET=test_items[:24]
with model.disable_adapter():
    before_val=nll(VAL_SUBSET)
    before_test=nll(TEST_SUBSET)
print("Untuned heldout NLL",before_val,before_test,flush=True)
