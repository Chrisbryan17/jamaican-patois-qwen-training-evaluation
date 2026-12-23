model.gradient_checkpointing_disable();model.config.use_cache=True
with model.disable_adapter():
    val_base=nll(VAL_SUBSET);test_base=nll(TEST_SUBSET)
val_adapted=nll(VAL_SUBSET);test_adapted=nll(TEST_SUBSET)
assert abs(val_base-before_val)<0.05 and abs(test_base-before_test)<0.05,\
    "Unexpected changed baseline invalidates comparison"
score={"val_before":before_val,"val_after":val_adapted,"test_before":before_test,
 "test_after":test_adapted,"delta_test":test_adapted-before_test,
 "baseline_test_ppl":math.exp(min(25,before_test)),
 "adapted_test_ppl":math.exp(min(25,test_adapted))}
(OUT/"story_holdout.json").write_text(json.dumps(score,indent=2),encoding="utf8")
print("UNTOUCHED HOLDOUT",json.dumps(score,indent=2),flush=True)
