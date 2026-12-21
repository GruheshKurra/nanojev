from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-17m", revision="987607455c61e7a5bbc85f7758e0512ea6d0ae4c")

text = "A £75 refund qualifies under a £100 limit."
ids = tokenizer(text)["input_ids"]

print("ids:   ", ids)
print("pieces:", [tokenizer.decode([i]) for i in ids])
print("back:  ", tokenizer.decode(ids, skip_special_tokens=True))
print("count: ", len(ids), "tokens for", len(text), "characters")

print("vocabulary size:", len(tokenizer))
print("mask token:", tokenizer.mask_token, tokenizer.mask_token_id)
print("start token:", tokenizer.cls_token, tokenizer.cls_token_id)
print("end token:", tokenizer.sep_token, tokenizer.sep_token_id)
print("padding token:", tokenizer.pad_token, tokenizer.pad_token_id)
