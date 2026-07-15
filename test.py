#test the model
device=next(model.parameters()).device
prompt="""
Question:
Can I book tickets after chart preparation? #pass your dataset question
Answer:
"""
inputs=tokenizer(prompt,return_tensors="pt")
inputs={k:v.to(device) for k,v in inputs.items()}
output=model.generate(**inputs,max_new_tokens=100)
print(tokenizer.decode(output[0],skip_special_tokens=True))