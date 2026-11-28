from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSpeechSeq2Seq, AutoProcessor

# 1. Tải ASR (PhoWhisper-small)
asr_id = "vinai/PhoWhisper-medium"
AutoProcessor.from_pretrained(asr_id).save_pretrained("./models/PhoWhisper-medium")
AutoModelForSpeechSeq2Seq.from_pretrained(asr_id).save_pretrained("./models/PhoWhisper-medium")

# 2. Tải LLM (Qwen2.5-3B-Instruct)
# llm_id = "Qwen/Qwen2.5-3B-Instruct"
# AutoTokenizer.from_pretrained(llm_id).save_pretrained("./models/Qwen2.5-3B-Instruct")
# AutoModelForCausalLM.from_pretrained(llm_id).save_pretrained("./models/Qwen2.5-3B-Instruct")

print("Đã tải xong toàn bộ mô hình!")
