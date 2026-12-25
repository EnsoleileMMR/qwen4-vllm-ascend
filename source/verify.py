import os
if __name__ == '__main__':
    from vllm import LLM, SamplingParams
    import torch, vllm_ascend
    print(vllm_ascend.__file__, torch.npu.device_count(),flush=True)
    assert torch.npu.device_count()==4
    opts={"additional_config":{"enable_cpu_binding":False}}
    if os.getenv("MTP"):
        opts['speculative_config']={"method":"mtp","num_speculative_tokens":1}
    from PIL import Image
    llm=LLM(limit_mm_per_prompt={"image":{"count":1,"width":448,"height":448},"video":0},model="/model",trust_remote_code=True,tensor_parallel_size=4,max_model_len=2048,max_num_seqs=2,max_num_batched_tokens=2048,gpu_memory_utilization=0.72,enforce_eager=True,engram_config={"cpu_offload":False,"dp_shared_memory":False},seed=42,**opts)
    response=llm.generate(["The capital of France is"],SamplingParams(max_tokens=12,temperature=0))[0].outputs[0]
    print("RESULT",response,flush=True)
    import io,base64
    buf=io.BytesIO()
    Image.new("RGB",(448,448),"red").save(buf, format="PNG")
    url="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
    out=llm.chat([{"role":"user","content":[{"type":"image_url","image_url":{"url":url}},{"type":"text","text":"Name the color. One word."}]}],sampling_params=SamplingParams(max_tokens=24,temperature=0),chat_template_kwargs={"enable_thinking":False})
    print("VISION",out[0].outputs[0],flush=True)
    llm.llm_engine.engine_core.shutdown(timeout=30)
    assert "Paris" in response.text
    assert out[0].outputs[0].text.strip().lower().strip(".")=="red"
