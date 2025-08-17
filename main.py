import uvicorn
from threading import Thread
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from langchain_core.prompts import PromptTemplate
from langchain_huggingface.llms import HuggingFacePipeline
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B").eval()


hf = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen3-0.6B",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 200},
)


prompt = PromptTemplate.from_template("Human: {question}\nAssistant:")
chain = prompt | hf


def generate_tokens(question: str):

    inputs = tokenizer(question, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = {
        "input_ids": inputs["input_ids"],
        "max_new_tokens": 250,
        "streamer": streamer,
    }
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()
    for token in streamer:
        yield token

@app.post("/chat")
async def chat_endpoint(req: Request):
    data = await req.json()
    question = data.get("question", "")
    if not question:
        return {"error": "No question provided"}

    def token_stream():
        callback = StreamingStdOutCallbackHandler()
        for token in generate_tokens(question):
            callback.on_llm_new_token(token)  
            yield token

    return StreamingResponse(token_stream(), media_type="text/plain")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)



