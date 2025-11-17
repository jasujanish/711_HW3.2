import json, requests
from tqdm import tqdm

def construct_prompt(data):
    prompt = f"""Answer the question based on the given passages. Only give me the answer and do not output any other words.
The following are given passages.
{data["context"]}
Answer the question based on the given passages. Only give me the answer and do not output any other words.
Question: {data["input"]}
Answer:"""

    return prompt

if __name__ == "__main__":
    url = "http://127.0.0.1:5000/api"
    headers = {"Content-Type": "application/json; charset=UTF-8"}
    dataset_path = ""
    response_path = ""
    
    with open(dataset_path, "r") as f:
        dataset = [json.loads(line) for line in f]
    
    skip = 0
    with open(response_path, "a") as f:
        for data in tqdm(dataset[skip:], desc="Inferencing"):
            try:
                payload = {
                    "prompts": [construct_prompt(data)],
                    "temperature": 1e-5,
                    "tokens_to_generate": 50,
                }
                response = requests.put(url, headers=headers, json=payload)
                print(response.text)
                response = json.loads(response.text)["text"][0]
                f.write(json.dumps({
                    "_id": data["_id"],
                    "answer": response
                }) + "\n")
                f.flush()
            except Exception as e:
                continue
