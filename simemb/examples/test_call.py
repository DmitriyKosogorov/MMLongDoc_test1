import requests
import json
import numpy as np
#from src.core.settings import Settings

if __name__ == "__main__":
    #settings = Settings()
    #request = "text_req.json"
    #if settings.VL:
    request = "vl_req.json"

    with open(request) as f:
        payload = json.load(f)

    response = requests.post(
        "http://192.168.19.127:10014/embed",
        json=payload
    )

    embeddings = json.loads(response.json())["embeddings"]

    filename = "response.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump({"embeddings": embeddings}, f, indent=2, ensure_ascii=False)
    print(np.array(embeddings).shape)
