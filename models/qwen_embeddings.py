from typing import Any, Annotated, List, Union
import requests

from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.embeddings import BaseEmbedding
#from qwen_utils.emb_utils import EmbedResponse, Message, EmbedRequest

from llama_index.core import Settings, VectorStoreIndex, load_index_from_storage, StorageContext


from pydantic import BaseModel, ConfigDict, SkipValidation

#check this: https://github.com/run-llama/llama_index/issues/16116


class Message(BaseModel):
    model_config = ConfigDict(extra='ignore')

    type: str
    text: Union[str, None] = None
    image: Union[str, None] = None
    image_url: Union[str, None] = None

class EmbedRequest(BaseModel):
    messages: List[Message]

class EmbedResponse(BaseModel):
    message_id: int
    embedding: List[float]



class EmbeddingClient:
    """
    A simple client for the embedding service.
    """

    def __init__(self, base_url: str, timeout: int = 30):
        """
        Args:
            base_url: The base URL of the embedding service (e.g. http://localhost:8000).
            timeout: Request timeout in seconds.
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout


    def get_text_embedding(self, text: str) -> EmbedResponse:

        message = Message(type="text", text=text)
        request_payload = EmbedRequest(messages=[message]).model_dump()  # or .dict() for older Pydantic
        url = f"{self.base_url}/embed"  # adjust the endpoint path as needed
        response = requests.post(url, json=request_payload, timeout=self.timeout)
        response.raise_for_status()  # raise exception for HTTP errors
        try:
            return EmbedResponse.model_validate(response.json())  # or .parse_obj() for older Pydantic
        except Exception as e:
            raise ValueError(f"Invalid response format: {e}") from e


    def get_embeddings(self, messages: List[Message]) -> EmbedResponse:
        """
        Send a list of messages to the service and retrieve the embedding.

        Args:
            messages: A list of Message objects.

        Returns:
            EmbedResponse containing the message_id and embedding vector.

        Raises:
            requests.RequestException: If the HTTP request fails.
            ValueError: If the response cannot be parsed into EmbedResponse.
        """
        # Build the request payload using the EmbedRequest model
        print(messages)
        request_payload = EmbedRequest(messages=messages).model_dump()  # or .dict() for older Pydantic

        # Send POST request
        url = f"{self.base_url}/embed"  # adjust the endpoint path as needed
        response = requests.post(url, json=request_payload, timeout=self.timeout)
        response.raise_for_status()  # raise exception for HTTP errors
        # Parse and validate the response
        try:
            return EmbedResponse.model_validate(response.json())  # or .parse_obj() for older Pydantic
        except Exception as e:
            raise ValueError(f"Invalid response format: {e}") from e  


class CustomQwenEmbeddings(BaseEmbedding):
    _client: Any = PrivateAttr()
    model_id: str
    input_field: str
    qwenclient: EmbeddingClient

    def __init__(
        self,
        client: Any,
        model_id: str,
        input_field: str = "text_field",
        **kwargs: Any,
    ):
        self._client = client
        qwenclient=EmbeddingClient(base_url="http://192.168.19.127:10114/embedding")
        super().__init__(model_id=model_id, input_field=input_field, qwenclient=qwenclient, **kwargs)
        
        
    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_query_embedding(self, query: str) -> List[float]:
        embeddings = self._model.encode([[self._instruction, query]])
        return embeddings[0]

    def _get_embedding(self, messages: List[Message]) -> List[float]:
        print(f"messages: {messages}")
        response=self.qwenclient.get_embeddings(messages)
        response=response.embedding
        print(f"response: {response[:5]}...")
        return response
    
    def _get_text_embedding(self, messages: List[Message]) -> List[float]:
        vector = self._get_embedding(messages)
        return vector
    
    def get_text_embedding(self, messages: List[Message]) -> List[float]:       # for some reason it transforms into Message
        vector=self._get_text_embeddings([messages])
        return vector
    
    
if __name__=='__main__':
       
    embed_model = CustomQwenEmbeddings(model_id='None', client='client', embed_batch_size=2)
    Settings.embed_model=embed_model
    messages = [Message(type="text", text="Hello, world!")]
    embeds=embed_model._get_text_embedding(messages)
    print(f"embeddings: {embeds[:5]}...")